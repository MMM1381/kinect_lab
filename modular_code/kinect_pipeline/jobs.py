"""One background job at a time, with persistent progress and cooperative cancellation."""

from concurrent.futures import ThreadPoolExecutor
import logging
import threading
from .acquisition import Progress
from .lab import record
from .lab_store import now


class Jobs:
    def __init__(self, store):
        self.store = store
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kinect-lab")
        self.lock = threading.RLock()
        self.tokens = {}
        self.futures = {}
        for job in store.list("job"):
            if job["status"] in ("queued", "running"):
                job.update(
                    status="interrupted",
                    finished_at=now(),
                    error="Application stopped. Completed steps remain saved; start a fresh capture for an interrupted burst.",
                )
                store.save("job", job, replace=True)

    def busy(self):
        with self.lock:
            return any(not future.done() for future in self.futures.values())

    def submit(self, workspace_id, action, payload, function):
        with self.lock:
            if self.busy():
                raise ValueError("Finish or cancel the current operation before starting another")
            job = record(
                workspace_id,
                action=action,
                payload=payload,
                status="queued",
                messages=[],
                result=None,
                error=None,
            )
            self.store.save("job", job)
            token = threading.Event()
            self.tokens[job["id"]] = token
            self.futures[job["id"]] = self.executor.submit(
                self._execute, job["id"], token, function
            )
            return job

    def _message(self, job_id, message):
        with self.store.transaction() as tx:
            job = tx.get("job", job_id)
            job["messages"] = (job["messages"] + [dict(time=now(), message=str(message))])[-40:]
            tx.put("job", job, replace=True)

    def _execute(self, job_id, token, function):
        try:
            progress = Progress(
                log=lambda message: self._message(job_id, message), cancelled=token.is_set
            )
            progress.check()
            job = self.store.get("job", job_id)
            job.update(status="running", started_at=now())
            self.store.save("job", job, replace=True)
            result = function(progress)
            progress.check()
            job = self.store.get("job", job_id)
            job.update(status="complete", result=result, finished_at=now())
        except InterruptedError as error:
            job = self.store.get("job", job_id)
            job.update(status="cancelled", error=str(error), finished_at=now())
        except Exception as error:
            logging.exception("Lab job failed: %s", job_id)
            job = self.store.get("job", job_id)
            job.update(status="failed", error=str(error), finished_at=now())
        self.store.save("job", job, replace=True)

    def cancel(self, job_id):
        with self.lock:
            job = self.store.get("job", job_id)
            if job_id in self.tokens and job["status"] in ("queued", "running"):
                self.tokens[job_id].set()
            return job

    def shutdown(self):
        with self.lock:
            for token in self.tokens.values():
                token.set()
        self.executor.shutdown(wait=True, cancel_futures=True)
