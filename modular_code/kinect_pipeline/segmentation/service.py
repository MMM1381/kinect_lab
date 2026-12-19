"""Cached native-image inference in a separate, reusable Conda model worker."""
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

from ..acquisition import Progress
from ..raw_scene import digest
from .options import validate_models, validate_boxes, SAM_CHECKPOINTS

ROOT = Path(__file__).resolve().parents[3]

PROBE = "import numpy, torch, transformers, PIL"


def conda_base():
    try:
        result = subprocess.run(
            ["conda", "info", "--base"], capture_output=True, text=True, timeout=10
        )
        base = (result.stdout or "").strip()
        return Path(base) if result.returncode == 0 and base else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def candidate_pythons():
    """Python executables that may hold the pytorch segmentation environment."""
    def python_of(prefix):
        return Path(prefix) / ("python.exe" if os.name == "nt" else "bin/python")

    candidates = []
    for key in ("KINECT_LAB_SEG_PYTHON", "KINECT_MODEL_PYTHON"):
        explicit = os.environ.get(key)
        if explicit:
            candidates.append(Path(explicit).expanduser())
    env = os.environ.get("KINECT_LAB_SEG_ENV")
    if env:
        path = Path(env).expanduser()
        candidates.append(path if path.is_absolute() and path.name.startswith("python") else python_of(path))
    prefix = os.environ.get("CONDA_PREFIX")
    if prefix:
        candidates.append(python_of(Path(prefix).parent / "pytorch"))
    home = Path.home()
    candidates += [
        home / "miniconda3/envs/pytorch/bin/python",
        home / "anaconda3/envs/pytorch/bin/python",
    ]
    base = conda_base()
    if base:
        candidates.append(python_of(base / "envs" / "pytorch"))
    return candidates


def model_python():
    checked = []
    for path in candidate_pythons():
        if path.is_file():
            return path.resolve()
        checked.append(str(path))
    raise ValueError(
        "Model Python not found. Set KINECT_LAB_SEG_PYTHON to the Python "
        "executable in your existing pytorch environment. Tried: " + ", ".join(checked)
    )


_SEGMENTATION_STATUS = None
_SEGMENTATION_LOCK = threading.Lock()


def _missing_modules(stderr):
    names = sorted(set(re.findall(r"No module named '([^']+)'", stderr or "")))
    return names or ["unknown"]


def _probe_status():
    for path in candidate_pythons():
        if not path.is_file():
            continue
        environment = path.parent.parent.name if path.parent.name == "bin" else path.name
        try:
            result = subprocess.run(
                [str(path), "-c", PROBE], capture_output=True, text=True, timeout=90,
                env=dict(os.environ, PYTHONNOUSERSITE="1"),
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if result.returncode == 0:
            return dict(available=True, python=str(path), environment=environment,
                        missing=[], message=None)
        missing = _missing_modules(result.stderr)
        return dict(
            available=False, python=str(path), environment=environment, missing=missing,
            message=(
                f"Segmentation packages are missing in the {environment or str(path)} "
                f"environment: {', '.join(missing)}. Install requirements-segmentation.txt "
                "there to generate masks; previously reviewed masks can still be exported."
            ),
        )
    if all(importlib.util.find_spec(name) for name in ("torch", "transformers", "PIL")):
        return dict(available=True, python=sys.executable, environment=None,
                    missing=[], message=None)
    return dict(
        available=False, python=None, environment=None, missing=[],
        message=(
            "Optional segmentation packages are not installed. Core capture and "
            "calibration are ready. Install requirements-segmentation.txt in the "
            "pytorch Conda environment (or set KINECT_LAB_SEG_PYTHON) to generate "
            "masks; previously reviewed masks can still be exported."
        ),
    )


def segmentation_status():
    """Cached lightweight import probe against the resolved pytorch Python."""
    global _SEGMENTATION_STATUS
    if _SEGMENTATION_STATUS is None:
        with _SEGMENTATION_LOCK:
            if _SEGMENTATION_STATUS is None:
                _SEGMENTATION_STATUS = _probe_status()
    return _SEGMENTATION_STATUS



def normalize_prompt(prompt):
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 300:
        raise ValueError("Describe the object using 1–300 characters")
    return prompt.strip()


class SegmentationService:
    def __init__(self, data_root):
        self.root = Path(data_root).resolve()
        self.cache = self.root / "model_cache"
        self.lock = threading.RLock()
        self.process = None
        self.log = None
        self.fingerprints = {}
        self.closed = False

    def _identity(self, dino_variant="tiny", sam_variant="b", need_dino=True, need_sam=True):
        validate_models(dino_variant, sam_variant)
        key = (dino_variant, sam_variant, need_dino, need_sam)
        if key not in self.fingerprints:
            dino_env = "KINECT_DINO_MODEL" if dino_variant == "tiny" else "KINECT_DINO_LARGE_MODEL"
            sam_env = "KINECT_SAM_CHECKPOINT" if sam_variant == "b" else "KINECT_SAM_H_CHECKPOINT"
            dino = Path(os.environ.get(dino_env, ROOT / f"models/grounding-dino-{dino_variant}")).expanduser().resolve() if need_dino else None
            sam = Path(os.environ.get(sam_env, ROOT / "models" / SAM_CHECKPOINTS[sam_variant])).expanduser().resolve() if need_sam else None
            if sam and not sam.is_file():
                raise ValueError(f"SAM {sam_variant.upper()} checkpoint is missing: {sam}")
            if dino and (not (dino / "config.json").is_file() or not list(dino.glob("*.safetensors"))):
                raise ValueError(f"DINO {dino_variant} weights are missing. Run: conda run -n pytorch python modular_code/tools/setup_segmentation.py --dino {dino_variant}")
            paths = [sam] if sam else []
            if dino:
                paths += sorted(p for p in dino.iterdir() if p.suffix in (".json", ".txt", ".safetensors"))
            paths += [Path(__file__).with_name(name) for name in ("worker.py", "sam_checkpoint.py", "models.py", "options.py")]
            value = dict(dino=str(dino) if dino else None, sam=str(sam) if sam else None, dino_variant=dino_variant,
                         sam_variant=sam_variant if need_sam else None, files={str(p): digest(p) for p in paths},
                         device=os.environ.get("KINECT_MODEL_DEVICE", "auto"))
            if value["device"] not in ("auto", "cpu", "cuda"):
                raise ValueError("KINECT_MODEL_DEVICE must be auto, cpu or cuda")
            self.fingerprints[key] = value
        return self.fingerprints[key]

    def _start(self):
        if self.closed:
            raise ValueError("Model worker is stopping; restart the application")
        if self.process is not None and self.process.poll() is None:
            return
        self.cache.mkdir(parents=True, exist_ok=True)
        if self.log:
            self.log.close()
        self.log = (self.cache / "worker.log").open("a", encoding="utf-8")
        env = dict(os.environ, PYTHONPATH=str(ROOT / "modular_code"), PYTHONUNBUFFERED="1",
                   HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
        self.process = subprocess.Popen([str(model_python()), "-u", "-m", "kinect_pipeline.segmentation.worker"],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                        text=True, env=env, cwd=ROOT)
        self.messages = queue.Queue()
        process, messages = self.process, self.messages
        def read():
            try:
                for line in process.stdout:
                    messages.put(line)
            finally:
                messages.put(None)
        threading.Thread(target=read, name="model-worker-output", daemon=True).start()

    def _stop(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=5)
            self.process.stdin.close()
            self.process.stdout.close()
            self.process = None
        if self.log:
            self.log.close()
            self.log = None

    def segment(self, rgb, prompt, purpose="object", progress=None, *, dino_variant="tiny", sam_variant="b", boxes=None):
        return self._infer(rgb, prompt, purpose, progress, dino_variant=dino_variant,
                           sam_variant=sam_variant, boxes=boxes)

    def detect(self, rgb, prompt, purpose="balls", progress=None, *, dino_variant="tiny"):
        """Suggest boxes with DINO alone, without loading or running SAM."""
        _, details = self._infer(rgb, prompt, purpose, progress, dino_variant=dino_variant,
                                 sam_variant="b", boxes=None, detection_only=True)
        return details

    def _infer(self, rgb, prompt, purpose, progress, *, dino_variant, sam_variant, boxes,
               detection_only=False):
        progress = progress or Progress()
        prompt = normalize_prompt(prompt)
        if purpose not in ("object", "balls"):
            raise ValueError("Unknown segmentation purpose")
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Use native uint8 RGB for segmentation")
        validate_models(dino_variant, sam_variant)
        if boxes is not None:
            boxes = validate_boxes(boxes, rgb.shape[1], rgb.shape[0])
        while not self.lock.acquire(timeout=.2):
            progress.check()
        try:
            progress.check()
            identity = self._identity(dino_variant, sam_variant, need_dino=boxes is None,
                                      need_sam=not detection_only)
            rgb_hash = sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()
            cache_identity = dict(rgb=rgb_hash, shape=rgb.shape, prompt=prompt,
                                  purpose=purpose, boxes=boxes, models=identity)
            if detection_only:
                cache_identity['operation'] = 'detect'
            key = sha256(json.dumps(cache_identity, sort_keys=True).encode()).hexdigest()
            folder = self.cache / key
            artifact = 'detections' if detection_only else 'masks'
            result_path = folder / f"{artifact}.npz"
            manifest_path = folder / "result.json"
            if not manifest_path.is_file():
                warm = self.process is not None and self.process.poll() is None
                self._start()
                progress.log("Running model inference…" if warm else "Starting model inference (first request loads the models)…")
                with tempfile.TemporaryDirectory(prefix="inference-", dir=self.cache) as temporary:
                    image, output = Path(temporary)/"rgb.npy", Path(temporary)/f"{artifact}.npz"
                    np.save(image, rgb, allow_pickle=False)
                    payload = dict(action='detect' if detection_only else 'segment',
                                   image=str(image), output=str(output), prompt=prompt, purpose=purpose,
                                   boxes=boxes, **{k: identity[k] for k in ("dino", "sam", "device", "dino_variant", "sam_variant")})
                    self.process.stdin.write(json.dumps(payload)+"\n")
                    self.process.stdin.flush()
                    deadline = time.monotonic()+600
                    try:
                        while True:
                            progress.check()
                            if time.monotonic() > deadline:
                                raise ValueError("Model inference timed out; see model_cache/worker.log")
                            try:
                                line = self.messages.get(timeout=.2)
                            except queue.Empty:
                                continue
                            if line is None:
                                raise ValueError("Model worker stopped; see model_cache/worker.log")
                            message = json.loads(line)
                            if "message" in message:
                                progress.log(message["message"])
                            if "error" in message:
                                raise ValueError(message["error"]+" (details: model_cache/worker.log)")
                            if message.get("done"):
                                break
                    except BaseException:
                        self._stop()
                        raise
                    progress.check()
                    folder.mkdir(parents=True, exist_ok=True)
                    output.replace(result_path)
                    manifest = dict(key=key, rgb_sha256=rgb_hash, prompt=prompt, purpose=purpose,
                                    shape=list(rgb.shape[:2]), model_identity=identity,
                                    **{f'{artifact}_sha256': digest(result_path),
                                       f'{artifact}_path': str(result_path.relative_to(self.root))})
                    temporary_manifest = folder / "result.tmp"
                    temporary_manifest.write_text(json.dumps(manifest), encoding="utf-8")
                    temporary_manifest.replace(manifest_path)
            else:
                progress.log("Using cached DINO boxes for this native image…" if detection_only
                             else "Using cached DINO/SAM masks for this native image…")
                manifest = json.loads(manifest_path.read_text())
            if manifest["key"] != key or digest(result_path) != manifest[f"{artifact}_sha256"]:
                raise ValueError("Cached segmentation changed; remove its model_cache entry and detect again")
            with np.load(result_path, allow_pickle=False) as data:
                masks = data["masks"].copy()
                details = json.loads(str(data["details"]))
            if masks.dtype != bool or masks.ndim != 3 or masks.shape[1:] != rgb.shape[:2]:
                raise ValueError("Model masks must use the exact native RGB grid")
            return masks, dict(details, **{k: manifest[k] for k in
                                          ("key", "rgb_sha256", f"{artifact}_path", f"{artifact}_sha256")})
        finally:
            self.lock.release()

    def shutdown(self):
        with self.lock:
            self.closed = True
            self._stop()
