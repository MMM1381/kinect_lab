"""Focused reset/second-camera browser regression using Flask's in-process client.

No listening server, Kinect access, calibration solve, or full workflow is needed.
"""

import argparse
from pathlib import Path
import sys
import tempfile
import time
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modular_code"))
from kinect_pipeline.simulation import SimulatedAcquisition
from kinect_pipeline.webapp import create_app


class Inventory(SimulatedAcquisition):
    def __init__(self):
        super().__init__()
        self.connect("all")
        self.visible = ("1", "2", "3")

    def devices(self):
        return [
            dict(index=i, sensor_id="DEMO-" + slot, backend="synthetic", sensor_type="kinect_v1")
            for i, slot in enumerate(self.visible)
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser")
    parser.add_argument("--screenshots", type=Path, default=Path("/tmp/kinect-assignment-reset"))
    args = parser.parse_args()
    args.screenshots.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        acquisition = Inventory()
        app = create_app(directory, acquisition)
        client = app.test_client()
        lab = app.extensions["lab"]
        workspace = lab.create_workspace("Reset regression", 3)
        wid = workspace["id"]
        for slot, sensor in [("1", "DEMO-1"), ("2", "DEMO-3"), ("3", "DEMO-2")]:
            lab.assign_sensor(wid, slot, sensor)
        old_round = lab.begin_round(wid, "setup", ["1", "2"], axes_confirmed=True)
        acquisition.visible = ("1", "2")
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(
                    headless=True, executable_path=args.browser, args=["--no-sandbox"]
                )
                page = browser.new_page(viewport={"width": 1440, "height": 1000})
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))

                def serve(route):
                    request = route.request
                    url = urlsplit(request.url)
                    response = client.open(
                        url.path + ("?" + url.query if url.query else ""),
                        method=request.method,
                        data=request.post_data,
                        headers=request.headers,
                        buffered=True,
                    )
                    route.fulfill(
                        status=response.status_code,
                        headers={
                            k: v
                            for k, v in response.headers
                            if k.lower() not in ("content-length", "transfer-encoding")
                        },
                        body=response.get_data(),
                    )
                    response.close()

                page.route("http://kinect.test/**", serve)
                page.goto("http://kinect.test/")
                page.locator("#workspace-select").select_option(wid)
                page.locator("nav [data-view=setup]").click()
                page.locator('[data-action=grid-camera][data-camera="2"]').click()
                expect(page.locator("[data-action=capture-grid]")).to_be_disabled()
                expect(
                    page.get_by_text(
                        "Capture is disabled: the assigned Kinect is not detected.", exact=False
                    )
                ).to_be_visible()
                page.screenshot(
                    path=str(args.screenshots / "missing-assigned-sensor.png"), full_page=True
                )
                page.locator("nav [data-view=diagnostics]").click()
                page.locator("[data-action=reset-frame]").click()
                expect(page.locator("#dialog-body")).to_contain_text("Sensor assignments")
                page.locator("#dialog input[name=confirmation]").fill("NEW SHARED FRAME")
                page.get_by_role("button", name="Start new frame", exact=True).click()
                expect(page.locator("[data-action=start-setup]")).to_be_visible()
                assert all(
                    c["sensor_id"] is None and c["last_capture_id"] is None
                    for c in lab.workspace(wid)["cameras"].values()
                )
                assert lab.store.get("round", old_round["id"])["status"] == "closed"
                page.locator("[data-action=start-setup]").click()
                page.locator('#dialog input[name=cameras][value="3"]').uncheck()
                page.locator("#dialog input[name=axes]").check()
                page.get_by_role("button", name="Begin grid round", exact=True).click()
                expect(page.locator("[data-action=capture-grid]")).to_be_disabled()
                page.locator('select[data-sensor-camera="1"]').select_option("DEMO-1")
                expect(page.locator("[data-action=capture-grid]")).to_be_enabled()

                def capture(slot):
                    previous = {j["id"] for j in lab.store.list("job", wid)}
                    page.locator("[data-action=capture-grid]").click()
                    deadline = time.monotonic() + 15
                    while time.monotonic() < deadline:
                        job = next(
                            (
                                j
                                for j in lab.store.list("job", wid)
                                if j["id"] not in previous
                                and j["status"] not in ("queued", "running")
                            ),
                            None,
                        )
                        if job:
                            break
                        page.wait_for_timeout(50)
                    else:
                        raise AssertionError("Capture did not complete")
                    assert job["status"] == "complete", job.get("error")
                    assert job["result"]["sensor_id"] == "DEMO-" + slot
                    expect(page.locator("#selection-canvas")).to_be_visible()
                    expect(page.locator("#job-panel")).to_be_hidden()

                capture("1")
                page.locator('[data-action=grid-camera][data-camera="2"]').click()
                # After reset, stale slot 3 no longer reserves DEMO-2. It is the
                # sole unused matching sensor and capture must be enabled.
                expect(page.locator("[data-action=capture-grid]")).to_be_enabled()
                capture("2")
                acquisition.visible = ("1",)
                page.locator("[data-action=check-usb]").first.click()
                expect(page.locator("[data-action=capture-grid]")).to_be_disabled()
                expect(
                    page.get_by_text(
                        "Capture is disabled: the assigned Kinect is not detected.", exact=False
                    )
                ).to_be_visible()
                acquisition.visible = ("1", "2")
                page.locator("[data-action=check-usb]").first.click()
                expect(page.locator("[data-action=capture-grid]")).to_be_enabled()
                page.screenshot(
                    path=str(args.screenshots / "second-camera-ready.png"), full_page=True
                )
                assert not errors, errors
                browser.close()
                print(
                    "Focused browser check passed: missing-sensor explanation, reset releases assignments, first capture, second capture, disconnect/reconnect. No listening server started."
                )
        finally:
            app.extensions["processing"].shutdown()
            app.extensions["jobs"].shutdown()


if __name__ == "__main__":
    main()
