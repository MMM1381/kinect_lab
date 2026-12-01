"""Real Chromium workflow test against Waitress and synthetic USB-switched cameras.

Run with pointcloudgen plus requirements-dev.txt. No Kinect or model weights used.
"""

import argparse
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import numpy as np
from urllib.request import build_opener, ProxyHandler

from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT / "modular_code"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--browser", help="Existing Chromium executable; otherwise use Playwright Chromium"
    )
    parser.add_argument(
        "--screenshots", type=Path, default=Path(tempfile.gettempdir()) / "kinect-browser-check"
    )
    parser.add_argument("--mixed", action="store_true", help="Exercise two v1 and two v2 slots")
    parser.add_argument(
        "--all-connected",
        action="store_true",
        help="Leave all demo USB sensors attached throughout capture",
    )
    args = parser.parse_args()
    args.screenshots.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as root:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        log = (args.screenshots / "server.log").open("w")
        server = subprocess.Popen(
            [
                sys.executable,
                str(ROOT / "modular_code/run_web.py"),
                "--demo",
                "--no-open",
                "--port",
                str(port),
                "--data-root",
                root,
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        url = f"http://127.0.0.1:{port}"
        local_http = build_opener(ProxyHandler({}))
        try:
            deadline = time.monotonic() + 20
            while True:
                try:
                    with local_http.open(url, timeout=1) as response:
                        if response.status == 200:
                            break
                except OSError:
                    if time.monotonic() > deadline:
                        raise RuntimeError("Waitress did not start; inspect server.log")
                    time.sleep(0.1)
            with sync_playwright() as p:
                browser = p.chromium.launch(
                    headless=True,
                    executable_path=args.browser,
                    args=["--no-sandbox", "--enable-unsafe-swiftshader"],
                )
                page = browser.new_page(
                    viewport={"width": 1440, "height": 1000}, device_scale_factor=2
                )
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.goto(url)
                page.get_by_role("button", name="Create your first workspace").click()
                page.locator("#dialog input[name=name]").fill("Browser regression")
                page.get_by_role("button", name="Create workspace", exact=True).click()
                expect(page.locator("#workspace-title")).to_have_text("Browser regression")
                wid = page.locator("#workspace-select").input_value()
                token = page.locator("meta[name=lab-token]").get_attribute("content")

                def state():
                    return page.request.get(url + "/api/state?workspace=" + wid).json()

                def wait_for(predicate, seconds=35):
                    end = time.monotonic() + seconds
                    while time.monotonic() < end:
                        value = state()
                        if predicate(value):
                            return value
                        page.wait_for_timeout(80)
                    raise AssertionError(
                        "State condition timed out. " + page.locator("#toast").inner_text()
                    )

                def job_click(selector, action, seconds=35):
                    previous = {j["id"] for j in state()["jobs"]}
                    page.locator(selector).click()
                    value = wait_for(
                        lambda d: any(
                            j["id"] not in previous
                            and j["action"] == action
                            and j["status"] not in ("queued", "running")
                            for j in d["jobs"]
                        ),
                        seconds=seconds,
                    )
                    job = next(
                        j
                        for j in value["jobs"]
                        if j["id"] not in previous and j["action"] == action
                    )
                    assert job["status"] == "complete", job.get("error")
                    expect(page.locator("#job-panel")).to_be_hidden(timeout=10000)
                    # The DOM refresh follows the completed job response.
                    page.wait_for_timeout(150)
                    return job["result"]

                def connect(camera):
                    if args.all_connected:
                        expect(page.locator("#usb-status")).to_contain_text("4 Kinects connected")
                        return
                    page.locator("#demo-camera").select_option(camera)
                    expect(page.locator("#usb-status")).to_contain_text("DEMO-" + camera)

                def label_and_save():
                    page.locator("[data-action=demo-labels]").click()
                    expect(page.locator("[data-action=observe-grid]")).to_be_enabled()
                    return job_click("[data-action=observe-grid]", "observe")

                if args.mixed:
                    page.locator("nav [data-view=overview]").click()
                    for camera in ("3", "4"):
                        page.locator(
                            f'[data-action=camera-details][data-camera="{camera}"]'
                        ).click()
                        page.locator("#dialog select[name=sensor_type]").select_option("kinect_v2")
                        page.get_by_role("button", name="Save camera", exact=True).click()
                        wait_for(
                            lambda d: d["workspace"]["cameras"][camera]["sensor_type"]
                            == "kinect_v2"
                        )
                    page.screenshot(
                        path=str(args.screenshots / "mixed-camera-settings.png"), full_page=True
                    )
                    page.locator("nav [data-view=setup]").click()
                if args.all_connected:
                    page.locator("nav [data-view=overview]").click()
                    page.locator("#demo-camera").select_option("all")
                    expect(page.locator("#usb-status")).to_contain_text("4 Kinects connected")
                    expect(page.locator('[data-action=preview][data-camera="1"]')).to_be_disabled()
                    for slot in ("1", "2", "3", "4"):
                        picker = page.locator(f'select[data-sensor-camera="{slot}"]')
                        if slot == "2":
                            assert "DEMO-1" not in picker.locator("option").evaluate_all(
                                "(items) => items.map(x => x.value)"
                            )
                        picker.select_option("DEMO-" + slot)
                        wait_for(
                            lambda d: d["workspace"]["cameras"][slot]["sensor_id"] == "DEMO-" + slot
                        )
                        expect(
                            page.locator(f'[data-action=preview][data-camera="{slot}"]')
                        ).to_be_enabled()
                    page.screenshot(
                        path=str(args.screenshots / "all-connected.png"), full_page=True
                    )
                    page.locator("nav [data-view=setup]").click()
                page.locator("[data-action=start-setup]").click()
                page.locator("#dialog input[name=axes]").check()
                page.get_by_role("button", name="Begin grid round").click()
                wait_for(lambda d: bool(d["rounds"]))
                for camera in ("1", "2", "3", "4"):
                    connect(camera)
                    page.locator(f'[data-action=grid-camera][data-camera="{camera}"]').click()
                    capture = job_click("[data-action=capture-grid]", "capture")
                    if camera == "1":
                        labels = page.request.post(
                            url + f"/api/workspaces/{wid}/demo-labels",
                            headers={"X-Lab-Token": token},
                            data={"capture_id": capture["id"]},
                        ).json()["pixels"]

                        def click_native(pixel, zoom=1, pan=(0, 0)):
                            rect = page.locator("#selection-canvas").bounding_box()
                            native_w, native_h = capture.get("rgb_size", [640, 480])
                            scale = min(rect["width"] / native_w, rect["height"] / native_h) * zoom
                            page.mouse.click(
                                rect["x"]
                                + (rect["width"] - native_w * scale) / 2
                                + pan[0]
                                + pixel[0] * scale,
                                rect["y"]
                                + (rect["height"] - native_h * scale) / 2
                                + pan[1]
                                + pixel[1] * scale,
                            )

                        click_native(labels[0])
                        wait_for(
                            lambda d: len(
                                next(c for c in d["captures"] if c["id"] == capture["id"]).get(
                                    "selection_draft", []
                                )
                            )
                            == 1
                        )
                        page.locator("[data-action=zoom-in]").click()
                        page.locator("[data-action=zoom-in]").click()
                        page.set_viewport_size({"width": 1280, "height": 900})
                        click_native(labels[1], 1.5625)
                        wait_for(
                            lambda d: len(
                                next(c for c in d["captures"] if c["id"] == capture["id"]).get(
                                    "selection_draft", []
                                )
                            )
                            == 2
                        )
                        rect = page.locator("#selection-canvas").bounding_box()
                        page.mouse.move(
                            rect["x"] + rect["width"] / 2, rect["y"] + rect["height"] / 2
                        )
                        page.mouse.down(button="right")
                        page.mouse.move(
                            rect["x"] + rect["width"] / 2 + 25, rect["y"] + rect["height"] / 2 + 15
                        )
                        page.mouse.up(button="right")
                        click_native(labels[2], 1.5625, (25, 15))
                        data = wait_for(
                            lambda d: len(
                                next(c for c in d["captures"] if c["id"] == capture["id"]).get(
                                    "selection_draft", []
                                )
                            )
                            == 3
                        )
                        selected = next(c for c in data["captures"] if c["id"] == capture["id"])[
                            "selection_draft"
                        ]
                        assert all(
                            abs(a - b) < 1.5
                            for point, target in zip(selected, labels)
                            for a, b in zip(point, target)
                        )
                        page.locator("[data-action=demo-labels]").click()
                        expect(page.locator("[data-action=observe-grid]")).to_be_enabled()
                        page.reload()
                        expect(page.locator("[data-action=observe-grid]")).to_be_enabled()
                        page.set_viewport_size({"width": 1440, "height": 1000})
                        page.screenshot(
                            path=str(args.screenshots / "grid-selection.png"), full_page=True
                        )
                    if args.mixed and camera == "3":
                        labels = page.request.post(
                            url + f"/api/workspaces/{wid}/demo-labels",
                            headers={"X-Lab-Token": token},
                            data={"capture_id": capture["id"]},
                        ).json()["pixels"]
                        assert labels[0][0] > 640 and capture["rgb_size"] == [1920, 1080]
                        click_native(labels[0])
                        wait_for(
                            lambda d: len(
                                next(c for c in d["captures"] if c["id"] == capture["id"]).get(
                                    "selection_draft", []
                                )
                            )
                            == 1
                        )
                        expect(page.locator("#selection-canvas")).to_have_attribute(
                            "data-native-width", "1920"
                        )
                        page.screenshot(
                            path=str(args.screenshots / "v2-native-selection.png"), full_page=True
                        )
                    result = label_and_save()
                    assert result["calibration"]["report"]["numerical_checks_passed"]
                    page.locator("[data-action=activate]").click()
                    wait_for(lambda d: d["workspace"]["cameras"][camera]["status"] == "ready")
                page.get_by_role("button", name="Finish camera setup", exact=True).click()
                page.locator("nav [data-view=overview]").click()
                expect(page.locator(".camera-card")).to_have_count(4)
                page.screenshot(path=str(args.screenshots / "workspace.png"), full_page=True)
                original = state()["workspace"]
                page.locator("nav [data-view=verify]").click()
                page.locator("[data-action=start-check]").click()
                page.get_by_role("button", name="Begin grid round").click()
                for camera in ("1", "2", "3", "4"):
                    connect(camera)
                    page.locator(f'[data-action=grid-camera][data-camera="{camera}"]').click()
                    job_click("[data-action=capture-grid]", "capture")
                    label_and_save()
                report = job_click("[data-action=verify-layout]", "verify")
                assert report["status"] == "consistent", report
                page.screenshot(path=str(args.screenshots / "layout-check.png"), full_page=True)
                # Recalibrate camera 4 with a relocated grid and unchanged camera 1.
                page.locator("nav [data-view=overview]").click()
                page.locator('[data-action=camera-details][data-camera="4"]').click()
                page.locator("[data-action=mark-moved]").click()
                wait_for(lambda d: d["workspace"]["cameras"]["4"]["status"] == "moved")
                page.locator('[data-action=camera-calibrate][data-camera="4"]').click()
                page.locator("#dialog select[name=reference]").select_option("1")
                page.locator("#dialog input[type=checkbox]").check()
                page.get_by_role("button", name="Start recalibration").click()
                for camera in ("1", "4"):
                    connect(camera)
                    page.locator(f'[data-action=grid-camera][data-camera="{camera}"]').click()
                    job_click("[data-action=capture-grid]", "capture")
                    result = label_and_save()
                page.locator("[data-action=activate]").click()
                updated = wait_for(lambda d: d["workspace"]["cameras"]["4"]["status"] == "ready")[
                    "workspace"
                ]
                assert updated["shared_frame"]["id"] == original["shared_frame"]["id"]
                assert all(
                    updated["cameras"][c]["calibration_id"]
                    == original["cameras"][c]["calibration_id"]
                    for c in ("1", "2", "3")
                )
                page.get_by_role("button", name="Finish camera setup", exact=True).click()
                # Ten-point robot-frame calibration, then a four-view scene.
                from test_robot_frame import TARGETS, TRUE
                from kinect_pipeline.storage import load_frame

                page.locator("nav [data-view=robot_frame]").click()
                robot_camera = "3" if args.mixed else "1"
                expect(page.locator("#rf-camera")).to_have_value(robot_camera)
                connect(robot_camera)
                page.locator("#rf-offset").fill("9.5")
                page.locator("[data-rf=start]").click()
                expect(page.locator("#robot-frame-panel")).to_contain_text("Position 1 of 10")
                for index, target in enumerate(TARGETS, 1):
                    small=(TRUE.apply(target)+[0,0,.095])*100
                    for axis, coordinate in zip("xyz",small):
                        page.locator("#rf-"+axis).fill(str(coordinate))
                    job_click("[data-rf=capture]","robot-capture",seconds=120)
                    if index==1:
                        data=state()
                        session=next(v for v in data['robot_calibrations'] if v['id']==data['workspace']['robot_calibration_session_id'])
                        capture=next(v for v in data['captures'] if v['id']==session['pending']['capture_id'])
                        frame=load_frame(Path(root)/capture['frame'])
                        yy,xx=np.nonzero(np.max(frame.rgb,axis=2)<40)
                        box=[xx.min()-6,yy.min()-6,xx.max()+7,yy.max()+7]
                        canvas=page.locator('#rf-target');canvas.scroll_into_view_if_needed()
                        rect=canvas.bounding_box();height,width=frame.rgb.shape[:2]
                        page.mouse.move(rect['x']+box[0]*rect['width']/width,rect['y']+box[1]*rect['height']/height)
                        page.mouse.down()
                        page.mouse.move(rect['x']+box[2]*rect['width']/width,rect['y']+box[3]*rect['height']/height,steps=6)
                        page.mouse.up()
                    page.wait_for_function('robotFramePanel?.session?.pending?.measurement && !robotFramePanel.state.busy',timeout=120000)
                    page.locator('[data-rf=accept]').click()
                    page.wait_for_function('n => Object.keys(robotFramePanel?.session?.samples||{}).length===n && !robotFramePanel.session.pending',arg=index)
                job_click('[data-rf=fit]','robot-fit',seconds=120)
                page.locator('[data-rf=activate]').click()
                wait_for(lambda d:d['workspace']['robot_current'])
                page.screenshot(path=str(args.screenshots/'robot-frame.png'),full_page=True)
                page.locator("nav [data-view=scene]").click()
                page.locator("[data-action=new-scene]").first.click()
                page.locator("#dialog input[name=name]").fill("Four-view synthetic scene")
                page.get_by_role("button", name="Create scene", exact=True).click()
                for camera in ("1", "2", "3", "4"):
                    connect(camera)
                    page.locator(f'[data-action=scene-camera][data-camera="{camera}"]').click()
                    job_click("[data-action=capture-scene]", "capture")
                result = job_click("[data-action=merge-scene]", "finish-scene")
                assert result["status"] == "complete"
                expect(page.locator("iframe.scene-viewer")).to_be_visible()
                viewer = page.frame_locator("iframe.scene-viewer")
                expect(viewer.locator("#error")).to_have_text("")
                expect(viewer.locator("canvas")).to_be_visible()
                viewer.locator("canvas").evaluate(
                    '(canvas)=>new Promise(resolve=>requestAnimationFrame(()=>{window.dispatchEvent(new Event("resize"));requestAnimationFrame(resolve)}))'
                )
                expect(viewer.locator("strong")).to_have_text("Point cloud viewer")
                page.wait_for_timeout(
                    800
                )  # Allow the software GPU compositor to present the frame.
                page.screenshot(path=str(args.screenshots / "scene.png"), full_page=True)
                exported = job_click("[data-action=export-robot]", "export-robot")
                assert exported["registration_id"] == state()["workspace"]["robot_registration_id"]
                page.locator("nav [data-view=objects]").click()
                if not state()["models_available"]:
                    expect(page.locator("[data-action=prepare-masks]")).to_be_disabled()
                page.locator("nav [data-view=history]").click()
                expect(page.get_by_text("Four-view synthetic scene", exact=True)).to_be_visible()
                page.locator("nav [data-view=diagnostics]").click()
                expect(page.locator("[data-action=monitor]")).to_be_disabled()
                assert not errors, errors
                assert page.evaluate(
                    "document.documentElement.scrollWidth<=window.innerWidth"
                ), "Horizontal overflow"
                print(
                    "Chromium passed: four-camera setup, native-pixel selection at 2× DPI with zoom/pan/resize, "
                    "refresh recovery, sequential USB changes, layout verification, reference-camera recalibration, "
                    "robot registration, scene fusion, robot export, and desktop navigation."
                )
                print(f"Screenshots: {args.screenshots.resolve()}")
                browser.close()
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
            log.close()


if __name__ == "__main__":
    main()
