"""Chromium regression for live raw-cloud editing; no Kinect or model weights required."""

import argparse
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import build_opener, ProxyHandler

import numpy as np
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modular_code"))
from kinect_pipeline.lab import Lab
from kinect_pipeline.raw_scene import load_raw
from kinect_pipeline.simulation import SimulatedAcquisition
from test_lab import demo_pixels


def seed(root):
    acquisition = SimulatedAcquisition()
    lab = Lab(root, acquisition)
    workspace = lab.create_workspace("Processing browser bench", 2)
    wid = workspace["id"]
    operation = lab.begin_round(wid, "setup", axes_confirmed=True)
    for camera in ("1", "2"):
        acquisition.connect(camera)
        capture = lab.capture(
            wid, camera, "grid", round_id=operation["id"], stationary_confirmed=True, pairs=3
        )
        observation = lab.observe_grid(
            wid, operation["id"], capture["id"], demo_pixels(acquisition, workspace, camera)
        )
        lab.activate_calibration(wid, lab.fit_camera(wid, observation["id"])["id"])
    scene = lab.begin_scene(wid, "Unreduced scene", ["1", "2"])
    for camera in ("1", "2"):
        acquisition.connect(camera)
        lab.capture(wid, camera, "scene", scene_id=scene["id"], stationary_confirmed=True, pairs=3)
    scene = lab.finish_scene(wid, scene["id"])
    raw = load_raw(lab.store.artifact(scene["raw_manifest"]), scene["raw_manifest_sha256"])
    corners = [
        raw.points[np.argmin(np.linalg.norm(raw.points - np.asarray(p), axis=1))].tolist()
        for p in [[-0.08, -0.08, 0], [0.17, -0.08, 0], [0.17, 0.17, 0], [-0.08, 0.17, 0]]
    ]
    color_point = raw.points[
        np.flatnonzero((raw.colors == [32, 132, 153]).all(axis=1))[100]
    ].tolist()
    return lab, scene, corners, color_point


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser")
    parser.add_argument(
        "--screenshots",
        type=Path,
        default=Path(tempfile.gettempdir()) / "kinect-processing-browser",
    )
    args = parser.parse_args()
    args.screenshots.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as root:
        lab, scene, corners, color_point = seed(root)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        with (args.screenshots / "server.log").open("w") as log:
            process = subprocess.Popen(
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
            try:
                http = build_opener(ProxyHandler({}))
                deadline = time.monotonic() + 20
                while True:
                    try:
                        with http.open(url, timeout=1):
                            break
                    except OSError:
                        if time.monotonic() > deadline:
                            raise RuntimeError("Server did not start")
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
                    page.locator("nav [data-view=processing]").click()

                    def current():
                        return page.evaluate("processingEditor?.previewId || null")

                    def applied(previous=None):
                        page.wait_for_function(
                            '(previous)=>processingEditor?.previewId && processingEditor.previewId!==previous && document.querySelector("#proc-status")?.classList.contains("applied")',
                            arg=previous,
                            timeout=45000,
                        )
                        return current()

                    def toggle(step, value):
                        previous = current()
                        page.locator(f"input[data-step={step}][data-key=enabled]").set_checked(
                            value
                        )
                        return applied(previous)

                    def choose_preset(value):
                        previous = current()
                        page.locator("#proc-preset").select_option(value)
                        return applied(previous)

                    def click_point(point):
                        projected = page.evaluate(
                            "(point)=>processingEditor.viewer.project(point)", point
                        )
                        assert projected, "Test point is outside the viewport"
                        rect = page.locator("#proc-canvas").bounding_box()
                        page.mouse.click(rect["x"] + projected["x"], rect["y"] + projected["y"])

                    applied()
                    page.screenshot(path=str(args.screenshots / "balanced.png"), full_page=True)
                    reduced = page.locator("#proc-counts").inner_text()
                    toggle("voxel", False)
                    assert page.locator("#proc-counts").inner_text() != reduced
                    choose_preset("builtin:raw")
                    raw_count = page.evaluate("processingEditor.viewer.total")
                    assert raw_count > 100000
                    # Native 3D color picking, then a reusable preset with an overwrite.
                    page.locator("[data-proc=pick-color]").click()
                    click_point(color_point)
                    expect(page.locator("#proc-color")).to_have_value("#208499")
                    toggle("color", True)
                    assert page.evaluate("processingEditor.viewer.total") < raw_count
                    page.locator("[data-proc=save-preset]").click()
                    page.locator("#dialog input[name=name]").fill("Teal object")
                    page.get_by_role("button", name="Save preset", exact=True).click()
                    expect(page.locator("#proc-preset option:checked")).to_have_text("Teal object")
                    previous = current()
                    page.locator("input[data-step=color][data-key=tolerance]").fill("12")
                    applied(previous)
                    expect(page.locator("#proc-dirty")).to_contain_text("unsaved changes")
                    page.locator("[data-proc=update-preset]").click()
                    page.locator("#dialog input[name=name]").fill("Teal object edited")
                    page.get_by_role("button", name="Overwrite preset", exact=True).click()
                    expect(page.locator("#proc-preset option:checked")).to_have_text(
                        "Teal object edited"
                    )
                    preset_id = page.locator("#proc-preset").input_value()
                    choose_preset("builtin:raw")
                    page.locator("[data-proc=draw-polygon]").click()
                    for point in corners:
                        click_point(point)
                    expect(page.locator(".processing-vertex")).to_have_count(4)
                    previous = current()
                    page.locator("[data-proc=apply-polygon]").click()
                    applied(previous)
                    cropped = page.evaluate("processingEditor.viewer.total")
                    assert 100 < cropped < raw_count
                    # Move a vertex through the actual pointer-drag path.
                    page.locator("[data-proc=draw-polygon]").click()
                    before = page.evaluate("processingEditor.recipe.steps.polygon.vertices[0]")
                    projected = page.evaluate(
                        "processingEditor.viewer.project(processingEditor.viewer.vertices[0])"
                    )
                    rect = page.locator("#proc-canvas").bounding_box()
                    previous = current()
                    page.mouse.move(rect["x"] + projected["x"], rect["y"] + projected["y"])
                    page.mouse.down()
                    page.mouse.move(
                        rect["x"] + projected["x"] + 12, rect["y"] + projected["y"] + 5, steps=4
                    )
                    page.mouse.up()
                    applied(previous)
                    assert (
                        page.evaluate("processingEditor.recipe.steps.polygon.vertices[0]") != before
                    )
                    # Rapid changes are coalesced, and the newest recipe is applied.
                    previous = current()
                    page.locator("input[data-step=upsample][data-key=spacing_mm]").fill("1")
                    page.locator("input[data-step=upsample][data-key=max_added]").fill("3000")
                    page.locator("input[data-step=upsample][data-key=enabled]").check()
                    applied(previous)
                    assert page.evaluate("processingEditor.viewer.flags.some(flag=>(flag&1)!==0)")
                    page.locator("#proc-display").select_option("provenance")
                    page.set_viewport_size({"width": 1280, "height": 900})
                    page.wait_for_timeout(500)
                    assert page.evaluate(
                        "document.documentElement.scrollWidth<=window.innerWidth"
                    ), "Horizontal overflow"
                    page.screenshot(
                        path=str(args.screenshots / "polygon-dense.png"), full_page=True
                    )
                    page.locator("#proc-result-name").fill("Polygon dense result")
                    page.locator("[data-proc=save-result]").click()
                    expect(page.locator("#proc-status")).to_contain_text(
                        "Saved “Polygon dense result”", timeout=30000
                    )
                    saved = next(
                        s for s in lab.store.list("scene") if s["name"] == "Polygon dense result"
                    )
                    with np.load(lab.store.artifact(saved["cloud"]), allow_pickle=False) as cloud:
                        assert cloud["is_generated"].any()
                        np.testing.assert_array_equal(
                            cloud["points"][~cloud["is_generated"]],
                            load_raw(
                                lab.store.artifact(scene["raw_manifest"]),
                                scene["raw_manifest_sha256"],
                            ).points[cloud["source_raw_indices"][~cloud["is_generated"]]],
                        )
                    page.reload()
                    applied()
                    expect(
                        page.locator("input[data-step=polygon][data-key=enabled]")
                    ).to_be_checked()
                    expect(
                        page.locator("input[data-step=upsample][data-key=max_added]")
                    ).to_have_value("3000")
                    choose_preset(preset_id)
                    page.locator("[data-proc=delete-preset]").click()
                    page.get_by_role("button", name="Delete preset", exact=True).click()
                    expect(page.locator(f'#proc-preset option[value="{preset_id}"]')).to_have_count(
                        0
                    )
                    assert lab.store.get("scene", saved["id"])["recipe"]["steps"]["upsample"][
                        "enabled"
                    ]
                    assert not errors, errors
                    browser.close()
                    print(
                        "Processing browser passed: live toggles, full raw restoration, color picking, polygon point picking/dragging, latest-change preview, upsampling provenance, preset create/edit/delete, saved revision, reload, and 1280px high-DPI layout."
                    )
                    print("Screenshots:", args.screenshots)
            finally:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


if __name__ == "__main__":
    main()
