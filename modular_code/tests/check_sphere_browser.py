"""Focused ball-ROI/translation editor test, without a server or connected sensor."""

import argparse
from pathlib import Path
import sys, tempfile
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modular_code"))
from test_sphere_alignment import seed_sphere
from kinect_pipeline.webapp import create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as root:
        lab, scene = seed_sphere(root)
        app = create_app(root, lab.acquisition)
        client = app.test_client()
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(
                    headless=True,
                    executable_path=args.browser,
                    args=["--no-sandbox", "--enable-unsafe-swiftshader"],
                )
                page = browser.new_page(
                    viewport=dict(width=1440, height=1000), device_scale_factor=2
                )
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))

                def serve(route):
                    req = route.request
                    url = urlsplit(req.url)
                    response = client.open(
                        url.path + ("?" + url.query if url.query else ""),
                        method=req.method,
                        data=req.post_data,
                        headers=req.headers,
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

                page.route("http://localhost/**", serve)
                page.goto("http://localhost/")
                page.locator("nav [data-view=processing]").click()

                def applied(previous=None):
                    page.wait_for_function(
                        '(old)=>processingEditor?.previewId && processingEditor.previewId!==old && document.querySelector("#proc-status")?.classList.contains("applied")',
                        arg=previous,
                        timeout=30000,
                    )
                    return page.evaluate("processingEditor.previewId")

                initial = applied()
                page.locator("[data-proc=sphere-setup]").click()
                page.locator("#sphere-detect").click()
                expect(page.locator("#sphere-counts")).to_have_text(
                    "Camera 1: selected · Camera 2: selected"
                )
                headers = {"X-Lab-Token": app.config["LAB_TOKEN"]}
                detected = client.post(
                    f'/api/workspaces/{scene["workspace_id"]}/processing/{scene["id"]}/sphere-detect',
                    json={},
                    headers=headers,
                ).json
                page.locator("#sphere-view").select_option("2")
                page.locator("#sphere-clear").click()
                expect(page.locator("#sphere-counts")).to_contain_text("Camera 2: not selected")
                # Rectangle coordinates remain native pixels on a high-DPI CSS-scaled canvas.
                box = detected["boxes"]["2"]
                canvas = page.locator("#sphere-image")
                canvas.scroll_into_view_if_needed()
                rect = canvas.bounding_box()
                page.mouse.move(
                    rect["x"] + box[0] * rect["width"] / 640,
                    rect["y"] + box[1] * rect["height"] / 480,
                )
                page.mouse.down()
                page.mouse.move(
                    rect["x"] + box[2] * rect["width"] / 640,
                    rect["y"] + box[3] * rect["height"] / 480,
                    steps=8,
                )
                page.mouse.up()
                expect(page.locator("#sphere-counts")).to_contain_text("Camera 2: selected")
                page.locator("#sphere-reference").select_option("1")
                page.locator("#dialog-submit").click()
                first = applied(initial)
                expect(page.locator("#proc-sphere-report")).to_contain_text("Camera 1 · fixed")
                expect(
                    page.locator("input[data-step=grid_alignment][data-key=enabled]")
                ).not_to_be_checked()
                page.locator(
                    "select[data-step=sphere_alignment][data-key=reference_camera_id]"
                ).select_option("2")
                second = applied(first)
                expect(page.locator("#proc-sphere-report")).to_contain_text("Camera 2 · fixed")
                page.locator("input[data-step=sphere_alignment][data-key=enabled]").uncheck()
                off = applied(second)
                expect(page.locator("#proc-sphere-report")).to_be_empty()
                page.locator("input[data-step=sphere_alignment][data-key=enabled]").check()
                applied(off)
                page.screenshot(path="/tmp/kinect-sphere-report.png", full_page=True)
                page.locator("#proc-result-name").fill("Sphere browser result")
                page.locator("[data-proc=save-result]").click()
                expect(page.locator("#proc-status")).to_contain_text(
                    "Saved “Sphere browser result”", timeout=30000
                )
                saved = next(
                    s for s in lab.store.list("scene") if s["name"] == "Sphere browser result"
                )
                page.locator("#proc-result").select_option(saved["id"])
                applied()
                expect(page.locator("#proc-sphere-report")).to_contain_text("Camera 2 · fixed")
                assert not errors, errors
                browser.close()
                print(
                    "PASS: ball detection, native ROI drag, reference swap, exclusive alignment, toggle, save/reload"
                )
        finally:
            app.extensions["jobs"].shutdown()
            app.extensions["processing"].shutdown()


if __name__ == "__main__":
    main()
