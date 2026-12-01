"""Focused grid-picker/preview browser check using Flask's in-process client."""

import argparse
from pathlib import Path
import sys
import tempfile
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modular_code"))
from test_grid_alignment import seed_grid
from kinect_pipeline.webapp import create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser")
    parser.add_argument("--screenshots", type=Path, default=Path("/tmp/kinect-grid-alignment"))
    args = parser.parse_args()
    args.screenshots.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        lab, scene = seed_grid(directory)
        app = create_app(directory, lab.acquisition)
        client = app.test_client()
        try:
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

                page.route("http://localhost/**", serve)
                page.goto("http://localhost/")
                page.locator("nav [data-view=processing]").click()

                def applied(previous=None):
                    try:
                        page.wait_for_function(
                            '(previous)=>processingEditor?.previewId && processingEditor.previewId!==previous && document.querySelector("#proc-status")?.classList.contains("applied")',
                            arg=previous,
                            timeout=20000,
                        )
                    except Exception:
                        print(
                            "Browser errors:",
                            errors,
                            "Body:",
                            page.locator("body").inner_text()[-5000:],
                            flush=True,
                        )
                        page.screenshot(path=str(args.screenshots / "failure.png"), full_page=True)
                        raise
                    return page.evaluate("processingEditor.previewId")

                initial = applied()
                page.locator("[data-proc=grid-setup]").click()
                expect(page.locator("#dialog")).to_be_visible()
                page.locator("#grid-detect").click()
                expect(page.locator("#grid-counts")).to_have_text(
                    "Camera 1: 9/9 · Camera 2: 9/9", timeout=15000
                )
                page.locator("#grid-view").select_option("2")
                page.locator("#grid-undo").click()
                expect(page.locator("#grid-counts")).to_contain_text("Camera 2: 8/9")
                # Re-detection restores the dot, and native image coordinates work
                # with a CSS-scaled, high-DPI canvas when marking manually.
                page.locator("#grid-detect").click()
                expect(page.locator("#grid-counts")).to_contain_text("Camera 2: 9/9")
                detections = client.post(
                    f'/api/workspaces/{scene["workspace_id"]}/processing/{scene["id"]}/grid-detect',
                    json={},
                    headers={"X-Lab-Token": app.config["LAB_TOKEN"]},
                ).json
                page.locator("#grid-undo").click()
                pixel = detections["pixels"]["2"][-1]
                canvas = page.locator("#grid-image")
                rect = canvas.bounding_box()
                canvas.click(
                    position={
                        "x": pixel[0] * rect["width"] / 640,
                        "y": pixel[1] * rect["height"] / 480,
                    }
                )
                expect(page.locator("#grid-counts")).to_contain_text("Camera 2: 9/9", timeout=15000)
                page.screenshot(path=str(args.screenshots / "grid-picker.png"), full_page=True)
                page.locator("#grid-reference").select_option("1")
                page.locator("#dialog-submit").click()
                first = applied(initial)
                expect(page.locator("#proc-grid-report")).to_contain_text("Camera 1 · fixed")
                expect(page.locator("#proc-grid-report")).to_contain_text("Held-out max")
                page.locator(
                    "select[data-step=grid_alignment][data-key=reference_camera_id]"
                ).select_option("2")
                second = applied(first)
                expect(page.locator("#proc-grid-report")).to_contain_text("Camera 2 · fixed")
                page.locator("select[data-step=grid_alignment][data-key=mode]").select_option(
                    "rigid"
                )
                rigid = applied(second)
                expect(page.locator("#proc-grid-report")).to_contain_text("Rotation + translation")
                expect(page.locator("#proc-grid-report")).to_contain_text("Translation-only RMS")
                # Explicit labels must be chosen deliberately; switching methods
                # clears old per-view numbering and disables unordered detection.
                page.locator("[data-proc=grid-setup]").click()
                page.locator("#grid-matching").select_option("ordered")
                expect(page.locator("#grid-detect")).to_be_disabled()
                expect(page.locator("#grid-counts")).to_have_text("Camera 1: 0/9 · Camera 2: 0/9")
                first_job = client.get(
                    f'/api/workspaces/{scene["workspace_id"]}/processing/previews/{first}'
                ).json
                columns = first_job["report"]["grid_alignment"]["views"]["2"]["matched_indices"]
                for camera, indices in [("1", range(9)), ("2", columns)]:
                    page.locator("#grid-view").select_option(camera)
                    for count, index in enumerate(indices, 1):
                        pixel = detections["pixels"][camera][index]
                        rect = canvas.bounding_box()
                        canvas.click(
                            position={
                                "x": pixel[0] * rect["width"] / 640,
                                "y": pixel[1] * rect["height"] / 480,
                            }
                        )
                        expect(page.locator("#grid-counts")).to_contain_text(
                            f"Camera {camera}: {count}/9"
                        )
                page.locator("#dialog-submit").click()
                second = applied(rigid)
                assert (
                    page.evaluate("processingEditor.recipe.steps.grid_alignment.matching")
                    == "ordered"
                )

                page.locator("input[data-step=grid_alignment][data-key=enabled]").uncheck()
                applied(second)
                expect(page.locator("#proc-grid-report")).to_be_empty()
                page.locator("input[data-step=grid_alignment][data-key=enabled]").check()
                applied()
                expect(page.locator("#proc-grid-report")).to_contain_text("Camera 2 · fixed")
                page.screenshot(path=str(args.screenshots / "grid-report.png"), full_page=True)
                page.locator("#proc-result-name").fill("Grid browser result")
                page.locator("[data-proc=save-result]").click()
                expect(page.locator("#proc-status")).to_contain_text(
                    "Saved “Grid browser result”", timeout=30000
                )
                saved = next(
                    s for s in lab.store.list("scene") if s["name"] == "Grid browser result"
                )
                page.locator("#proc-result").select_option(saved["id"])
                applied()
                expect(page.locator("#proc-grid-report")).to_contain_text("Rotation + translation")
                assert (
                    page.evaluate("processingEditor.recipe.steps.grid_alignment.matching")
                    == "ordered"
                )
                assert not errors, errors
                browser.close()
                print(
                    "PASS: detect, ordered manual labels, native coordinates, rigid/translation modes, reference swap, toggle, saved result/reload; no listening server"
                )
        finally:
            app.extensions["jobs"].shutdown()
            app.extensions["processing"].shutdown()


if __name__ == "__main__":
    main()
