"""Focused temporal editor/heatmap test; Flask client, no listening server or hardware."""

import argparse
from pathlib import Path
import sys, tempfile
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modular_code"))
from test_grid_alignment import seed_grid
from kinect_pipeline.webapp import create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as root:
        lab, scene = seed_grid(root)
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
                page.locator("input[data-step=temporal_fusion][data-key=enabled]").check()
                mean = applied(initial)
                expect(page.locator("#proc-temporal-report")).to_contain_text(
                    "Outlier-rejected mean"
                )
                page.locator("#proc-display").select_option("support")
                assert page.evaluate("processingEditor.viewer.support.some(v=>v>0)")
                page.locator("#proc-display").select_option("spread")
                page.locator("#proc-display").select_option("temporal")
                assert page.evaluate("processingEditor.viewer.flags.some(v=>v&4)")
                page.locator("select[data-step=temporal_fusion][data-key=method]").select_option(
                    "median"
                )
                median = applied(mean)
                expect(page.locator("#proc-temporal-report")).to_contain_text("Median")
                page.locator("#proc-display").select_option("provenance")
                page.screenshot(path="/tmp/kinect-temporal-editor.png", full_page=True)
                page.locator("input[data-step=temporal_fusion][data-key=enabled]").uncheck()
                off = applied(median)
                expect(page.locator("#proc-temporal-report")).to_be_empty()
                assert page.evaluate("processingEditor.viewer.flags.every(v=>(v&4)===0)")
                page.locator("input[data-step=temporal_fusion][data-key=enabled]").check()
                applied(off)
                page.locator("#proc-result-name").fill("Temporal browser result")
                page.locator("[data-proc=save-result]").click()
                expect(page.locator("#proc-status")).to_contain_text(
                    "Saved “Temporal browser result”", timeout=30000
                )
                saved = next(
                    s for s in lab.store.list("scene") if s["name"] == "Temporal browser result"
                )
                page.locator("#proc-result").select_option(saved["id"])
                applied()
                expect(page.locator("#proc-temporal-report")).to_contain_text("Median")
                assert not errors, errors
                assert page.evaluate("processingEditor.viewer.gl.getError()") == 0
                browser.close()
                print(
                    "PASS: temporal modes, support/spread/provenance overlays, off toggle, save/reload, WebGL"
                )
        finally:
            app.extensions["jobs"].shutdown()
            app.extensions["processing"].shutdown()


if __name__ == "__main__":
    main()
