"""Focused manual-box browser check against an imported archived raw scene.

Run with --data-root, --workspace and --scene identifying a saved raw scene whose
draft already contains valid ball boxes. A temporary server is stopped on exit.
"""

import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import build_opener, ProxyHandler

from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--workspace', required=True)
    parser.add_argument('--scene', required=True)
    parser.add_argument('--browser', default='/snap/bin/chromium')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    url = f'http://127.0.0.1:{port}'
    with (args.output/'server.log').open('w') as log:
        server = subprocess.Popen([sys.executable, str(ROOT/'modular_code/run_web.py'),
                                   '--no-open', '--data-root', str(args.data_root), '--port', str(port)],
                                  stdout=log, stderr=subprocess.STDOUT)
        try:
            http = build_opener(ProxyHandler({}))
            deadline = time.monotonic()+30
            while True:
                try:
                    with http.open(url, timeout=1):
                        break
                except OSError:
                    if time.monotonic() > deadline:
                        raise RuntimeError('Temporary server failed to start')
                    time.sleep(.1)
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True, executable_path=args.browser,
                                            args=['--no-sandbox', '--enable-unsafe-swiftshader'])
                page = browser.new_page(viewport=dict(width=1536, height=1100))
                errors = []
                page.on('pageerror', lambda error: errors.append(str(error)))
                page.goto(url)
                page.locator('#workspace-select').select_option(args.workspace)
                page.locator('nav [data-view=processing]').click()
                page.wait_for_function('typeof processingEditor !== "undefined" && processingEditor?.source')
                if page.evaluate('processingEditor.source.id') != args.scene:
                    page.locator('#proc-source').select_option(args.scene)

                def applied(previous=None):
                    page.wait_for_function('previous => processingEditor?.previewId && processingEditor.previewId !== previous && document.querySelector("#proc-status")?.classList.contains("applied")',
                                           arg=previous, timeout=120000)
                    return page.evaluate('processingEditor.previewId')

                applied()
                assert page.locator('input[data-step=grid_alignment]').count() == 0
                assert page.locator('input[data-step=sphere_alignment]').count() == 0
                assert page.locator('input[data-step=multi_ball_alignment]').count() == 2
                expect(page.locator('#proc-multi-ball-report')).to_contain_text('Multi-ball alignment applied')
                initial = page.evaluate('structuredClone(processingEditor.recipe.steps.multi_ball_alignment)')
                assert min(map(len, initial['boxes'].values())) >= 3
                page.locator('[data-proc=multi-ball-setup]').click()
                expect(page.locator('#dialog')).to_be_visible()
                assert page.locator('#sphere-detect').count() == 0
                canvas = page.locator('#multi-ball-image')
                canvas.scroll_into_view_if_needed()
                box = initial['boxes']['1'][0]
                page.locator('[data-delete-ball="0"]').click()
                expect(page.locator('#multi-ball-counts')).to_contain_text('Camera 1: 2 balls')
                canvas.scroll_into_view_if_needed()
                rect = canvas.bounding_box()
                width = page.evaluate('document.querySelector("#multi-ball-image").width')
                height = page.evaluate('document.querySelector("#multi-ball-image").height')
                page.mouse.move(rect['x']+box[0]*rect['width']/width, rect['y']+box[1]*rect['height']/height)
                page.mouse.down()
                page.mouse.move(rect['x']+box[2]*rect['width']/width, rect['y']+box[3]*rect['height']/height, steps=5)
                page.mouse.up()
                expect(page.locator('#multi-ball-counts')).to_contain_text('Camera 1: 3 balls')
                page.screenshot(path=str(args.output/'ball-boxes.png'))
                previous = page.evaluate('processingEditor.previewId')
                page.locator('#dialog-submit').click()
                applied(previous)
                # Reference swapping must be available, and it must apply.
                previous = page.evaluate('processingEditor.previewId')
                page.locator('select[data-step=multi_ball_alignment][data-key=reference_camera_id]').select_option('2')
                applied(previous)
                expect(page.locator('#proc-multi-ball-report')).to_contain_text('Camera 2 stays fixed')
                previous = page.evaluate('processingEditor.previewId')
                page.locator('select[data-step=multi_ball_alignment][data-key=reference_camera_id]').select_option('1')
                applied(previous)
                # Restore exact original boxes after exercising delete/draw.
                previous = page.evaluate('processingEditor.previewId')
                page.evaluate('value => { processingEditor.recipe.steps.multi_ball_alignment = value; processingEditor.schedule(0); }', initial)
                applied(previous)
                previous = page.evaluate('processingEditor.previewId')
                page.locator('input[data-step=multi_ball_alignment][data-key=enabled]').uncheck()
                applied(previous)
                expect(page.locator('#proc-multi-ball-report')).to_be_empty()
                previous = page.evaluate('processingEditor.previewId')
                page.locator('input[data-step=multi_ball_alignment][data-key=enabled]').check()
                applied(previous)
                page.locator('[data-proc=fit]').click()
                page.screenshot(path=str(args.output/'multi-ball-preview.png'))
                assert not errors, errors
                browser.close()
                print('PASS: hidden legacy controls; manual box deletion/drawing; automatic fit/matching; reference swap; toggle preview; no browser errors')
        finally:
            server.terminate()
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=5)


if __name__ == '__main__':
    main()
