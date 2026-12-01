"""Focused browser check of saved-scene and processing handedness switches."""
import argparse
from io import BytesIO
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
sys.path.insert(0, str(ROOT / 'modular_code'))
from check_processing_browser import seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='shared-basis-browser-') as root:
        lab, scene, _, _ = seed(root)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
        url = f'http://127.0.0.1:{port}'
        with (args.output / 'server.log').open('w') as log:
            server = subprocess.Popen([sys.executable, str(ROOT/'modular_code/run_web.py'),
                '--demo','--no-open','--data-root',root,'--port',str(port)], stdout=log, stderr=subprocess.STDOUT)
            try:
                http = build_opener(ProxyHandler({})); deadline = time.monotonic()+25
                while True:
                    try:
                        with http.open(url, timeout=1): break
                    except OSError:
                        if time.monotonic()>deadline: raise
                        time.sleep(.1)
                with sync_playwright() as pw:
                    browser = pw.chromium.launch(executable_path='/snap/bin/chromium', headless=True,
                        args=['--no-sandbox','--enable-unsafe-swiftshader'])
                    page = browser.new_page(viewport=dict(width=1500,height=1000)); page.set_default_timeout(20000)
                    errors=[]; page.on('pageerror',lambda error:errors.append(str(error)))
                    page.goto(url)
                    page.locator('nav [data-view=setup]').click()
                    expect(page.locator('#shared-handedness')).not_to_be_checked()
                    page.locator('#shared-handedness').check()
                    page.wait_for_function('S.data.workspace.shared_frame.handedness === "left"')
                    expect(page.locator('#shared-handedness')).to_be_checked()
                    page.screenshot(path=str(args.output/'grid-left-handed.png'),full_page=True)
                    page.locator('nav [data-view=scene]').click()
                    expect(page.locator('.scene-viewer')).to_have_attribute('src',
                        f'/api/workspaces/{scene["workspace_id"]}/shared-cloud/{scene["id"]}/viewer?handedness=left')
                    expect(page.frame_locator('.scene-viewer').locator('body')).to_contain_text('left-handed')
                    cloud_url=f'{url}/api/workspaces/{scene["workspace_id"]}/shared-cloud/{scene["id"]}/cloud?handedness=left'
                    with http.open(cloud_url,timeout=15) as response, np.load(BytesIO(response.read())) as converted:
                        with np.load(lab.store.artifact(scene['cloud'])) as original:
                            np.testing.assert_array_equal(converted['points'], original['points']*[1,1,-1])
                    page.locator('nav [data-view=processing]').click()

                    def applied(previous=None):
                        page.wait_for_function('(previous)=>processingEditor?.previewId && processingEditor.previewId!==previous && document.querySelector("#proc-status")?.classList.contains("applied")', arg=previous, timeout=45000)
                        return page.evaluate('processingEditor.previewId')

                    current=applied(); expect(page.locator('#proc-handedness')).to_be_checked()
                    page.locator('#proc-preset').select_option('builtin:raw'); current=applied(current)
                    before=page.evaluate('Array.from(processingEditor.viewer.points.slice(0,90))')
                    page.locator('#proc-handedness').uncheck(); current=applied(current)
                    right=page.evaluate('Array.from(processingEditor.viewer.points.slice(0,90))')
                    np.testing.assert_array_equal(np.array(before).reshape(-1,3)*[1,1,-1],np.array(right).reshape(-1,3))
                    page.locator('#proc-handedness').check(); current=applied(current)
                    np.testing.assert_array_equal(before,page.evaluate('Array.from(processingEditor.viewer.points.slice(0,90))'))
                    expect(page.locator('#proc-status')).to_contain_text('left-handed')
                    page.locator('#proc-result-name').fill('Left-handed browser result')
                    page.locator('[data-proc=save-result]').click()
                    page.wait_for_function('processingEditor?.results.some(s=>s.name==="Left-handed browser result")',timeout=30000)
                    saved=next(s for s in lab.store.list('scene',scene['workspace_id']) if s['name']=='Left-handed browser result')
                    with np.load(lab.store.artifact(saved['cloud'])) as output, np.load(lab.store.artifact(scene['cloud'])) as original:
                        np.testing.assert_array_equal(output['points'],original['points']*[1,1,-1])
                    page.screenshot(path=str(args.output/'processing-left-handed.png'),full_page=True)
                    page.reload(); applied()
                    expect(page.locator('#proc-handedness')).to_be_checked()
                    assert not errors,errors
                    browser.close()
                    print('PASS: grid and saved-scene switch; actual left-handed downloads; preview round trip; saved result; reload persistence; no browser errors')
            finally:
                server.terminate()
                try: server.wait(timeout=15)
                except subprocess.TimeoutExpired: server.kill(); server.wait(timeout=5)


if __name__=='__main__': main()
