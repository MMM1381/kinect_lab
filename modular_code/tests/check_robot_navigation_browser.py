"""Check ten-point-only navigation, cached shells and retired-view migration."""
import argparse
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import build_opener, ProxyHandler
from playwright.sync_api import sync_playwright, expect

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'modular_code'))
from kinect_pipeline.lab import Lab
from kinect_pipeline.simulation import SimulatedAcquisition


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='robot-navigation-') as root:
        lab=Lab(root,SimulatedAcquisition());workspace=lab.create_workspace('Navigation check',1)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        url=f'http://127.0.0.1:{port}'
        with (args.output/'server.log').open('w') as log:
            server=subprocess.Popen([sys.executable,str(ROOT/'modular_code/run_web.py'),'--demo','--no-open',
                '--data-root',root,'--port',str(port)],stdout=log,stderr=subprocess.STDOUT)
            try:
                http=build_opener(ProxyHandler({}));deadline=time.monotonic()+25
                while True:
                    try:
                        with http.open(url,timeout=1):break
                    except OSError:
                        if time.monotonic()>deadline:raise
                        time.sleep(.1)
                with sync_playwright() as pw:
                    browser=pw.chromium.launch(executable_path='/snap/bin/chromium',headless=True,
                        args=['--no-sandbox','--enable-unsafe-swiftshader'])
                    page=browser.new_page(viewport=dict(width=1500,height=1000));page.set_default_timeout(20000)
                    errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
                    page.goto(url)
                    expect(page.locator('nav [data-view=robot]')).to_have_count(0)
                    expect(page.locator('nav [data-view=robot_frame]')).to_have_count(1)
                    page.locator('#workspace-select').select_option('')
                    expect(page.locator('#content')).to_contain_text('Ten target positions')
                    assert 'translation-only' not in page.locator('body').inner_text().lower()
                    page.locator('#workspace-select').select_option(workspace['id'])
                    for view in ['overview','setup','verify','robot_frame','scene','diagnostics']:
                        page.locator(f'nav [data-view={view}]').click()
                        assert 'Robot origin' not in page.locator('body').inner_text()
                        assert 'translation-only' not in page.locator('body').inner_text().lower()
                    # Simulate an old browser state and a still-cached Jinja shell.
                    page.evaluate('wid => {localStorage.setItem("kinect-ui-"+wid,JSON.stringify({view:"robot",camera:"1"}));localStorage.setItem("kinect-workspace",wid);}',workspace['id'])
                    def cached_shell(route):
                        response=route.fetch()
                        body=response.text().replace('<nav aria-label="Workspace navigation">',
                            '<nav aria-label="Workspace navigation"><button data-action="nav" data-view="robot">Robot origin</button>')
                        route.fulfill(response=response,body=body)
                    page.route(url+'/',cached_shell)
                    page.reload()
                    expect(page.locator('#rf-offset')).to_be_visible()
                    expect(page.locator('nav [data-view=robot]')).to_have_count(0)
                    expect(page.locator('#page-title')).to_have_text('Robot-frame calibration')
                    assert page.evaluate('S.view')=='robot_frame'
                    assert page.evaluate('wid => JSON.parse(localStorage.getItem("kinect-ui-"+wid)).view',workspace['id'])=='robot_frame'
                    expect(page.locator('[data-action=register-robot]')).to_have_count(0)
                    expect(page.locator('[data-action=capture-anchor]')).to_have_count(0)
                    page.screenshot(path=str(args.output/'robot-frame-navigation.png'),full_page=True)
                    assert not errors,errors
                    browser.close()
                    print('PASS: one robot tab; ten-point onboarding/readiness; cached old tab removed; old saved view redirects; no legacy controls or browser errors')
            finally:
                server.terminate()
                try:server.wait(timeout=15)
                except subprocess.TimeoutExpired:server.kill();server.wait(timeout=5)


if __name__=='__main__':main()
