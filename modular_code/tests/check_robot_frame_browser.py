"""Exercise the ten-position robot-frame wizard using isolated synthetic cameras."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import build_opener,ProxyHandler
import numpy as np
from playwright.sync_api import sync_playwright,expect
from kinect_pipeline.simulation import SimulatedAcquisition
from test_sphere_alignment import seed_sphere
from test_robot_frame import TARGETS,TRUE

ROOT=Path(__file__).resolve().parents[2]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--browser',default='/snap/bin/chromium')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='robot-frame-ui-') as temporary:
        lab,scene=seed_sphere(temporary);wid=scene['workspace_id']
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        url=f'http://127.0.0.1:{port}'
        with (args.output/'server.log').open('w') as log:
            server=subprocess.Popen([sys.executable,str(ROOT/'modular_code/run_web.py'),'--demo','--no-open','--data-root',temporary,'--port',str(port)],stdout=log,stderr=subprocess.STDOUT)
            try:
                http=build_opener(ProxyHandler({}));deadline=time.monotonic()+30
                while True:
                    try:
                        with http.open(url,timeout=1):break
                    except OSError:
                        if time.monotonic()>deadline:raise
                        time.sleep(.15)
                with sync_playwright() as pw:
                    browser=pw.chromium.launch(executable_path=args.browser,headless=True,args=['--no-sandbox','--enable-unsafe-swiftshader'])
                    page=browser.new_page(viewport=dict(width=1600,height=1100));page.set_default_timeout(120000)
                    errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
                    page.goto(url);page.locator('#workspace-select').select_option(wid)
                    page.locator('[data-action=confirm-mounts]').first.click()
                    page.locator('nav [data-view=robot_frame]').click()
                    page.locator('#rf-camera').select_option('1');page.locator('#rf-offset').fill('9.5')
                    page.locator('[data-rf=start]').click()
                    expect(page.locator('#robot-frame-panel')).to_contain_text('Position 1 of 10')
                    for index,target in enumerate(TARGETS,1):
                        small=(TRUE.apply(target)+[0,0,.095])*100
                        for axis,value in zip('xyz',small):page.locator('#rf-'+axis).fill(str(value))
                        page.locator('[data-rf=capture]').click()
                        page.wait_for_function('robotFramePanel?.session?.pending && !robotFramePanel.state.busy',timeout=120000)
                        if index==1:
                            center=SimulatedAcquisition().pose('1').inverse().apply(target)
                            pixel=np.array([625*center[0]/center[2]+320,-625*center[1]/center[2]+240]);r=625*.025/center[2]
                            box=np.r_[pixel-r-8,pixel+r+8]
                            canvas=page.locator('#rf-target');canvas.scroll_into_view_if_needed()
                            page.wait_for_function('document.querySelector("#rf-target")?.width === 640')
                            rect=canvas.bounding_box()
                            page.mouse.move(rect['x']+box[0]*rect['width']/640,rect['y']+box[1]*rect['height']/480);page.mouse.down()
                            page.mouse.move(rect['x']+box[2]*rect['width']/640,rect['y']+box[3]*rect['height']/480,steps=7);page.mouse.up()
                        page.wait_for_function('robotFramePanel?.session?.pending?.measurement && !robotFramePanel.state.busy',timeout=120000)
                        expect(page.locator('#rf-target-hint')).to_contain_text('Disk measured')
                        if index==1:page.screenshot(path=str(args.output/'first-target.png'),full_page=True)
                        page.locator('[data-rf=accept]').click()
                        page.wait_for_function('n => robotFramePanel?.session && !robotFramePanel.session.pending && Object.keys(robotFramePanel.session.samples).length===n',arg=index)
                    page.locator('[data-rf=fit]').click()
                    page.wait_for_function('robotFramePanel?.session?.status === "fitted" && !robotFramePanel.state.busy')
                    page.screenshot(path=str(args.output/'fit-report.png'),full_page=True)
                    report=page.evaluate('robotFramePanel.session.report');assert report['rms_mm']<2,report
                    page.locator('[data-rf=activate]').click()
                    expect(page.locator('#rf-cloud')).to_be_enabled()
                    page.locator('#rf-cloud').select_option(scene['id'])
                    page.wait_for_function('robotFramePanel?.cloudInfo && robotFramePanel.viewer?.count > 0')
                    # Click an actual projected cloud vertex, exercising the row-index API.
                    canvas=page.locator('#rf-cloud-canvas');canvas.scroll_into_view_if_needed()
                    pixel=page.evaluate('''() => { const v=robotFramePanel.viewer; const p=v.project(v.points.subarray(300,303)); return p ? [p.x,p.y] : null; }''')
                    assert pixel
                    rect=canvas.bounding_box();page.mouse.click(rect['x']+pixel[0],rect['y']+pixel[1])
                    expect(page.locator('#rf-selected')).to_contain_text('cm')
                    page.wait_for_function('robotFramePanel.selection.length > 0')
                    point=page.evaluate('robotFramePanel.selection[0]');assert len(point['xyz_cm'])==3
                    page.screenshot(path=str(args.output/'robot-point.png'),full_page=True)
                    page.locator('#rf-cloud').select_option('')
                    page.wait_for_function('!robotFramePanel.cloudInfo && robotFramePanel.viewer.count === 0 && robotFramePanel.selection.length === 0')
                    page.locator('#rf-cloud').select_option(scene['id'])
                    page.wait_for_function('robotFramePanel?.cloudInfo && robotFramePanel.viewer?.count > 0')
                    page.locator('[data-rf=export]').click()
                    page.wait_for_function('robotFramePanel?.state?.exports?.length>0 && !robotFramePanel.state.busy')
                    expect(page.locator('#rf-export-links')).to_contain_text('Download PLY')
                    # A reset invalidates live use; explicit saved-fit inspection remains available.
                    page.locator('[data-rf=restart]').click()
                    page.wait_for_function('robotFramePanel?.workspace && !robotFramePanel.workspace.robot_current')
                    expect(page.locator('#robot-frame-panel')).to_contain_text('Saved robot frame')
                    assert not errors,errors
                    (args.output/'result.json').write_text(json.dumps(dict(report=report,picked_point=point,browser_errors=errors),indent=2))
                    browser.close()
                    print('PASS: first-box learning; ten guided captures; cm offset; fit/activation; 3D point picking; rigid export; restart invalidation; no browser errors')
            finally:
                server.terminate()
                try:server.wait(timeout=20)
                except subprocess.TimeoutExpired:server.kill();server.wait(timeout=5)


if __name__=='__main__':main()
