"""Focused browser flow: two clicks, editable ball boxes, fit/save/restore."""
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

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'modular_code'))
from check_processing_browser import seed
from test_camera_refinement import FakeSegmenter
from test_lab import demo_pixels
from kinect_pipeline.webapp import create_app
from kinect_pipeline.simulation import SimulatedAcquisition


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path);parser.add_argument('--serve',type=Path);parser.add_argument('--port',type=int)
    args=parser.parse_args()
    if args.serve:
        from waitress import create_server
        app=create_app(args.serve,SimulatedAcquisition())
        app.extensions['camera_refinement'].segmenter=FakeSegmenter()
        server=create_server(app,host='127.0.0.1',port=args.port,threads=4)
        try:server.run()
        finally:app.extensions['jobs'].shutdown();app.extensions['processing'].shutdown();server.close()
        return
    args.output.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='camera-refinement-browser-') as root:
        lab,scene,_,_=seed(root);wid=scene['workspace_id'];original=lab.workspace(wid)
        points=demo_pixels(lab.acquisition,original,'1')
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        url=f'http://127.0.0.1:{port}'
        with (args.output/'server.log').open('w') as log:
            server=subprocess.Popen([sys.executable,__file__,'--serve',root,'--port',str(port)],stdout=log,stderr=subprocess.STDOUT)
            try:
                http=build_opener(ProxyHandler({}));deadline=time.monotonic()+25
                while True:
                    try:
                        with http.open(url,timeout=1):break
                    except OSError:
                        if time.monotonic()>deadline:raise
                        time.sleep(.1)
                with sync_playwright() as pw:
                    browser=pw.chromium.launch(executable_path='/snap/bin/chromium',headless=True,args=['--no-sandbox','--enable-unsafe-swiftshader'])
                    page=browser.new_page(viewport=dict(width=1500,height=1000));page.set_default_timeout(30000)
                    errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
                    page.goto(url);page.locator('nav [data-view=setup]').click()
                    page.locator('[data-action=confirm-mounts]').click()
                    page.wait_for_function('S.data.workspace.mounts_confirmed')
                    expect(page.locator('#auto-grid')).to_be_checked()
                    canvas=page.locator('#selection-canvas');canvas.scroll_into_view_if_needed()
                    def click_native(point,selector='#selection-canvas'):
                        target=page.locator(selector);rect=target.bounding_box()
                        width=page.eval_on_selector(selector,'c=>Number(c.dataset.nativeWidth)||c.width')
                        height=page.eval_on_selector(selector,'c=>Number(c.dataset.nativeHeight)||c.height')
                        scale=min(rect['width']/width,rect['height']/height)
                        page.mouse.click(rect['x']+(rect['width']-width*scale)/2+point[0]*scale,rect['y']+(rect['height']-height*scale)/2+point[1]*scale)
                    click_native(points[0]);page.wait_for_function('S.points.length===1')
                    click_native(points[1]);page.wait_for_function('S.points.length===9 && !selectionBusy')
                    np.testing.assert_allclose(page.evaluate('S.points'),points,atol=1.5)
                    click_native(points[8]);page.wait_for_function('S.editPoint===8')
                    click_native(points[8]);page.wait_for_function('S.editPoint===null')
                    expect(page.locator('[data-action=observe-grid]')).to_be_enabled()
                    page.screenshot(path=str(args.output/'two-click-grid.png'),full_page=True)
                    page.locator('[data-action=close-round]').last.click()
                    expect(page.locator('[data-cr=start]')).to_be_visible()
                    page.locator('#cr-reference').select_option('1');page.locator('[data-cr=start]').click()
                    expect(page.locator('#cr-camera')).to_be_visible()
                    for camera in ('1','2'):
                        page.locator('#demo-camera').select_option(camera)
                        page.wait_for_function('(c)=>S.devices.some(d=>d.sensor_id==="DEMO-"+c)',arg=camera)
                        expect(page.locator('#cr-camera')).to_have_value(camera)
                        page.locator('#cr-stationary').check();page.locator('[data-cr=capture]').click()
                        page.wait_for_function('(camera)=>!S.busy && cameraRefinementPanel?.session?.pending?.captures[camera]',arg=camera,timeout=60000)
                    expect(page.locator('#dialog')).to_be_visible()
                    expect(page.locator('#dialog-title')).to_have_text('Review ball-calibration boxes')
                    # Unplugging USB after the final capture must not destroy the box editor.
                    page.evaluate('async()=>{await api("/api/demo/connect",{camera_id:""});await scan();}')
                    expect(page.locator('#multi-ball-image')).to_be_visible()
                    page.locator('#multi-ball-view').select_option('1')
                    box=page.evaluate('cameraRefinementPanel.session.pending.boxes["1"][0]')
                    page.locator('[data-delete-ball="0"]').click()
                    target=page.locator('#multi-ball-image');rect=target.bounding_box()
                    width=page.eval_on_selector('#multi-ball-image','c=>c.width');height=page.eval_on_selector('#multi-ball-image','c=>c.height')
                    a=[rect['x']+box[0]*rect['width']/width,rect['y']+box[1]*rect['height']/height]
                    b=[rect['x']+box[2]*rect['width']/width,rect['y']+box[3]*rect['height']/height]
                    page.mouse.move(*a);page.mouse.down();page.mouse.move(*b,steps=4);page.mouse.up()
                    expect(page.locator('[data-delete-ball]')).to_have_count(3)
                    page.screenshot(path=str(args.output/'review-ball-boxes.png'),full_page=True)
                    page.locator('#dialog-submit').click()
                    page.wait_for_function('!S.busy && cameraRefinementPanel?.session?.status==="review"',timeout=60000)
                    expect(page.locator('#camera-refinement-panel')).to_contain_text('Grid points and scale are excluded')
                    page.locator('[data-cr=accept]').click()
                    expect(page.locator('[data-cr=save]')).to_be_enabled()
                    page.locator('[data-cr=save]').click()
                    expect(page.locator('#camera-refinement-panel')).to_contain_text('Ball refinement saved')
                    current=lab.workspace(wid)
                    assert current['cameras']['1']['calibration_id']==original['cameras']['1']['calibration_id']
                    assert current['cameras']['2']['calibration_id']!=original['cameras']['2']['calibration_id']
                    page.locator('#camera-refinement-panel').scroll_into_view_if_needed()
                    page.screenshot(path=str(args.output/'saved-ball-refinement.png'),full_page=True)
                    page.reload();expect(page.locator('#camera-refinement-panel')).to_contain_text('Ball refinement saved')
                    page.locator('[data-cr=restore-grid]').click()
                    expect(page.locator('[data-cr=start]')).to_be_visible()
                    assert lab.workspace(wid)['cameras']['2']['calibration_id']==original['cameras']['2']['calibration_id']
                    # The original Processing box editor uses the same reusable dialog.
                    page.locator('nav [data-view=processing]').click()
                    page.wait_for_function('processingEditor?.previewId',timeout=45000)
                    page.evaluate('''()=>{const p=processingEditor;Object.assign(p.recipe.steps.multi_ball_alignment,{source_scene_id:p.source.id,boxes:{"1":[[80,80,110,110],[140,80,170,110],[100,140,130,170]],"2":[[80,80,110,110],[140,80,170,110],[100,140,130,170]]}});}''')
                    page.locator('[data-proc=multi-ball-setup]').click()
                    expect(page.locator('#multi-ball-image')).to_be_visible()
                    expect(page.locator('[data-delete-ball]')).to_have_count(3)
                    page.locator('[data-action=close-dialog]').last.click()
                    # Unequal counts are valid: a weak camera must not prevent
                    # the operator from using other reference correspondences.
                    page.evaluate('''()=>{const p=processingEditor;openBallBoxDialog({views:p.gridViews,boxes:p.recipe.steps.multi_ball_alignment.boxes,modal,reference:'1',autoSuggest:false,isAlive:()=>p.alive,onApply:async boxes=>{window.partialBoxes=boxes;}});}''')
                    page.locator('#multi-ball-view').select_option('2')
                    page.locator('[data-delete-ball="0"]').click()
                    page.locator('#dialog-submit').click()
                    page.wait_for_function('window.partialBoxes?.["2"]?.length===2')
                    assert page.evaluate('partialBoxes["1"].length')==3
                    assert not errors,errors
                    browser.close()
                    print('PASS: two-click grid fill and point correction; sequential ball captures; automatic editable boxes; all-point fit; save/reload/restore; existing Processing box editor; no browser errors')
            finally:
                server.terminate()
                try:server.wait(timeout=15)
                except subprocess.TimeoutExpired:server.kill();server.wait(timeout=5)


if __name__=='__main__':main()
