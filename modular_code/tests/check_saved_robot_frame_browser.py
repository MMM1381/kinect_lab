"""Check offline robot-coordinate picking against a saved workspace, without hardware confirmation."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import numpy as np
from urllib.request import build_opener, ProxyHandler
from playwright.sync_api import sync_playwright, expect

ROOT=Path(__file__).resolve().parents[2]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--workspace',required=True)
    parser.add_argument('--scene',required=True)
    parser.add_argument('--fit')
    parser.add_argument('--compare-fit')
    parser.add_argument('--compare-scene')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    url=f'http://127.0.0.1:{port}'
    with (args.output/'server.log').open('w') as log:
        process=subprocess.Popen([sys.executable,str(ROOT/'modular_code/run_web.py'),'--no-open',
             '--data-root',str(args.data_root.resolve()),'--port',str(port)],stdout=log,stderr=subprocess.STDOUT)
        try:
            http=build_opener(ProxyHandler({}));deadline=time.monotonic()+30
            while True:
                try:
                    with http.open(url,timeout=1):break
                except OSError:
                    if time.monotonic()>deadline:raise
                    time.sleep(.1)
            with sync_playwright() as pw:
                browser=pw.chromium.launch(executable_path='/snap/bin/chromium',headless=True,
                    args=['--no-sandbox','--enable-unsafe-swiftshader'])
                page=browser.new_page(viewport=dict(width=1600,height=1100));page.set_default_timeout(30000)
                errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
                page.goto(url);page.locator('#workspace-select').select_option(args.workspace)
                page.locator('nav [data-view=robot_frame]').click()
                entries=[(args.fit,args.scene)]
                if args.compare_fit:
                    assert args.compare_scene,'--compare-scene is required with --compare-fit'
                    entries.append((args.compare_fit,args.compare_scene))
                selections=[]
                for fit_id,scene_id in entries:
                    expect(page.locator('#rf-cloud')).to_be_enabled()
                    if fit_id:
                        page.locator('#rf-fit').select_option(fit_id)
                        page.wait_for_function('id => robotFramePanel?.registration?.id===id',arg=fit_id)
                    page.locator('#rf-cloud').select_option(scene_id)
                    try:
                        page.wait_for_function('id => robotFramePanel?.cloudInfo?.scene_id===id && robotFramePanel.viewer?.count > 0',arg=scene_id)
                    except Exception:
                        page.screenshot(path=str(args.output/'failure.png'),full_page=True)
                        print(page.evaluate('() => ({info:robotFramePanel?.cloudInfo,draft:robotFramePanel?.draft,fit:robotFramePanel?.registration?.id,count:robotFramePanel?.viewer?.count,status:document.querySelector("#rf-cloud-status")?.textContent,body:document.body.innerText.slice(-1800)})'),flush=True)
                        raise
                    state=page.evaluate('robotFramePanel.state.workspace')
                    assert state['robot_inspection_available'] and not state['robot_current'],state
                    assert not state['mounts_confirmed'],state
                    expect(page.locator('#robot-frame-panel')).to_contain_text('Saved robot frame')
                    expect(page.locator('#robot-frame-panel')).to_contain_text('Offline inspection')
                    if fit_id:assert page.evaluate('robotFramePanel.cloudInfo.registration_id')==fit_id
                    # Focus the working volume for the screenshot without altering cloud rows.
                    page.evaluate('() => {const v=robotFramePanel.viewer;v.target=[0,0,-.65];v.radius=.4;v.distance=1.3;v.draw();}')
                    canvas=page.locator('#rf-cloud-canvas');canvas.scroll_into_view_if_needed()
                    pixel=page.evaluate('''() => {const v=robotFramePanel.viewer,r=v.canvas.getBoundingClientRect();
                      for(let i=0;i<v.count;i+=29){const p=v.project(v.points.subarray(i*3,i*3+3));
                        if(p&&p.x>r.width*.3&&p.x<r.width*.7&&p.y>r.height*.3&&p.y<r.height*.7)return [p.x,p.y];}
                      return null;}''')
                    assert pixel,'No projected point in the working area'
                    rect=canvas.bounding_box();page.mouse.click(rect['x']+pixel[0],rect['y']+pixel[1])
                    page.wait_for_function('robotFramePanel.selection.length>0')
                    point=page.evaluate('robotFramePanel.selection[0]')
                    assert len(point['xyz_cm'])==3
                    expect(page.locator('#rf-selected')).to_contain_text(str(point['index']))
                    expect(page.locator('#rf-export-links')).to_contain_text('Download NPZ')
                    exports=page.evaluate('robotFramePanel.state.exports')
                    exported=next(e for e in exports if e['scene_id']==scene_id and e['registration_id']==point['registration_id'])
                    with np.load(args.data_root/exported['cloud']) as cloud:
                        np.testing.assert_allclose(point['xyz_m'],cloud['points'][point['index']],atol=2e-7)
                    page.locator('summary').filter(has_text='Compare saved calibration fits').click()
                    page.screenshot(path=str(args.output/f'offline-point-selection-{point["registration_id"][:8]}.png'),full_page=True)
                    selections.append(dict(point=point,scene_id=scene_id,registration_id=point['registration_id']))
                    assert page.evaluate('robotFramePanel.state.workspace.robot_registration_id')==state['robot_registration_id']
                assert not errors,errors
                (args.output/'result.json').write_text(json.dumps(dict(selections=selections,browser_errors=errors,
                    hardware_confirmed=False),indent=2))
                browser.close()
                print('PASS: offline saved-frame loading, point picking, coordinate display and existing exports; no hardware/origin confirmation')
        finally:
            process.terminate()
            try:process.wait(timeout=20)
            except subprocess.TimeoutExpired:process.kill();process.wait(timeout=5)


if __name__=='__main__':main()
