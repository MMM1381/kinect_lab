"""Focused browser check of automatic ball boxes and prompted object filtering.

Uses an archived raw scene with valid ball boxes; restores its original draft.
Starts and stops a temporary local server. No hardware is accessed.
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
from kinect_pipeline.lab_store import LabStore

ROOT=Path(__file__).resolve().parents[2]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--workspace',required=True)
    parser.add_argument('--scene',required=True)
    parser.add_argument('--prompt',default='a spray bottle')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--browser',default='/snap/bin/chromium')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    store=LabStore(args.data_root)
    drafts=[d for d in store.list('processing_draft',args.workspace) if d['scene_id']==args.scene]
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    url=f'http://127.0.0.1:{port}'
    with (args.output/'server.log').open('w') as log:
        server=subprocess.Popen([sys.executable,str(ROOT/'modular_code/run_web.py'),'--no-open',
                                 '--data-root',str(args.data_root),'--port',str(port)],stdout=log,stderr=subprocess.STDOUT)
        try:
            http=build_opener(ProxyHandler({}));deadline=time.monotonic()+30
            while True:
                try:
                    with http.open(url,timeout=1):break
                except OSError:
                    if time.monotonic()>deadline:raise
                    time.sleep(.2)
            with sync_playwright() as pw:
                browser=pw.chromium.launch(executable_path=args.browser,headless=True,args=['--no-sandbox','--enable-unsafe-swiftshader'])
                page=browser.new_page(viewport={'width':1700,'height':1000},device_scale_factor=1)
                page.set_default_timeout(180000)
                errors=[];page.on('pageerror',lambda error:errors.append(str(error)))
                page.goto(url)
                page.locator('#workspace-select').select_option(args.workspace)
                page.locator('nav [data-view=processing]').click()
                page.wait_for_function('typeof processingEditor !== "undefined" && processingEditor?.source')
                if page.evaluate('processingEditor.source.id')!=args.scene:
                    page.locator('#proc-source').select_option(args.scene)
                def applied(previous=None):
                    page.wait_for_function('(old) => processingEditor.previewId && processingEditor.previewId !== old && processingEditor.applied === JSON.stringify(processingEditor.recipe)',arg=previous,timeout=180000)
                    expect(page.locator('#proc-status')).to_contain_text('Applied')
                applied()
                # Explicit suggestion replaces editable boxes; no silent draft changes until Apply.
                page.locator('[data-proc=multi-ball-setup]').click()
                page.locator('#multi-ball-suggest').click()
                expect(page.locator('#multi-ball-message')).to_contain_text('Suggestions ready',timeout=180000)
                expect(page.locator('#multi-ball-counts')).to_contain_text('Camera 1: 3 balls')
                expect(page.locator('#multi-ball-counts')).to_contain_text('Camera 2: 3 balls')
                page.screenshot(path=str(args.output/'suggested-balls.png'))
                page.locator('[data-delete-ball="0"]').click()
                expect(page.locator('#multi-ball-counts')).to_contain_text('Camera 1: 2 balls')
                page.locator('#multi-ball-suggest').click()
                expect(page.locator('#multi-ball-message')).to_contain_text('Suggestions ready')
                previous=page.evaluate('processingEditor.previewId');page.locator('#dialog-submit').click();applied(previous)
                # Use text input, async mask dialog, real image response and cached preview.
                page.locator('details:has(input[data-step=object_selection][data-key=enabled])').evaluate("element => { element.open = true; }")
                page.locator('input[data-step=object_selection][data-key=prompt]').fill(args.prompt)
                page.locator('[data-proc=object-masks]').click()
                expect(page.locator('#object-mask-message')).to_contain_text('Masks applied',timeout=180000)
                expect(page.locator('#object-dino option')).to_have_count(2)
                expect(page.locator('#object-sam option')).to_have_count(2)
                buttons=page.locator('[data-delete-object]')
                assert buttons.count()>0
                ids=buttons.evaluate_all('nodes => nodes.map(n => Number(n.dataset.deleteObject))')
                box=json.loads('['+buttons.first.get_attribute('data-object-box')+']')
                removed=ids[0]
                buttons.first.click()
                expect(page.locator('#object-mask-message')).to_contain_text('Masks applied',timeout=180000)
                assert page.locator(f'[data-delete-object="{removed}"]').count()==0
                if len(ids)==1:
                    expect(page.locator('#object-mask-counts')).to_contain_text('Camera 1: 0 boxes')
                # Draw a corrected region on the scaled native image. SAM must run
                # directly and assign a new ID, without reintroducing deleted boxes.
                canvas=page.locator('#object-mask-image');canvas.scroll_into_view_if_needed()
                rect=canvas.bounding_box()
                width=page.evaluate('document.querySelector("#object-mask-image").width')
                height=page.evaluate('document.querySelector("#object-mask-image").height')
                page.mouse.move(rect['x']+box[0]*rect['width']/width,rect['y']+box[1]*rect['height']/height)
                page.mouse.down()
                page.mouse.move(rect['x']+box[2]*rect['width']/width,rect['y']+box[3]*rect['height']/height,steps=6)
                page.mouse.up()
                expect(page.locator('#object-mask-message')).to_contain_text('Masks applied',timeout=180000)
                expect(page.locator('#object-boxes')).to_contain_text('manual')
                new_id=max(page.locator('[data-delete-object]').evaluate_all('nodes => nodes.map(n => Number(n.dataset.deleteObject))'))
                assert new_id>max(ids)
                page.screenshot(path=str(args.output/'edited-object-box.png'))
                page.locator('#object-mask-view').select_option('2')
                expect(page.locator('#object-boxes')).to_contain_text('Delete box')
                page.screenshot(path=str(args.output/'object-mask.png'))
                previous=page.evaluate('processingEditor.previewId');page.locator('#dialog-submit').click();applied(previous)
                expect(page.locator('#proc-object-report')).to_contain_text(args.prompt)
                selection=page.evaluate('processingEditor.recipe.steps.object_selection')
                assert selection['boxes']['1'][-1]['id']==new_id
                assert selection['boxes']['1'][-1]['origin']=='manual'
                assert selection['source_scene_id']==args.scene
                # Reopen the stored draft and verify the manual region survives.
                page.evaluate('sid => processingEditor.load(sid)',args.scene)
                applied()
                page.locator('[data-proc=object-masks]').first.click()
                expect(page.locator('#object-mask-message')).to_contain_text('Masks applied',timeout=180000)
                expect(page.locator('#object-boxes')).to_contain_text(f'Delete box {new_id} · manual')
                page.locator('#dialog [data-action=close-dialog]').last.click()
                count=page.evaluate('processingEditor.viewer.count');assert 0<count<20000,count
                page.locator('[data-proc=fit]').click();page.screenshot(path=str(args.output/'object-cloud.png'))
                previous=page.evaluate('processingEditor.previewId')
                page.locator('input[data-step=object_selection][data-key=enabled]').uncheck();applied(previous)
                assert page.evaluate('processingEditor.viewer.count')>count
                assert not errors,errors
                browser.close()
                print('PASS: model selectors; real DINO/SAM boxes; stable deletion IDs; manual SAM-only boxes; both cameras; draft reload; aligned object preview and toggle restoration; no JS errors')
        finally:
            server.terminate()
            try:server.wait(timeout=20)
            except subprocess.TimeoutExpired:server.kill();server.wait(timeout=5)
            for draft in drafts:store.save('processing_draft',draft,replace=True)


if __name__=='__main__':main()
