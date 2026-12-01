"""Focused Chromium check for USB polling, prompt editing and slow model previews."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import build_opener, ProxyHandler

import numpy as np
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'modular_code'))
from check_processing_browser import seed
from kinect_pipeline.simulation import SimulatedAcquisition
from kinect_pipeline.webapp import create_app


class SlowSegmenter:
    def __init__(self):
        self.calls = []
        self.cancelled = 0

    def segment(self,rgb,prompt,purpose,progress,**kwargs):
        self.calls.append(prompt)
        try:
            for _ in range(80):
                progress.check()
                time.sleep(.05)
        except InterruptedError:
            self.cancelled += 1
            raise
        mask = np.zeros(rgb.shape[:2],bool)
        mask[170:310,240:400] = True
        return mask[None],dict(key='synthetic',detections=[])

    def shutdown(self):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serve',type=Path)
    parser.add_argument('--port',type=int)
    parser.add_argument('--output',type=Path,default=ROOT/'modular_code/data/lab/validation/processing_refresh_browser')
    args = parser.parse_args()
    if args.serve:
        from waitress import create_server
        app = create_app(args.serve,SimulatedAcquisition())
        service = app.extensions['processing']
        service.segmenter.shutdown()
        service.segmenter = SlowSegmenter()
        service.engine.segmenter = service.segmenter
        @app.get('/test/model-calls')
        def model_calls():
            return dict(calls=service.segmenter.calls,cancelled=service.segmenter.cancelled)
        server = create_server(app,host='127.0.0.1',port=args.port,threads=4)
        try:
            server.run()
        finally:
            app.extensions['jobs'].shutdown();service.shutdown();server.close()
        return
    args.output.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='processing-refresh-') as root:
        seed(root)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0));port = sock.getsockname()[1]
        url = f'http://127.0.0.1:{port}'
        with (args.output/'server.log').open('w') as log:
            process = subprocess.Popen([sys.executable,__file__,'--serve',root,'--port',str(port)],stdout=log,stderr=subprocess.STDOUT)
            try:
                http = build_opener(ProxyHandler({}));deadline = time.monotonic()+25
                while True:
                    try:
                        with http.open(url,timeout=1):
                            break
                    except OSError:
                        if time.monotonic()>deadline:
                            raise
                        time.sleep(.1)
                with sync_playwright() as pw:
                    browser = pw.chromium.launch(executable_path='/snap/bin/chromium',headless=True,args=['--no-sandbox','--enable-unsafe-swiftshader'])
                    page = browser.new_page(viewport=dict(width=1500,height=1050))
                    page.set_default_timeout(30000)
                    errors = [];page.on('pageerror',lambda error:errors.append(str(error)))
                    usb = dict(calls=0,disconnected=False)
                    def devices(route):
                        usb['calls'] += 1
                        found = [dict(sensor_id='DEMO-1',backend='synthetic'),dict(sensor_id='DEMO-2',backend='synthetic')]
                        if usb['calls']%2:
                            found.reverse()
                        if usb['disconnected']:
                            found = []
                        route.fulfill(content_type='application/json',body=json.dumps(dict(devices=found,busy=False,error=None)))
                    page.route('**/api/devices',devices)
                    submitted = []
                    page.on('request',lambda request:submitted.append(request.url) if request.method=='POST' and request.url.endswith('/processing/preview') else None)
                    page.goto(url)
                    page.locator('nav [data-view=processing]').click()
                    page.wait_for_function('processingEditor?.previewId && document.querySelector("#proc-status").classList.contains("applied")')
                    page.evaluate('''() => {
                      window.originalEditor=processingEditor;
                      processingEditor.recipe.steps.object_selection.enabled=true;
                      processingEditor.recipe.steps.object_selection.prompt='initial object';
                      processingEditor.render();window.originalViewer=processingEditor.viewer;processingEditor.schedule(0);
                    }''')
                    page.wait_for_function('processingEditor.applied && JSON.parse(processingEditor.applied).steps.object_selection.prompt==="initial object"')
                    def counters():
                        return page.request.get(url+'/test/model-calls').json()
                    assert counters()==dict(calls=['initial object']*2,cancelled=0)
                    prompt = page.locator('input[data-step=object_selection][data-key=prompt]')
                    page.evaluate('window.originalPrompt=document.querySelector("input[data-step=object_selection][data-key=prompt]")')
                    page.evaluate('''() => {
                      processingEditor.recipe.steps.object_selection.source_scene_id=processingEditor.source.id;
                      processingEditor.recipe.steps.object_selection.boxes={'1':[{id:1,box:[240,170,400,310],origin:'manual'}]};
                    }''')
                    count = len(submitted);scans = usb['calls']
                    prompt.fill('')
                    prompt.press_sequentially('a small yellow tea box',delay=220)
                    # Real timer ticks, including pauses longer than the old debounce.
                    page.wait_for_timeout(4500)
                    expect(prompt).to_have_value('a small yellow tea box')
                    expect(prompt).to_be_focused()
                    assert usb['calls']>=scans+2
                    assert len(submitted)==count
                    assert counters()==dict(calls=['initial object']*2,cancelled=0)
                    assert page.evaluate('processingEditor===originalEditor && processingEditor.viewer===originalViewer && document.querySelector("input[data-step=object_selection][data-key=prompt]")===originalPrompt')
                    assert page.evaluate('JSON.stringify(processingEditor.recipe.steps.object_selection.boxes)==="{}"')
                    # Genuine USB changes and unrelated state refreshes must also
                    # preserve the active form, not just reordered sensor lists.
                    usb['disconnected'] = True
                    page.evaluate('scan()');expect(page.locator('#usb-status')).to_have_text('No USB camera connected')
                    page.evaluate('refresh()')
                    page.evaluate('''() => {
                      modal('Background status','<p>Test status</p>',null,null);
                      S.usbRenderPending=true;document.querySelector('#dialog').close();
                    }''')
                    expect(prompt).to_have_value('a small yellow tea box')
                    assert page.evaluate('processingEditor===originalEditor && processingEditor.viewer===originalViewer')
                    # Duplicate Apply requests must follow the same slow preview.
                    with page.expect_response(lambda response:response.request.method=='POST' and response.url.endswith('/processing/preview')) as first:
                        page.locator('[data-proc=apply-now]').click()
                    first_id = first.value.json()['id']
                    page.wait_for_function('document.querySelector("#proc-status").textContent.includes("Segmenting object")')
                    usb['disconnected'] = False
                    page.evaluate('scan()');page.evaluate('refresh()')
                    with page.expect_response(lambda response:response.request.method=='POST' and response.url.endswith('/processing/preview')) as duplicate:
                        page.locator('[data-proc=apply-now]').click()
                    assert duplicate.value.json()['id']==first_id
                    page.wait_for_function('id=>processingEditor.previewId===id && document.querySelector("#proc-status").classList.contains("applied")',arg=first_id)
                    assert counters()==dict(calls=['initial object']*2+['a small yellow tea box']*2,cancelled=0)
                    assert page.evaluate('processingEditor===originalEditor && processingEditor.viewer===originalViewer')
                    expect(page.locator('#proc-object-report')).to_contain_text('a small yellow tea box')
                    page.screenshot(path=str(args.output/'stable-processing.png'),full_page=True)
                    assert not errors,errors
                    print('Processing refresh browser passed: reordered USB scans, disconnect/reconnect, stable inputs/viewer, staged description, one slow preview for duplicate Apply, zero model cancellations.')
                    browser.close()
            finally:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill();process.wait(timeout=5)


if __name__=='__main__':
    main()
