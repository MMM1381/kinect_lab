// Exercise generated viewer navigation without a browser or GPU.
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const page=fs.readFileSync(process.argv[2],'utf8');
const source=page.match(/<script>([\s\S]*?)<\/script>/)[1];
let draws=0,lastMatrix;const handlers={},windowHandlers={},elements={};
const gl=new Proxy({getShaderParameter:()=>true,getProgramParameter:()=>true,
 getAttribLocation:()=>0,getUniformLocation:()=>0,
 uniformMatrix4fv:(loc,transpose,value)=>{assert([...value].every(Number.isFinite));lastMatrix=[...value];},
 drawArrays:()=>draws++},{get:(o,k)=>k in o?o[k]:(()=>({}))});
const canvas={clientWidth:1280,clientHeight:720,width:0,height:0,getContext:()=>gl,
 addEventListener:(k,v)=>handlers[k]=v,setPointerCapture:()=>{},getBoundingClientRect:()=>({left:0,top:0,width:1280,height:720})};
for(const id of ['up','size','fit','colors','selection','error'])elements[id]={value:id==='size'?'2':'',textContent:''};
const context={console,Uint8Array,Float32Array,Math,Error,devicePixelRatio:1,
 atob:s=>Buffer.from(s,'base64').toString('binary'),
 document:{getElementById:id=>id==='canvas'?canvas:elements[id]},
 window:{addEventListener:(k,v)=>windowHandlers[k]=v}};
vm.createContext(context);vm.runInContext(source,context);
assert.equal(elements.error.textContent,'');assert.equal(draws,1);
let initial=lastMatrix.slice();
handlers.pointerdown({pointerId:1,clientX:500,clientY:300});
handlers.pointermove({pointerId:1,clientX:620,clientY:330,buttons:1,shiftKey:false});
handlers.pointerup();assert.notDeepEqual(lastMatrix,initial);assert.equal(draws,2);
let rotated=lastMatrix.slice();
handlers.wheel({deltaY:-200,deltaMode:0,preventDefault:()=>{}});assert.notDeepEqual(lastMatrix,rotated);
let zoomed=lastMatrix.slice();
handlers.pointerdown({pointerId:2,clientX:500,clientY:300});
handlers.pointermove({pointerId:2,clientX:590,clientY:370,buttons:2,shiftKey:false});
handlers.pointerup();assert.notDeepEqual(lastMatrix,zoomed);
elements.fit.onclick();assert.deepEqual(lastMatrix,initial);
elements.up.value=elements.up.value==='z'?'y':'z';elements.up.onchange();assert.notDeepEqual(lastMatrix,initial);
elements.colors.onclick({target:elements.colors});assert.equal(elements.colors.textContent,'RGB colors');
windowHandlers.keydown({target:{tagName:'BODY'},key:'+',preventDefault:()=>{}});
handlers.pointercancel();windowHandlers.resize();assert.equal(elements.error.textContent,'');
console.log('Viewer control checks passed: rendering setup, rotation, zoom, camera-relative pan, reset, up axis, colors, keyboard, resize.');
