import * as tf from '/Users/giladamar/PycharmProjects/Nekudot/node_modules/@tensorflow/tfjs-core/dist/tf-core.node.js';
import '/Users/giladamar/PycharmProjects/Nekudot/node_modules/@tensorflow/tfjs-backend-cpu/dist/tf-backend-cpu.node.js';
import * as tfl from '/Users/giladamar/PycharmProjects/Nekudot/node_modules/@tensorflow/tfjs-layers/dist/tf-layers.node.js';
import fs from 'fs';
await tf.setBackend('cpu'); await tf.ready();
const dir='/Users/giladamar/PycharmProjects/Nekudot/arabic_model_build/tfjs_model';
const modelJSON=JSON.parse(fs.readFileSync(dir+'/model.json','utf8'));
let specs=[],buffers=[];
for(const g of modelJSON.weightsManifest){ for(const p of g.paths) buffers.push(fs.readFileSync(dir+'/'+p)); specs=specs.concat(g.weights);}
const wd=Buffer.concat(buffers);
const ab=wd.buffer.slice(wd.byteOffset,wd.byteOffset+wd.byteLength);
const model=await tfl.loadLayersModel({load:async()=>({modelTopology:modelJSON.modelTopology,weightSpecs:specs,weightData:ab,format:modelJSON.format})});
console.log('output shape:',JSON.stringify(model.outputs[0].shape));
const ref=JSON.parse(fs.readFileSync(dir+'/../ref.json','utf8'));
const input=tfl.__proto__?null:null;
const inp=model.predict; // placeholder
const t=await import('/Users/giladamar/PycharmProjects/Nekudot/node_modules/@tensorflow/tfjs-layers/dist/tf-layers.node.js');
// build input tensor using tfl's bundled core via model input? use tf from tfl
const X = new Float32Array(ref.ids);
const inputTensor = tf.tensor(X,[1,ref.ids.length]);
const out=model.predict(inputTensor);
const arr=out.arraySync()[0]; // [315][28]
const am=arr.map(row=>row.indexOf(Math.max(...row)));
let mism=0; for(let i=0;i<am.length;i++) if(am[i]!==ref.argmax[i]) mism++;
console.log('positions:',am.length,'mismatches vs python:',mism);
console.log('match over real text:', am.slice(0,ref.text_len).every((v,i)=>v===ref.argmax[i]));
