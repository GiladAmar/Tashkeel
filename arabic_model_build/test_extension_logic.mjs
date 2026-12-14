import * as tf from '/Users/giladamar/PycharmProjects/Nekudot/node_modules/@tensorflow/tfjs-core/dist/tf-core.node.js';
import '/Users/giladamar/PycharmProjects/Nekudot/node_modules/@tensorflow/tfjs-backend-cpu/dist/tf-backend-cpu.node.js';
import * as tfl from '/Users/giladamar/PycharmProjects/Nekudot/node_modules/@tensorflow/tfjs-layers/dist/tf-layers.node.js';
import fs from 'fs'; import vm from 'vm';
await tf.setBackend('cpu'); await tf.ready();

const EXT='/Users/giladamar/PycharmProjects/Nekudot/arabic_model_build/extension';
// merge core+layers into one tf-like object (browser has them merged on global tf)
const TF=Object.assign({}, tf, tfl);
// custom loader: reuse file IO handler
TF.loadLayersModel = async (url) => {
  const dir = url.replace('file://','').replace(/\/model\.json$/,'');
  const mj = JSON.parse(fs.readFileSync(dir+'/model.json','utf8'));
  let specs=[],bufs=[];
  for(const g of mj.weightsManifest){ for(const p of g.paths) bufs.push(fs.readFileSync(dir+'/'+p)); specs=specs.concat(g.weights);}
  const wd=Buffer.concat(bufs); const ab=wd.buffer.slice(wd.byteOffset,wd.byteOffset+wd.byteLength);
  return tfl.loadLayersModel({load:async()=>({modelTopology:mj.modelTopology,weightSpecs:specs,weightData:ab,format:mj.format})});
};

// shims for the extension environment
const sandbox = {
  self: {}, tf: TF, performance,
  chrome: { runtime: { getURL: (p)=> 'file://'+EXT+'/'+p } },
  fetch: async (u)=>{ const path=u.replace('file://',''); const txt=fs.readFileSync(path,'utf8');
    return { ok:true, status:200, json: async()=>JSON.parse(txt) }; },
  console,
};
sandbox.globalThis = sandbox;
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(EXT+'/shakkala.js','utf8'), sandbox);
const SM = sandbox.self.ShakkalaModel;

const sentence="وقالت مجلة نيوزويك الأمريكية إن الوضع في المنطقة يزداد تعقيدا";
const expected=fs.readFileSync('sanity.txt','utf8').split('RECONSTRUCTED: ')[1].trim();
const got=await SM.diacritize(sentence);
console.log('EXPECTED:', expected);
console.log('GOT     :', got);
console.log('MATCH   :', got===expected);

// also a long text (>315 chars) to exercise chunking
const long=(sentence+" ").repeat(8).trim();
const longOut=await SM.diacritize(long);
console.log('long input len',long.length,'-> output len',longOut.length,'chunked OK:', longOut.length>0);
