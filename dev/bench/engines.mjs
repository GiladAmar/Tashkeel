// Inference engines for the browser benchmark (bench/run_bench.mjs).
//
// Every engine exposes diacritizeBatch(texts) -> Promise<string[]>: plain
// Arabic text in, diacritized text out, each model through its OWN text
// pipeline and its best runtime, so the benchmark compares what a user would
// actually get from each candidate.

import {loadCattModel, predictClasses as tfjsPredict} from './legacy/catt_tfjs.mjs';
import {diacritize_batch as cattBatch} from '../../text_encoding.mjs';
import {loadCattOrt, argmaxRows} from '../../catt_ort.mjs';

/**
 * @typedef {object} Engine
 * @property {(texts: string[]) => Promise<string[]>} diacritizeBatch
 * @property {string} backend   what actually runs (for the report)
 * @property {() => void} dispose  release weights / sessions
 */

/** Static file base for runtime assets (served by run_bench.mjs). */
const NM = '/node_modules';

/**
 * tfjs-core on its wasm (SIMD, single-thread) backend, configured exactly as
 * the extension's service worker did up to v1.2.
 * @returns {Promise<any>} the tfjs-core namespace
 */
async function tfjsWasm() {
    const tf = await import('@tensorflow/tfjs-core');
    const {setWasmPaths} = await import('@tensorflow/tfjs-backend-wasm');
    setWasmPaths(`${NM}/@tensorflow/tfjs-backend-wasm/dist/`);
    tf.env().set('WASM_HAS_MULTITHREAD_SUPPORT', false); // service workers cannot spawn workers
    if (!await tf.setBackend('wasm')) throw new Error('tfjs wasm backend unavailable');
    await tf.ready();
    return tf;
}

/**
 * Create an ONNX Runtime Web session.
 * @param {'wasm'|'webgpu'} ep execution provider
 * @param {string} modelUrl
 * @param {number} threads wasm threads (1 = no workers / no SharedArrayBuffer)
 */
async function ortSession(ep, modelUrl, threads) {
    // The WebGPU bundle also contains the wasm EP; the plain one is smaller.
    const ort = ep === 'webgpu'
        ? await import('onnxruntime-web/webgpu')
        : await import('onnxruntime-web/wasm');
    ort.env.wasm.wasmPaths = `${NM}/onnxruntime-web/dist/`;
    ort.env.wasm.numThreads = threads;
    const session = await ort.InferenceSession.create(modelUrl, {
        executionProviders: [ep],
        graphOptimizationLevel: 'all',
    });
    return {ort, session};
}

/**
 * CATT encoder-only as v1.2 shipped it: tfjs-core wasm running a hand-ported
 * encoder (bench/legacy/catt_tfjs.mjs) on uint8 weights dequantised to fp32.
 *
 * @param {string} weightsBase URL of the dir holding weights_manifest.json
 * @param {{window?: number}} [opts]
 * @returns {Promise<Engine>}
 */
export async function cattTfjs(weightsBase, opts = {}) {
    const tf = await tfjsWasm();
    const tfModel = await loadCattModel(tf, weightsBase);
    const model = {predictClasses: (ids, b, len) => tfjsPredict(tf, tfModel, ids, b, len)};
    return {
        diacritizeBatch: texts => cattBatch(model, texts, {window: opts.window ?? 200}),
        backend: 'tfjs-wasm',
        dispose: () => tfModel.dispose?.(),
    };
}

/**
 * CATT encoder-only through ONNX Runtime Web, on CATT's own ONNX graph
 * (encoder + 18-way head merged into one file by bench/prepare_models.sh).
 * Inputs: src int64 [B,T] and src_mask bool [B,1,T,T], the mask built like
 * CATT's catt_models_onnx._make_pad_mask (query AND key not padding).
 *
 * @param {'wasm'|'webgpu'} ep
 * @param {string} modelUrl
 * @param {{threads?: number, window?: number}} [opts]
 * @returns {Promise<Engine>}
 */
export async function cattOrt(ep, modelUrl, opts = {}) {
    const threads = opts.threads ?? 1;
    const ort = ep === 'webgpu'
        ? await import('onnxruntime-web/webgpu')
        : await import('onnxruntime-web/wasm');
    ort.env.wasm.wasmPaths = `${NM}/onnxruntime-web/dist/`;
    ort.env.wasm.numThreads = threads;
    // the extension's own loader (catt_ort.mjs), so the benchmark times what ships
    const model = await loadCattOrt(ort, modelUrl, {executionProviders: [ep]});
    return {
        diacritizeBatch: texts => cattBatch(model, texts,
            {window: opts.window, tokensPerPredict: opts.tokensPerPredict}),
        backend: `ort-${ep}${threads > 1 ? ` x${threads}` : ''}`,
        dispose: () => model.dispose(),
    };
}

// ---- Rababa (CBHG, MIT) ---------------------------------------------------
// Pre/post-processing mirrors eval/candidates/predict_rababa.py, which mirrors
// the library's own runtime: letters + space only, max_len 200, fixed batch 32.

const RABABA_IN = 'بض.غىهظخة؟:طس،؛فندؤلوئآك-يذاصشحزءمأجإ ترقعث';
const RABABA_ID = new Map([...RABABA_IN].map((c, i) => [c, i + 1]));
const RABABA_OUT = ['', '', '\u064e', '\u064b', '\u064f', '\u064c', '\u0650', '\u064d', '\u0652', '\u0651',
    '\u0651\u064e', '\u0651\u064b', '\u0651\u064f', '\u0651\u064c', '\u0651\u0650', '\u0651\u064d', ''];
const RABABA_VALID = new Set('ىعظحرسيشضق ثلصطكآماإهزءأفؤغجئدةخوبذتن');
const STRIP = /[\u064b-\u0652\u0670\u0640]/g;

/** @param {string} text @returns {string[]} pieces of <= size chars, cut at spaces */
function rababaWindows(text, size = 200) {
    const pieces = [];
    let cur = '';
    for (const w of text.split(' ')) {
        const cand = cur ? `${cur} ${w}` : w;
        if (cand.length <= size) cur = cand;
        else { if (cur) pieces.push(cur); cur = w.slice(0, size); }
    }
    if (cur) pieces.push(cur);
    return pieces;
}

/**
 * Rababa CBHG through ONNX Runtime Web (its released ONNX, fixed batch 32).
 * Its cleaner drops punctuation and digits, so its output is scored on
 * words only (the word aligner in eval/metrics.mjs tolerates that).
 *
 * @param {'wasm'|'webgpu'} ep
 * @param {string} modelUrl
 * @param {{threads?: number}} [opts]
 * @returns {Promise<Engine>}
 */
export async function rababaOrt(ep, modelUrl, opts = {}) {
    const threads = opts.threads ?? 1;
    const {ort, session} = await ortSession(ep, modelUrl, threads);
    const B = 32;

    /** @param {string[]} pieces @returns {Promise<string[]>} */
    async function predictPieces(pieces) {
        const order = pieces.map((_, i) => i).sort((a, b) => pieces[b].length - pieces[a].length);
        const out = new Array(pieces.length).fill('');
        for (let s = 0; s < order.length; s += B) {
            const idx = order.slice(s, s + B);
            const width = Math.max(1, ...idx.map(i => pieces[i].length));
            const src = new BigInt64Array(B * width);
            const lengths = new BigInt64Array(B).fill(1n); // dummy rows: length 1
            idx.forEach((i, r) => {
                const chars = [...pieces[i]];
                chars.forEach((c, k) => { src[r * width + k] = BigInt(RABABA_ID.get(c) ?? 0); });
                lengths[r] = BigInt(Math.max(1, chars.length));
            });
            const res = await session.run({
                src: new ort.Tensor('int64', src, [B, width]),
                lengths: new ort.Tensor('int64', lengths, [B]),
            });
            const first = res[session.outputNames[0]];
            const C = first.dims[2];
            const cls = argmaxRows(first.data, B * width, C);
            idx.forEach((i, r) => {
                out[i] = [...pieces[i]].map((c, k) => c + (c === ' ' ? '' : RABABA_OUT[cls[r * width + k]] ?? '')).join('');
            });
        }
        return out;
    }

    return {
        async diacritizeBatch(texts) {
            const linePieces = texts.map(t => rababaWindows(
                [...t.replace(STRIP, '')].filter(c => RABABA_VALID.has(c)).join('').split(/\s+/).filter(Boolean).join(' ')));
            const flat = await predictPieces(linePieces.flat());
            let k = 0;
            return linePieces.map(ps => ps.map(() => flat[k++]).join(' '));
        },
        backend: `ort-${ep}`,
        dispose: () => session.release(),
    };
}

// ---- Shakkala (v1.1 model) -------------------------------------------------

/**
 * Shakkala BiLSTM exactly as v1.1 shipped it: tfjs-layers on tfjs wasm SIMD,
 * with its own (packing) text pipeline from bench/legacy.
 *
 * @param {string} modelJsonUrl
 * @returns {Promise<Engine>}
 */
export async function shakkalaTfjs(modelJsonUrl) {
    const tf = await tfjsWasm();
    const {loadLayersModel} = await import('@tensorflow/tfjs-layers');
    const {diacritize_batch} = await import('./legacy/shakkala_encoding.mjs');
    const model = await loadLayersModel(modelJsonUrl);
    return {
        diacritizeBatch: texts => diacritize_batch(tf, model, texts),
        backend: 'tfjs-wasm',
        dispose: () => model.dispose(),
    };
}
