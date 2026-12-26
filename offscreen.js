// Inference host: an offscreen document that owns the CATT model.
//
// Why not the service worker (where v1.2 ran tfjs)? Measured in Chromium
// (dev/bench/README.md), ONNX Runtime Web on 4 wasm threads diacritizes a page
// ~2x faster than on one thread, and threads need Workers + SharedArrayBuffer:
// service workers have neither, while an extension page that is
// cross-origin isolated (manifest COOP/COEP) has both. An offscreen document
// is also not subject to the service worker's idle termination mid-page.
//
// Protocol (chrome.runtime messages with target 'offscreen'):
//   {type: 'load'}                 -> {ok, backend}       load + warm up
//   {type: 'diacritize', texts, gaps} -> {ok, results}       one chunk
// After IDLE_MS without requests it asks the service worker to close it,
// which releases the wasm heap (~100s of MB) until the next use.

// Unbundled on purpose: the build copies onnxruntime-web's WASM build to
// dist/ort/. Its proxy worker (below) is started from its own script URL, which
// a bundler would turn into this whole file. This file only runs from dist/.
import * as ort from './ort/ort.wasm.min.mjs';
import {loadCattOrt} from './catt_ort.mjs';
import {diacritize, diacritize_batch} from './text_encoding.mjs';

/** Close the document after this long without work (ms). */
const IDLE_MS = 5 * 60 * 1000;

/**
 * Wasm threads to use: none without cross-origin isolation (no
 * SharedArrayBuffer); otherwise about half the logical cores, capped at 4,
 * which measured ~2.1x over one thread on page-sized input while leaving
 * cores free for the page and browser on low-end machines.
 * @returns {number}
 */
function threadCount() {
    if (!globalThis.crossOriginIsolated) return 1;
    const cores = navigator.hardwareConcurrency || 2;
    return Math.max(1, Math.min(4, Math.floor(cores / 2)));
}

ort.env.wasm.wasmPaths = chrome.runtime.getURL('ort/');
ort.env.wasm.numThreads = threadCount();
// Run the session in a worker. Extension pages share one main thread, so
// inference on this one would freeze the paste page for the whole run.
ort.env.wasm.proxy = true;

/** @type {Promise<import('./catt_ort.mjs').CattOrtModel> | null} */
let modelPromise = null;

/** Lazily load the model once; a failed load is retried on the next call. */
function getModel() {
    if (!modelPromise) {
        const attempt = (async () => {
            const model = await loadCattOrt(ort, chrome.runtime.getURL('model/catt_eo_int8.onnx'));
            // Warm-up: the first run allocates buffers and prepares kernels;
            // pay that at load time rather than on the user's first click.
            await diacritize(model, 'ا');
            return model;
        })();
        modelPromise = attempt;
        attempt.catch(() => { if (modelPromise === attempt) modelPromise = null; });
    }
    return modelPromise;
}

let idleTimer = 0;
/** Restart the idle countdown; on expiry ask the service worker to close us. */
function touch() {
    clearTimeout(idleTimer);
    idleTimer = setTimeout(() => {
        chrome.runtime.sendMessage({target: 'background', type: 'offscreen-idle'}).catch(() => {});
    }, IDLE_MS);
}

/**
 * Handle one request.
 * @param {{type: string, texts?: string[], gaps?: (string|null)[]}} msg
 * @returns {Promise<object>}
 */
async function handle(msg) {
    touch();
    try {
        const model = await getModel();
        if (msg.type === 'load') return {ok: true, backend: model.backend};
        if (msg.type === 'diacritize' && Array.isArray(msg.texts)) {
            const results = await diacritize_batch(model, msg.texts, {gaps: msg.gaps});
            touch(); // count the work itself, not just its start
            return {ok: true, results};
        }
        return {ok: false, error: `unknown request ${msg.type}`};
    } catch (e) {
        return {ok: false, error: String((e && e.message) || e)};
    }
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (!msg || msg.target !== 'offscreen') return false;
    handle(msg).then(sendResponse);
    return true; // async response
});
