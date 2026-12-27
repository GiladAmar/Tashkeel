// Load the extension's CATT model from disk in Node (tests, eval), on the
// same runtime the extension uses: ONNX Runtime Web's wasm backend.
import {readFile} from 'node:fs/promises';
import {join} from 'node:path';
import * as ort from 'onnxruntime-web/wasm';
import {loadCattOrt} from '../catt_ort.mjs';

/** File name of the shipped model inside model/. */
const MODEL_FILE = 'catt_eo_int8.onnx';

/**
 * Read model/catt_eo_int8.onnx and create a session (single-threaded, like
 * the extension's fallback path, so results match the shipped numerics).
 * @param {string} dir directory holding the .onnx file
 * @returns {Promise<import('../catt_ort.mjs').CattOrtModel>}
 */
async function loadModelFromDisk(dir) {
    ort.env.wasm.numThreads = 1;
    return loadCattOrt(ort, new Uint8Array(await readFile(join(dir, MODEL_FILE))));
}

export {loadModelFromDisk, MODEL_FILE};
