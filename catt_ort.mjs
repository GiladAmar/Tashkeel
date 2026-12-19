// CATT encoder-only on ONNX Runtime Web.
//
// The model is CATT's own released ONNX graph (encoder + 18-way classifier
// merged into one file, weights dynamically quantised to int8; built by
// scripts/build_onnx_model.py). Measured in Chromium (dev/bench/README.md), this
// runs the same predictions as the tfjs port ~2.8x faster single-threaded
// and ~6x faster on 4 wasm threads.
//
// The returned object is a "model" for text_encoding.mjs: it exposes
// predictClasses(ids, batch, len), so the text pipeline (tokenize, windows,
// batching, mark scatter) is shared with every other runtime.

/** Number of output classes (text_encoding.mjs MARKS). */
const NUM_CLASSES = 18;
const PAD_ID = 0;

/**
 * @typedef {object} CattOrtModel
 * @property {(ids: Int32Array, batch: number, len: number) => Promise<Int32Array>} predictClasses
 *           argmax class per token for a row-major [batch, len] id matrix
 * @property {() => Promise<void>} dispose release the session
 * @property {string} backend description of what runs, for logs/tests
 */

/**
 * Build the attention mask CATT's reference inference uses
 * (catt_models_onnx._make_pad_mask): mask[b,0,q,k] = q and k both non-pad.
 *
 * @param {Int32Array} ids row-major [batch, len]
 * @param {number} batch
 * @param {number} len
 * @returns {Uint8Array} bool tensor data, [batch, 1, len, len]
 */
function padMask(ids, batch, len) {
    const mask = new Uint8Array(batch * len * len);
    for (let b = 0; b < batch; b++) {
        const row = b * len;
        for (let q = 0; q < len; q++) {
            if (ids[row + q] === PAD_ID) continue; // whole query row stays 0
            const off = (row + q) * len;
            for (let k = 0; k < len; k++) mask[off + k] = ids[row + k] !== PAD_ID ? 1 : 0;
        }
    }
    return mask;
}

/**
 * Argmax over the class axis of [n, C] logits.
 * @param {Float32Array} logits
 * @param {number} n rows
 * @param {number} C classes
 * @returns {Int32Array}
 */
function argmaxRows(logits, n, C) {
    const cls = new Int32Array(n);
    for (let t = 0; t < n; t++) {
        const base = t * C;
        let best = 0, bv = logits[base];
        for (let c = 1; c < C; c++) if (logits[base + c] > bv) { bv = logits[base + c]; best = c; }
        cls[t] = best;
    }
    return cls;
}

/**
 * Create the CATT session.
 *
 * Two graph layouts are supported, detected from the input names:
 *   - the extension's own build (scripts/build_onnx_model.py): int32 `ids`
 *     [B,T] in, int32 `classes` [B,T] out; mask and argmax are in-graph;
 *   - CATT's released export merged into one file: int64 `src` + bool
 *     `src_mask` [B,1,T,T] in, float `decoder_output` [B,T,18] out.
 *
 * @param {typeof import('onnxruntime-web')} ort the onnxruntime-web namespace
 * @param {string | ArrayBuffer | Uint8Array} model URL or bytes of the .onnx file
 * @param {{executionProviders?: string[]}} [opts]
 * @returns {Promise<CattOrtModel>}
 */
async function loadCattOrt(ort, model, opts = {}) {
    const session = await ort.InferenceSession.create(
        /** @type {any} */ (model),
        {
            executionProviders: opts.executionProviders ?? ['wasm'],
            graphOptimizationLevel: 'all',
        });
    const fused = session.inputNames.includes('ids');

    /** @type {(ids: Int32Array, batch: number, len: number) => Promise<Int32Array>} */
    async function predictClasses(ids, batch, len) {
        if (fused) {
            const out = await session.run({ids: new ort.Tensor('int32', ids, [batch, len])}, ['classes']);
            try {
                return Int32Array.from(/** @type {Int32Array} */ (out.classes.data));
            } finally {
                out.classes.dispose?.();
            }
        }
        const src = new BigInt64Array(ids.length);
        for (let i = 0; i < ids.length; i++) src[i] = BigInt(ids[i]);
        const out = await session.run({
            src: new ort.Tensor('int64', src, [batch, len]),
            src_mask: new ort.Tensor('bool', padMask(ids, batch, len), [batch, 1, len, len]),
        });
        try {
            return argmaxRows(/** @type {Float32Array} */ (out.decoder_output.data), batch * len, NUM_CLASSES);
        } finally {
            for (const t of Object.values(out)) t.dispose?.();
        }
    }

    return {
        predictClasses,
        dispose: () => session.release(),
        backend: `ort-${(opts.executionProviders ?? ['wasm'])[0]} x${ort.env.wasm.numThreads ?? 1}`,
    };
}

export {loadCattOrt, padMask, argmaxRows, NUM_CLASSES};
