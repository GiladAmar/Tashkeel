// CATT encoder-only diacritizer, run directly in tfjs-core ops.
//
// Model: CATT "EO" ("CATT: Character-based Arabic Tashkeel Transformer",
// arXiv:2407.03236, https://github.com/abjadai/catt, Apache-2.0) — a 6-layer post-norm transformer encoder (d_model 512, 16
// heads, FFN 2048, ReLU, sinusoidal positions, LayerNorm eps 1e-12) followed
// by one Linear(512 -> 18) that tags every character with a diacritic class.
//
// The weights are converted from CATT's ONNX release by
// arabic_model_build/catt/convert_catt.py, which verifies its tensor naming
// against onnxruntime. Implementing the forward pass by hand (instead of
// going through tfjs-layers / an ONNX runtime) keeps the extension on the
// tfjs wasm backend it already uses in the MV3 service worker.

/** @typedef {import('@tensorflow/tfjs-core')} TF */

/**
 * @typedef {object} CattModel
 * @property {{d_model: number, n_head: number, n_layers: number, max_len: number, n_classes: number}} config
 * @property {Record<string, import('@tensorflow/tfjs-core').Tensor>} w  Named weights.
 * @property {import('@tensorflow/tfjs-core').Tensor2D} posenc  Sinusoidal table [max_len, d_model].
 */

const LN_EPS = 1e-12;
// CATT's ScaledDotProductAttention fills masked scores with -10000.
const MASK_FILL = -10000;

/**
 * CATT's SinusoidalPositionalEncoding table.
 * @param {TF} tf
 * @param {number} maxLen
 * @param {number} dModel
 * @returns {import('@tensorflow/tfjs-core').Tensor2D}
 */
function sinusoidTable(tf, maxLen, dModel) {
    const data = new Float32Array(maxLen * dModel);
    for (let pos = 0; pos < maxLen; pos++) {
        for (let i = 0; i < dModel; i += 2) {
            // Math.fround mirrors the float32 arithmetic of the PyTorch table.
            const angle = pos / Math.pow(10000, Math.fround(i / dModel));
            data[pos * dModel + i] = Math.sin(angle);
            data[pos * dModel + i + 1] = Math.cos(angle);
        }
    }
    return tf.tensor2d(data, [maxLen, dModel]);
}

/**
 * Build a model from a parsed weights manifest and its concatenated binary
 * weight data (tfjs weights format; quantized tensors are dequantized here).
 * @param {TF} tf
 * @param {{config: CattModel['config'], weightsManifest: Array<{weights: object[]}>}} manifest
 * @param {ArrayBuffer} weightData
 * @returns {CattModel}
 */
function buildCattModel(tf, manifest, weightData) {
    const specs = manifest.weightsManifest.flatMap(g => g.weights);
    const w = tf.io.decodeWeights(weightData, specs);
    const {config} = manifest;
    return {config, w, posenc: sinusoidTable(tf, config.max_len, config.d_model)};
}

/**
 * Load the model over fetch (extension: chrome.runtime.getURL base).
 * @param {TF} tf
 * @param {string} baseUrl  URL of the directory holding weights_manifest.json.
 * @returns {Promise<CattModel>}
 */
async function loadCattModel(tf, baseUrl) {
    const base = baseUrl.endsWith('/') ? baseUrl : baseUrl + '/';
    const manifest = await (await fetch(base + 'weights_manifest.json')).json();
    const paths = manifest.weightsManifest.flatMap(g => g.paths);
    const buffers = await Promise.all(paths.map(async p => {
        const res = await fetch(base + p);
        if (!res.ok) throw new Error(`failed to fetch ${p}: ${res.status}`);
        return new Uint8Array(await res.arrayBuffer());
    }));
    return buildCattModel(tf, manifest, concatBuffers(buffers));
}

/**
 * @param {Uint8Array[]} parts
 * @returns {ArrayBuffer}
 */
function concatBuffers(parts) {
    const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
    let offset = 0;
    for (const p of parts) { out.set(p, offset); offset += p.length; }
    return out.buffer;
}

/**
 * LayerNorm over the last axis (biased variance), as CATT defines it.
 * @param {TF} tf
 */
function layerNorm(tf, x, gamma, beta) {
    const {mean, variance} = tf.moments(x, -1, true);
    return tf.add(tf.mul(tf.div(tf.sub(x, mean), tf.sqrt(tf.add(variance, LN_EPS))), gamma), beta);
}

/**
 * Run the encoder + classifier and return the argmax class per position.
 *
 * @param {TF} tf
 * @param {CattModel} model
 * @param {Int32Array} ids  Row-major token ids, [batch * len]; 0 = <PAD>.
 * @param {number} batch
 * @param {number} len  Row length (every row padded to it); <= config.max_len.
 * @returns {Promise<Int32Array>}  Class id per position, [batch * len].
 */
async function predictClasses(tf, model, ids, batch, len) {
    const {d_model: D, n_head: H, n_layers: L, max_len: maxLen} = model.config;
    if (len > maxLen) throw new Error(`row length ${len} exceeds the model's ${maxLen} positions`);
    const dh = D / H;
    const {w} = model;

    const cls = tf.tidy(() => {
        const idsT = tf.tensor2d(ids, [batch, len], 'int32');
        // Additive key mask [batch, 1, 1, len]: pad keys get MASK_FILL. (CATT
        // also masks pad *query* rows, which only changes outputs at pad
        // positions — never read.)
        const keyMask = tf.reshape(
            tf.mul(tf.cast(tf.equal(idsT, 0), 'float32'), MASK_FILL), [batch, 1, 1, len]);
        const pos = tf.slice(model.posenc, [0, 0], [len, D]);
        let x = tf.add(tf.gather(w['tok_emb'], idsT), pos);   // [B, T, D]

        // Only functional ops: the modular tfjs-core build used by the
        // extension does not register chained tensor methods (t.reshape()).
        const flat = t => tf.reshape(t, [batch * len, D]);
        // [B, T, D] @ W -> [B, H, T, dh]
        const heads = (t, name) => tf.transpose(
            tf.reshape(tf.matMul(flat(t), w[name]), [batch, len, H, dh]), [0, 2, 1, 3]);
        const scale = 1 / Math.sqrt(dh);

        for (let l = 0; l < L; l++) {
            const p = `l${l}.`;
            // Per-layer tidy: without it every layer's [B, 16, T, T] attention
            // scores stay alive until the whole pass ends (6x peak memory,
            // enough to abort the wasm heap on large batches).
            const prev = x;
            x = tf.tidy(() => {
                const q = heads(prev, p + 'attn.w_q');
                const k = heads(prev, p + 'attn.w_k');
                const v = heads(prev, p + 'attn.w_v');
                const scores = tf.add(tf.mul(tf.matMul(q, k, false, true), scale), keyMask);
                const att = tf.matMul(tf.softmax(scores), v);                     // [B, H, T, dh]
                const merged = tf.reshape(tf.transpose(att, [0, 2, 1, 3]), [batch * len, D]);
                const out = tf.reshape(tf.matMul(merged, w[p + 'attn.w_o']), [batch, len, D]);
                const y = layerNorm(tf, tf.add(prev, out), w[p + 'norm1.gamma'], w[p + 'norm1.beta']);

                const h1 = tf.relu(tf.add(tf.matMul(flat(y), w[p + 'ffn.w1']), w[p + 'ffn.b1']));
                const h2 = tf.reshape(tf.add(tf.matMul(h1, w[p + 'ffn.w2']), w[p + 'ffn.b2']), [batch, len, D]);
                return layerNorm(tf, tf.add(y, h2), w[p + 'norm2.gamma'], w[p + 'norm2.beta']);
            });
            prev.dispose();
        }
        const logits = tf.add(tf.matMul(flat(x), w['cls.w']), w['cls.b']);
        return tf.argMax(logits, -1);                                            // [B*T]
    });
    const out = await cls.data();
    cls.dispose();
    return Int32Array.from(out);
}

export {buildCattModel, loadCattModel, predictClasses, concatBuffers, sinusoidTable};
