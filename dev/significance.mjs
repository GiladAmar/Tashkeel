// Are the shipped model's tuning choices and headline numbers outside the noise?
//
// Two questions, both on eval/data (learner_msa, wikinews_test), with the
// shipped model (model/catt_eo_int8.onnx) through the extension's own
// chunkSegments + diacritize_batch path:
//
//  1. Batch effect. Dynamic int8 picks one activation scale per MatMul input,
//     so a sentence's marks depend on what it is batched with. Report WER
//     with each sentence alone (a selection) and over seeded random
//     page-like batchings (mean, min-max), so the headline number is not
//     one lucky or unlucky batching.
//  2. Tuning. Window (128/200/400) and token budget (1024/2048/4096) against
//     the shipped setting (window 400, budget 2048), with a PAIRED bootstrap
//     over sentences (same sentences, same order, resampled together): the
//     95% interval of the WER difference. An interval that contains 0 means
//     "no measurable difference".
//
// Usage: node dev/significance.mjs [--boot 2000] [--shuffles 5]
// Not part of the build or `npm test` (several minutes on one thread).

import {readFile} from 'node:fs/promises';
import {join, dirname} from 'node:path';
import {fileURLToPath} from 'node:url';
import {loadModelFromDisk} from '../scripts/model_loader.mjs';
import {diacritize_batch, chunkSegments} from '../text_encoding.mjs';
import {scoreLine, stripForInput} from '../eval/metrics.mjs';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const arg = (name, dflt) => {
    const i = process.argv.indexOf(`--${name}`);
    return i > 0 ? Number(process.argv[i + 1]) : dflt;
};
const BOOT = arg('boot', 2000);
const SHUFFLES = arg('shuffles', 5);
const SHIPPED = {window: 400, tokensPerPredict: 2048};

/**
 * Small seeded PRNG (mulberry32), so shuffles and bootstrap are reproducible.
 * @param {number} seed
 * @returns {() => number} uniform in [0, 1)
 */
function rng(seed) {
    return () => {
        seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
        let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

/** @param {string} set @returns {Promise<string[]>} gold lines (comments dropped) */
async function goldLines(set) {
    return (await readFile(join(ROOT, 'eval', 'data', `${set}.txt`), 'utf8'))
        .split('\n').filter(l => l.trim() && !l.startsWith('#'));
}

/**
 * Diacritize `inputs` through the extension's chunking, in the given order.
 * @param {object} model
 * @param {string[]} inputs
 * @param {number[]} order - permutation of input indices (batch composition)
 * @param {object} opts - diacritize_batch options
 * @returns {Promise<string[]>} outputs, indexed like `inputs`
 */
async function runPage(model, inputs, order, opts) {
    const out = new Array(inputs.length);
    const segments = order.map(i => ({id: i, text: inputs[i]}));
    for (const chunk of chunkSegments(segments)) {
        const res = await diacritize_batch(model, chunk.map(s => s.text), opts);
        chunk.forEach((s, j) => { out[s.id] = res[j]; });
    }
    return out;
}

/**
 * Per-sentence [wordErr, words] for one prediction set.
 * @param {string[]} gold @param {string[]} hyp
 * @returns {[number, number][]}
 */
const perSentence = (gold, hyp) => gold.map((g, i) => {
    const c = scoreLine(g, hyp[i]);
    return [c.wordErr, c.words];
});

/** @param {[number, number][]} ps @returns {number} corpus WER */
const wer = ps => ps.reduce((a, p) => a + p[0], 0) / ps.reduce((a, p) => a + p[1], 0);

/**
 * Paired bootstrap over sentences of WER(b) - WER(a).
 * @param {[number, number][]} a - per-sentence counts, config A
 * @param {[number, number][]} b - per-sentence counts, config B (same sentences)
 * @returns {{diff: number, lo: number, hi: number}} point estimate and 95% interval
 */
function pairedBootstrap(a, b) {
    const rand = rng(12345);
    const n = a.length;
    const diffs = [];
    for (let r = 0; r < BOOT; r++) {
        let ea = 0, eb = 0, w = 0;
        for (let k = 0; k < n; k++) {
            const i = Math.floor(rand() * n);
            ea += a[i][0]; eb += b[i][0]; w += a[i][1];
        }
        diffs.push((eb - ea) / w);
    }
    diffs.sort((x, y) => x - y);
    return {diff: wer(b) - wer(a), lo: diffs[Math.floor(0.025 * BOOT)], hi: diffs[Math.floor(0.975 * BOOT)]};
}

const pct = x => `${(x * 100).toFixed(1)}%`;
const pp = x => `${x >= 0 ? '+' : ''}${(x * 100).toFixed(2)}`;

const model = await loadModelFromDisk(join(ROOT, 'model'));
for (const set of ['learner_msa', 'wikinews_test']) {
    const gold = await goldLines(set);
    const inputs = gold.map(stripForInput);
    const identity = inputs.map((_, i) => i);
    console.log(`\n## ${set}: ${gold.length} sentences, ${perSentence(gold, gold).reduce((a, p) => a + p[1], 0)} words`);

    // 1. batch effect
    const alone = [];
    for (const t of inputs) alone.push((await diacritize_batch(model, [t], SHIPPED))[0]);
    const aloneWer = wer(perSentence(gold, alone));
    const shipped = perSentence(gold, await runPage(model, inputs, identity, SHIPPED));
    const shuffled = [];
    for (let s = 0; s < SHUFFLES; s++) {
        const rand = rng(1000 + s);
        const order = [...identity];
        for (let i = order.length - 1; i > 0; i--) {
            const j = Math.floor(rand() * (i + 1));
            [order[i], order[j]] = [order[j], order[i]];
        }
        shuffled.push(wer(perSentence(gold, await runPage(model, inputs, order, SHIPPED))));
    }
    const mean = shuffled.reduce((a, b) => a + b, 0) / shuffled.length;
    console.log(`batch effect: alone ${pct(aloneWer)} | file order (headline) ${pct(wer(shipped))} | ` +
        `${SHUFFLES} random page batchings mean ${pct(mean)}, range ${pct(Math.min(...shuffled))}-${pct(Math.max(...shuffled))}`);

    // 2. tuning, paired against the shipped setting in file order
    for (const [label, opts] of [
        ['window 200', {window: 200}], ['window 128', {window: 128}],
        ['budget 1024', {tokensPerPredict: 1024}], ['budget 4096', {tokensPerPredict: 4096}],
    ]) {
        const cfg = perSentence(gold, await runPage(model, inputs, identity, {...SHIPPED, ...opts}));
        const {diff, lo, hi} = pairedBootstrap(shipped, cfg);
        const verdict = lo > 0 ? 'worse than shipped' : hi < 0 ? 'better than shipped' : 'no measurable difference';
        console.log(`${label.padEnd(12)} WER ${pct(wer(cfg))}  diff ${pp(diff)} pt  95% CI [${pp(lo)}, ${pp(hi)}]  ${verdict}`);
    }
}
