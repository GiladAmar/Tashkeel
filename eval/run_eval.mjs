// Accuracy benchmark for the extension's diacritizer, and for candidate
// replacement models.
//
// 1. Runs the SHIPPED model (float16-quantized, exactly as `npm run build`
//    packages it) through the extension's real pipeline (diacritize_batch:
//    windowing + segment packing) on every test set, and writes its output to
//    eval/predictions/shakkala/<set>.txt.
// 2. Scores every eval/predictions/<model>/<set>.txt against the gold set
//    (candidate models' predictions are produced by eval/candidates/*.py),
//    prints a table and writes eval/results.json.
//
// Usage:
//   node eval/run_eval.mjs              # predict with Shakkala, then score all
//   node eval/run_eval.mjs --score-only # only score existing predictions
import {readFile, writeFile, mkdir, readdir} from 'node:fs/promises';
import {existsSync} from 'node:fs';
import {join, dirname} from 'node:path';
import {fileURLToPath} from 'node:url';
import {scoreCorpus, stripForInput} from './metrics.mjs';

const evalDir = dirname(fileURLToPath(import.meta.url));
const repoRoot = join(evalDir, '..');

/** Test sets: name -> description (shown in the table). */
const SETS = {
    learner_msa: 'Learner MSA (60 textbook sentences)',
    wikinews_test: 'WikiNews (MSA news, 400 lines)',
    catt_test: 'CATT benchmark (MSA, 743 lines)',
};

/**
 * Read a line-per-sentence file, keeping blank lines (so files stay parallel)
 * but dropping the empty string after a trailing newline.
 * @param {string} path
 * @returns {Promise<string[]>}
 */
async function readLines(path) {
    const lines = (await readFile(path, 'utf8')).split('\n');
    if (lines.length && lines[lines.length - 1] === '') lines.pop();
    return lines;
}

/** Load the float16 model the extension ships and run every set through it. */
async function predictShakkala() {
    const tf = await import('@tensorflow/tfjs-core');
    await import('@tensorflow/tfjs-backend-wasm');
    const {loadLayersModel} = await import('@tensorflow/tfjs-layers');
    const {readModelArtifacts, quantizeToFloat16} = await import('../scripts/quantize_model.mjs');
    const {diacritize_batch, chunkSegments} = await import('../text_encoding.mjs');

    if (!await tf.setBackend('wasm')) throw new Error('wasm backend unavailable');
    await tf.ready();
    const raw = await readModelArtifacts(join(repoRoot, 'model'));
    const {modelJSON, weightData} = quantizeToFloat16(raw.modelJSON, raw.weightData);
    const model = await loadLayersModel(tf.io.fromMemory({
        modelTopology: modelJSON.modelTopology,
        weightSpecs: modelJSON.weightsManifest.flatMap(g => g.weights),
        weightData,
    }));

    const outDir = join(evalDir, 'predictions', 'shakkala');
    await mkdir(outDir, {recursive: true});
    for (const set of Object.keys(SETS)) {
        const inputs = (await readLines(join(evalDir, 'data', `${set}.txt`))).map(stripForInput);
        const t0 = performance.now();
        // Same chunking + batching the background service worker uses.
        const out = [];
        const segments = inputs.map((text, id) => ({id, text}));
        for (const chunk of chunkSegments(segments)) {
            const results = await diacritize_batch(tf, model, chunk.map(s => s.text));
            out.push(...results);
        }
        await writeFile(join(outDir, `${set}.txt`), out.join('\n') + '\n');
        console.log(`shakkala: ${set} predicted in ${((performance.now() - t0) / 1000).toFixed(1)}s`);
    }
}

/** Score every model's predictions; returns {model: {set: rates}}. */
async function scoreAll() {
    const predRoot = join(evalDir, 'predictions');
    const models = existsSync(predRoot) ? (await readdir(predRoot)).sort() : [];
    const results = {};
    for (const model of models) {
        for (const set of Object.keys(SETS)) {
            const hypPath = join(predRoot, model, `${set}.txt`);
            if (!existsSync(hypPath)) continue;
            const ref = await readLines(join(evalDir, 'data', `${set}.txt`));
            const hyp = await readLines(hypPath);
            (results[model] ??= {})[set] = scoreCorpus(ref, hyp);
        }
    }
    return results;
}

/** Render results as one markdown table per test set. */
function formatTables(results) {
    const pct = x => (100 * x).toFixed(1).padStart(5);
    let md = '';
    for (const [set, title] of Object.entries(SETS)) {
        const rows = Object.entries(results).filter(([, r]) => r[set]);
        if (!rows.length) continue;
        md += `\n### ${title}\n\n`;
        md += '| model | WER | WER lenient | WER no-CE | DER | DER lenient | DER no-CE | words not aligned |\n';
        md += '|---|---:|---:|---:|---:|---:|---:|---:|\n';
        for (const [model, r] of rows.sort((a, b) => a[1][set].werLenient - b[1][set].werLenient)) {
            const s = r[set];
            md += `| ${model} | ${pct(s.wer)}% | ${pct(s.werLenient)}% | ${pct(s.werNoCE)}% | ` +
                `${pct(s.der)}% | ${pct(s.derLenient)}% | ${pct(s.derNoCE)}% | ${s.unaligned}/${s.words} |\n`;
        }
    }
    return md;
}

if (!process.argv.includes('--score-only'))
    await predictShakkala();
const results = await scoreAll();
await writeFile(join(evalDir, 'results.json'), JSON.stringify(results, null, 2) + '\n');
console.log(formatTables(results));
