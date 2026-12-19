// Browser inference benchmark: compares runtimes/backends/quantisations for
// the CATT model on identical inputs, in real Chromium, end to end (text in,
// diacritized text out), with accuracy checked on every configuration.
//
// Usage:
//   node dev/bench/run_bench.mjs [--configs name,name] [--reps 30]
//   ORT_MODEL_DIR=/path/with/merged/onnx  (served at /ortm/; see
//   dev/bench/prepare_models.py) CHROME=/path/to/chrome
//
// Each configuration runs in a fresh browser (cold start, HTTP cache off).
// Peak memory and CPU time are sampled from /proc over every Chromium
// process, so wasm heaps and GPU-process memory are included. Linux only.

import {build} from 'esbuild';
import http from 'node:http';
import {readFile, readdir, writeFile} from 'node:fs/promises';
import {join, dirname, extname, resolve, sep} from 'node:path';
import {fileURLToPath} from 'node:url';
import puppeteer from 'puppeteer';

const root = join(dirname(fileURLToPath(import.meta.url)), '..', '..'); // repo root
const ORT_DIR = process.env.ORT_MODEL_DIR || join(root, 'dev', 'bench', 'models');
const CHROME = process.env.CHROME || process.env.PUPPETEER_EXECUTABLE_PATH;
/** Per-configuration time limit (a software-emulated GPU path can crawl). */
const TIMEOUT_MS = Number(process.env.BENCH_TIMEOUT_MS || 600_000);

/** Every configuration the benchmark knows; select with --configs. */
const CONFIGS = {
    // --- model choice: each candidate on its best runtime -------------------
    // CATT encoder-only as v1.2 shipped it (tfjs wasm, service worker)
    'CATT v1.2: tfjs-wasm': {engine: 'catt-tfjs', model: '/ortm/catt_tfjs_u8/'},
    // CATT's released ONNX graph on ONNX Runtime Web
    'CATT released fp32: ort-wasm': {engine: 'catt-ort', ep: 'wasm', model: '/ortm/catt_eo.onnx'},
    'CATT released int8: ort-wasm': {engine: 'catt-ort', ep: 'wasm', model: '/ortm/catt_eo_int8.onnx'},
    'CATT released int8: ort-wasm x4': {engine: 'catt-ort', ep: 'wasm', model: '/ortm/catt_eo_int8.onnx', threads: 4},
    // CATT rebuilt with fused kernels (scripts/build_onnx_model.py) = shipped
    'CATT fused fp32: ort-wasm': {engine: 'catt-ort', ep: 'wasm', model: '/ortm/catt_fused.onnx'},
    'CATT fused int8: ort-wasm': {engine: 'catt-ort', ep: 'wasm', model: '/ortm/catt_fused_int8.onnx'},
    'CATT fused int8: ort-wasm x2': {engine: 'catt-ort', ep: 'wasm', model: '/ortm/catt_fused_int8.onnx', threads: 2},
    'CATT fused int8: ort-wasm x4': {engine: 'catt-ort', ep: 'wasm', model: '/ortm/catt_fused_int8.onnx', threads: 4},
    // Rababa CBHG (MIT): released ONNX, batch dimension freed
    'Rababa fp32: ort-wasm': {engine: 'rababa-ort', ep: 'wasm', model: '/ortm/rababa.onnx'},
    'Rababa int8: ort-wasm': {engine: 'rababa-ort', ep: 'wasm', model: '/ortm/rababa_int8.onnx'},
    // Shakkala BiLSTM as v1.1 shipped it
    'Shakkala v1.1: tfjs-wasm': {engine: 'shakkala-tfjs', model: '/ortm/shakkala/model.json'},

    // --- tuning of the shipped configuration (fused int8, threads) ----------
    // shipped settings at 2 vs 4 threads: page time and CPU (battery) cost
    'tune: window 400 x2': {engine: 'catt-ort', ep: 'wasm', model: '/ortm/catt_fused_int8.onnx', threads: 2, window: 400},
    'tune: window 400 x4': {engine: 'catt-ort', ep: 'wasm', model: '/ortm/catt_fused_int8.onnx', threads: 4, window: 400},
    'tune: window 128 x4': {engine: 'catt-ort', ep: 'wasm', model: '/ortm/catt_fused_int8.onnx', threads: 4, window: 128},
    'tune: budget 4096 x4': {engine: 'catt-ort', ep: 'wasm', model: '/ortm/catt_fused_int8.onnx', threads: 4, tokensPerPredict: 4096},
    'tune: budget 1024 x4': {engine: 'catt-ort', ep: 'wasm', model: '/ortm/catt_fused_int8.onnx', threads: 4, tokensPerPredict: 1024},
    'tune: blockwise q8 x4': {engine: 'catt-ort', ep: 'wasm', model: '/ortm/catt_fused_q8.onnx', threads: 4},
    'tune: blockwise q4 x4': {engine: 'catt-ort', ep: 'wasm', model: '/ortm/catt_fused_q4.onnx', threads: 4},

    // --- GPU: needs a real GPU (not measurable in headless CI containers) ---
    'GPU: CATT fused fp32 ort-webgpu': {engine: 'catt-ort', ep: 'webgpu', model: '/ortm/catt_fused.onnx'},
};

/** Run by default: the model comparison and the shipped configuration. */
const DEFAULT_CONFIGS = Object.keys(CONFIGS).filter(k => !k.startsWith('tune:') && !k.startsWith('GPU:')
    && k !== 'Rababa int8: ort-wasm');

const MIME = {'.html': 'text/html', '.mjs': 'text/javascript', '.js': 'text/javascript',
    '.wasm': 'application/wasm', '.json': 'application/json', '.txt': 'text/plain'};

/** Static server over the repo (+ /ortm/ -> ORT_DIR, /bench-dist/ -> bundle). */
function serve(bundleDir) {
    const server = http.createServer(async (req, res) => {
        const path = decodeURIComponent(new URL(req.url, 'http://x').pathname);
        const [base, rel] = path.startsWith('/ortm/') ? [ORT_DIR, path.slice(6)]
            : path.startsWith('/bench-dist/') ? [bundleDir, path.slice(12)]
            : [root, path];
        const file = resolve(base, '.' + (rel.startsWith('/') ? rel : '/' + rel));
        // decoded %2F can smuggle '..' past URL normalisation: stay inside base
        if (file !== base && !file.startsWith(base + sep)) { res.writeHead(403); res.end(); return; }
        try {
            const body = await readFile(file);
            res.writeHead(200, {
                'Content-Type': MIME[extname(file)] || 'application/octet-stream',
                'Cache-Control': 'no-store',
                // cross-origin isolation, so SharedArrayBuffer (wasm threads)
                // is available for the threaded configuration
                'Cross-Origin-Opener-Policy': 'same-origin',
                'Cross-Origin-Embedder-Policy': 'require-corp',
            });
            res.end(body);
        } catch {
            res.writeHead(404); res.end();
        }
    });
    return new Promise(r => server.listen(0, '127.0.0.1', () => r(server)));
}

/** @param {number} pid @returns {number[]} pid and all its descendants */
async function processTree(pid) {
    const children = new Map();
    for (const d of await readdir('/proc')) {
        if (!/^\d+$/.test(d)) continue;
        try {
            const stat = await readFile(`/proc/${d}/stat`, 'utf8');
            const ppid = Number(stat.slice(stat.lastIndexOf(')') + 2).split(' ')[1]);
            if (!children.has(ppid)) children.set(ppid, []);
            children.get(ppid).push(Number(d));
        } catch { /* exited */ }
    }
    const out = [], stack = [pid];
    while (stack.length) { const p = stack.pop(); out.push(p); stack.push(...(children.get(p) || [])); }
    return out;
}

/** Sum of RSS (MB) and CPU seconds (user+sys) over a process tree. */
async function usage(pid) {
    let rss = 0, cpu = 0;
    const tick = 100; // USER_HZ on Linux
    for (const p of await processTree(pid)) {
        try {
            const st = (await readFile(`/proc/${p}/stat`, 'utf8'));
            const f = st.slice(st.lastIndexOf(')') + 2).split(' ');
            cpu += (Number(f[11]) + Number(f[12])) / tick;      // utime + stime
            rss += Number(f[21]) * 4096 / 1e6;                   // rss pages
        } catch { /* exited */ }
    }
    return {rss, cpu};
}

async function runOne(name, cfg, base, reps) {
    const browser = await puppeteer.launch({
        executablePath: CHROME,
        headless: true,
        args: ['--no-sandbox', '--enable-unsafe-webgpu', '--js-flags=--expose-gc'],
    });
    const pid = browser.process().pid;
    try {
        const page = await browser.newPage();
        await page.setCacheEnabled(false);
        // surface page-side failures (module load errors never reach __benchResult)
        page.on('response', r => { if (r.status() >= 400) process.stderr.write(`\n  [${r.status()}] ${r.url()}\n`); });
        page.on('pageerror', e => process.stderr.write(`\n  [page error] ${String(e).split('\n')[0]}\n`));
        page.on('console', m => { if (m.text().startsWith('[bench]')) process.stderr.write(` ${m.text().slice(8)};`); else if (m.type() === 'error' && !m.text().includes('404')) process.stderr.write(`\n  [console] ${m.text().slice(0, 200)}\n`); });
        await page.goto(`${base}/dev/bench/blank.html`);
        const before = await usage(pid);
        let peak = before.rss, done = false;
        const sampler = (async () => {
            while (!done) {
                peak = Math.max(peak, (await usage(pid)).rss);
                await new Promise(r => setTimeout(r, 50));
            }
        })();
        let result;
        try {
            const hash = encodeURIComponent(JSON.stringify({...cfg, reps}));
            await page.goto(`${base}/dev/bench/index.html#${hash}`);
            await page.waitForFunction('window.__benchResult', {timeout: TIMEOUT_MS, polling: 200});
            result = await page.evaluate('window.__benchResult');
        } finally {
            done = true; // always stop the sampler, or it keeps node alive
            await sampler;
        }
        const after = await usage(pid);
        return {name, ...result, peakRssMB: peak, deltaRssMB: peak - before.rss, cpuSec: after.cpu - before.cpu};
    } finally {
        await browser.close();
    }
}

async function main() {
    const args = process.argv.slice(2);
    const pick = args.includes('--configs') ? args[args.indexOf('--configs') + 1].split(',')
        : args.includes('--all') ? Object.keys(CONFIGS) : DEFAULT_CONFIGS;
    const reps = args.includes('--reps') ? Number(args[args.indexOf('--reps') + 1]) : 30;

    const bundleDir = join(root, 'dev', 'bench', '.dist');
    await build({
        entryPoints: [join(root, 'dev', 'bench', 'page.mjs')], bundle: true, format: 'esm',
        splitting: true, outdir: bundleDir, logLevel: 'error',
    });
    const server = await serve(bundleDir);
    const base = `http://127.0.0.1:${server.address().port}`;
    const results = [];
    for (const name of pick) {
        if (!CONFIGS[name]) { console.error(`unknown config ${name}`); continue; }
        process.stderr.write(`${name} ... `);
        const r = await runOne(name, CONFIGS[name], base, reps).catch(e => ({name, ok: false, error: String(e)}));
        process.stderr.write(r.ok
            ? `ok  init ${r.initMs.toFixed(0)}ms short p50 ${r.shortP50.toFixed(0)}ms page ${r.pageMs.toFixed(0)}ms WER ${(r.werLearner * 100).toFixed(1)}%\n`
            : `FAILED ${r.error.split('\n')[0]}\n`);
        results.push(r);
    }
    server.close();
    await writeFile(join(root, 'dev', 'bench', 'results.json'), JSON.stringify(results, null, 2));

    const f = (x, d = 0) => (x === undefined ? '-' : x.toFixed(d));
    console.log('| config | backend | init ms | first ms | short p50/p95 ms | para p50/p95 ms | page ms (chars/s) | RSS growth MB | CPU s | WER learner | WER wiki |');
    console.log('|---|---|---|---|---|---|---|---|---|---|---|');
    for (const r of results) {
        if (!r.ok) { console.log(`| ${r.name} | failed: ${r.error.split('\n')[0].slice(0, 80)} |`); continue; }
        console.log(`| ${r.name} | ${r.backend} | ${f(r.initMs)} | ${f(r.firstMs)} | ${f(r.shortP50)} / ${f(r.shortP95)} | ${f(r.paraP50)} / ${f(r.paraP95)} | ${f(r.pageMs)} (${f(r.pageCharsPerSec)}) | ${f(r.deltaRssMB)} | ${f(r.cpuSec, 1)} | ${f(r.werLearner * 100, 1)}% | ${f(r.werWiki * 100, 1)}% |`);
    }
}

main();
