// Browser side of the benchmark: loaded by bench/index.html, configured by
// the URL hash (JSON), and reports through window.__benchResult.
//
// Protocol for one engine (fresh page each time, so "init" is a cold start
// apart from the HTTP cache, which run_bench.mjs disables):
//   init     runtime import + backend init + weight download + session build
//   first    first diacritize() of the short sentence (kernel/shader compile)
//   short    warm p50/p95 over repeated short-sentence calls (a selection)
//   para     warm p50/p95 over a ~600-char paragraph
//   page     median of whole-page runs through diacritize_batch, as the
//            extension does for a page (many segments, token-budget batches)
//   accuracy WER on the learner set + a WikiNews slice, scored like eval/

import {cattTfjs, cattOrt, rababaOrt, shakkalaTfjs} from './engines.mjs';
import {scoreCorpus, stripForInput} from '../../eval/metrics.mjs';

/** @param {number[]} xs @param {number} q quantile in [0,1] */
function quantile(xs, q) {
    const s = [...xs].sort((a, b) => a - b);
    return s[Math.min(s.length - 1, Math.floor(q * s.length))];
}

/** @param {string} url @returns {Promise<string[]>} non-empty, non-heading lines */
async function lines(url) {
    const txt = await (await fetch(url)).text();
    return txt.split('\n').map(l => l.trim()).filter(l => l && !l.startsWith('#'));
}

async function main() {
    const cfg = JSON.parse(decodeURIComponent(location.hash.slice(1)));
    const t0 = performance.now();
    const opts = {threads: cfg.threads, window: cfg.window, tokensPerPredict: cfg.tokensPerPredict};
    const eng = cfg.engine === 'catt-tfjs' ? await cattTfjs(cfg.model, opts)
        : cfg.engine === 'catt-ort' ? await cattOrt(cfg.ep, cfg.model, opts)
        : cfg.engine === 'rababa-ort' ? await rababaOrt(cfg.ep, cfg.model, opts)
        : cfg.engine === 'shakkala-tfjs' ? await shakkalaTfjs(cfg.model)
        : null;
    if (!eng) throw new Error(`unknown engine ${cfg.engine}`);
    const tInit = performance.now() - t0;
    console.info(`[bench] init ${tInit.toFixed(0)}ms`);
    const one = async text => (await eng.diacritizeBatch([text]))[0];

    const learner = await lines('/eval/data/learner_msa.txt');
    const wiki = (await lines('/eval/data/wikinews_test.txt'));
    const SHORT = stripForInput(learner[0]); // the review's sentence, ~100 chars
    const PARA = stripForInput(wiki.slice(0, 4).join(' ')).slice(0, 600);
    const PAGE = wiki.slice(10, 70).map(stripForInput); // ~60 page segments

    let t = performance.now();
    await one(SHORT);
    const tFirst = performance.now() - t;
    console.info(`[bench] first ${tFirst.toFixed(0)}ms`);

    /** time n calls of fn, return per-call ms */
    async function times(n, fn) {
        const out = [];
        for (let i = 0; i < n; i++) {
            const s = performance.now();
            await fn();
            out.push(performance.now() - s);
        }
        return out;
    }
    const short = await times(cfg.reps ?? 30, () => one(SHORT));
    const para = await times(Math.ceil((cfg.reps ?? 30) / 3), () => one(PARA));
    const page = await times(3, () => eng.diacritizeBatch(PAGE));
    console.info('[bench] timing done');
    const pageChars = PAGE.reduce((n, s) => n + s.length, 0);

    // Accuracy: same inputs/scoring as eval/run_eval.mjs (subset of WikiNews
    // for time; the learner set is complete).
    const wikiAcc = wiki.slice(0, 80);
    const hypL = await eng.diacritizeBatch(learner.map(stripForInput));
    const hypW = await eng.diacritizeBatch(wikiAcc.map(stripForInput));
    const accL = scoreCorpus(learner, hypL);
    const accW = scoreCorpus(wikiAcc, hypW);

    eng.dispose();
    return {
        backend: eng.backend,
        initMs: tInit,
        firstMs: tFirst,
        shortChars: SHORT.length,
        shortP50: quantile(short, 0.5), shortP95: quantile(short, 0.95),
        paraChars: PARA.length,
        paraP50: quantile(para, 0.5), paraP95: quantile(para, 0.95),
        pageChars, pageMs: quantile(page, 0.5),
        pageCharsPerSec: pageChars / (quantile(page, 0.5) / 1000),
        werLearner: accL.wer, werWiki: accW.wer, derWiki: accW.der,
    };
}

main().then(
    r => { window.__benchResult = {ok: true, ...r}; },
    e => { window.__benchResult = {ok: false, error: String(e?.stack || e)}; },
);
