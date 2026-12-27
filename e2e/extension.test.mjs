// Full end-to-end test: launches real Chrome with the built extension,
// opens locally served snapshots of real news homepages, simulates Ctrl+A,
// invokes the extension exactly like the toolbar click does, then inspects
// the FINAL page HTML: every Arabic-bearing element type must have received
// tashkeel. Reports the model runtime (threads) and end-to-end timing.
//
// Prereqs: `npm run build` (dist/) and `npm run fixtures` (page snapshots).
// Run with: npm run test:e2e
import {test, describe, before, after} from 'node:test';
import assert from 'node:assert/strict';
import {readFile, writeFile, mkdtemp, cp, rename} from 'node:fs/promises';
import {existsSync} from 'node:fs';
import {createServer} from 'node:http';
import {tmpdir} from 'node:os';
import {join, dirname, basename} from 'node:path';
import {fileURLToPath} from 'node:url';
import puppeteer from 'puppeteer';
import {FIXTURES as ALL_FIXTURES} from '../scripts/fixtures_list.mjs';

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), '..');
const DIST = join(repoRoot, 'dist');
const FIXTURES = ALL_FIXTURES.map(f => f.name)
    .filter(f => existsSync(join(repoRoot, 'tests', 'fixtures', f)));

// Arabic tashkeel range (tanwin, short vowels, shadda, sukun).
const MARKS = '\\u064B-\\u0652';
// Prefer a live news fixture for the multi-run scenarios; fall back to the
// committed regression page (always present) so CI runs offline.
const LIVE = FIXTURES.find(f => f !== 'regression-page.html') || FIXTURES[0];

// Source modules a test page may import, to check layout rules in real Chrome.
const MODULES = ['content_runtime.mjs', 'content_lib.mjs', 'text_encoding.mjs'];

const missing = FIXTURES.length === 0 ? 'fixtures missing — run `npm run fixtures`'
    : !existsSync(join(DIST, 'manifest.json')) ? 'dist missing — run `npm run build`'
    : false;

// A skipped suite exits 0, so on CI a blocked fixture fetch would look
// identical to a passing run. Never let that happen silently.
if (missing && process.env.CI)
    throw new Error(`e2e cannot run on CI: ${missing}`);

describe('extension end-to-end in Chrome', {skip: missing}, () => {
    let browser, server, sw, origin, extDir;

    // -- shared Chrome-driving helpers -------------------------------------

    async function openFixture(fixture) {
        const page = await browser.newPage();
        await page.setRequestInterception(true);
        page.on('request', req =>
            req.url().startsWith(origin) ? req.continue() : req.abort());
        await page.goto(`${origin}/${fixture}`, {waitUntil: 'domcontentloaded', timeout: 30000});
        return page;
    }

    const selectAll = (page) => page.evaluate(() => {
        const range = document.createRange();
        range.selectNodeContents(document.body);
        const sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
    });

    // exactly what chrome.action.onClicked -> invoke() does
    // Drives the extension's REAL invoke() — frame probe, frameIds narrowing
    // and the selection-only handshake included — rather than a copy of it,
    // so routing regressions surface here.
    const invokeOn = (page, file = 'content.js') => sw.evaluate(async (url, file) => {
        const [tab] = await chrome.tabs.query({url});
        if (!tab) throw new Error(`no tab matched ${url} (closed, or host permission missing)`);
        await globalThis.__tashkeelInvoke(tab, file);
    }, page.url(), file);

    // Count over the same node set the violation report walks — innerText
    // only reflects RENDERED text, so results landing in display:none
    // subtrees wouldn't move the count and the stability loop could exit
    // before they arrived.
    const markCount = (page) => page.evaluate((MARKS) => {
        const re = new RegExp(`[${MARKS}]`, 'g');
        const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
        let n = 0;
        for (let node = walker.nextNode(); node; node = walker.nextNode()) {
            if (node.parentElement && node.parentElement.closest('script,style,noscript,template'))
                continue;
            n += (node.textContent.match(re) || []).length;
        }
        return n;
    }, MARKS);

    // Clear the run marker so a previous run can't be mistaken for this one.
    const armRun = (page) => page.evaluate(() =>
        document.documentElement.removeAttribute('data-tashkeel-busy'));

    // Wait for the content script to signal the run finished, rather than
    // guessing from when the DOM stops changing — a slow chunk looked exactly
    // like completion and cut measurements short on the biggest pages.
    async function waitForStable(page, baseline, t0) {
        let last = baseline, first = 0, sawBusy = false, idle = 0;
        const deadline = Date.now() + 180000;
        while (Date.now() < deadline) {
            await new Promise(r => setTimeout(r, 250));
            const [busy, n] = await Promise.all([
                page.evaluate(() => document.documentElement.hasAttribute('data-tashkeel-busy')),
                markCount(page),
            ]);
            if (n > baseline && first === 0) first = performance.now() - t0;
            last = n;
            if (busy) { sawBusy = true; idle = 0; continue; }
            // Finished: either we watched it run, or it completed between
            // polls and left new marks behind.
            if (sawBusy || n > baseline) break;
            // Nothing yet. A cold service worker reloads the model first, so
            // give it room before concluding no run started at all.
            if (++idle > 240) break; // 60s
        }
        return {count: last, firstMs: first, totalMs: performance.now() - t0};
    }


    // Share of Arabic text nodes (2+ letters, rendered) that carry tashkeel.
    // A run that failed and rolled back scores ~0; a complete run ~1.
    const dottedRatio = (page) => page.evaluate((MARKS) => {
        const MARK = new RegExp(`[${MARKS}]`);
        const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
        let capable = 0, dotted = 0;
        for (let node = walker.nextNode(); node; node = walker.nextNode()) {
            if (node.parentElement && node.parentElement.closest(
                'script,style,noscript,template,option,select,textarea')) continue;
            if ((node.textContent.match(/[ء-ي]/g) || []).length < 2) continue;
            capable++;
            if (MARK.test(node.textContent)) dotted++;
        }
        return capable ? dotted / capable : 0;
    }, MARKS);

    /**
     * Whole-page run on a fresh tab of `fixture`; resolves to its dotted ratio.
     * @param {string} fixture
     * @returns {Promise<{ratio: number, totalMs: number}>}
     */
    let runSeq = 0;
    async function fullRun(fixture) {
        // a unique query string per tab: invokeOn finds its tab by URL, and
        // two tabs of the same URL would both resolve to the first
        const page = await openFixture(`${fixture}?run=${++runSeq}`);
        try {
            await selectAll(page);
            await armRun(page);
            const t0 = performance.now();
            await invokeOn(page);
            const {totalMs} = await waitForStable(page, 0, t0);
            return {ratio: await dottedRatio(page), totalMs};
        } finally {
            await page.close();
        }
    }

    // Close the model host from the service worker, as an idle close does.
    const closeHost = () => sw.evaluate(() => chrome.offscreen.closeDocument().catch(() => {}));

    // -----------------------------------------------------------------------

    before(async () => {
        // Serve fixtures by name; block everything else so the snapshots'
        // external references don't hit the network.
        server = createServer(async (req, res) => {
            const name = basename(new URL(req.url, 'http://x/').pathname);
            if (MODULES.includes(name)) {
                res.setHeader('content-type', 'text/javascript; charset=utf-8');
                return res.end(await readFile(join(repoRoot, name)));
            }
            if (!FIXTURES.includes(name)) {
                res.statusCode = 404;
                return res.end('not found');
            }
            res.setHeader('content-type', 'text/html; charset=utf-8');
            res.end(await readFile(join(repoRoot, 'tests', 'fixtures', name)));
        });
        await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
        origin = `http://127.0.0.1:${server.address().port}`;

        // The shipped extension has only activeTab (granted by a real user
        // gesture, which automation cannot produce), so the test copy gets
        // host_permissions for the local origin instead.
        extDir = await mkdtemp(join(tmpdir(), 'tashkeel-e2e-'));
        await cp(DIST, extDir, {recursive: true});
        const manifest = JSON.parse(await readFile(join(extDir, 'manifest.json'), 'utf8'));
        manifest.host_permissions = [`${origin}/*`];
        await writeFile(join(extDir, 'manifest.json'), JSON.stringify(manifest));

        browser = await puppeteer.launch({
            headless: true,
            args: [
                `--disable-extensions-except=${extDir}`,
                `--load-extension=${extDir}`,
                ...(process.env.CI ? ['--no-sandbox'] : []),
            ],
        });

        const swTarget = await browser.waitForTarget(
            t => t.type() === 'service_worker' && t.url().includes('background.js'),
            {timeout: 30000});
        sw = await swTarget.worker();
    });

    after(async () => {
        if (browser) await browser.close();
        if (server) server.close();
    });

    test('offscreen model host loads the model on threaded wasm', async () => {
        const t0 = Date.now();
        const ready = await sw.evaluate(() => globalThis.__tashkeelEnsureModel());
        assert.equal(ready, true, 'model must load and warm up');
        const backend = await sw.evaluate(() => globalThis.__tashkeelBackend);
        console.log(`# model runtime in real Chrome: ${backend}, ready in ${Date.now() - t0}ms`);
        assert.match(backend, /^ort-wasm x\d+$/);
        // Threads need a cross-origin isolated offscreen document; x1 here
        // would mean the COOP/COEP manifest keys stopped taking effect.
        // (CI runners with <= 3 cores legitimately get 1 thread.)
        const cores = await sw.evaluate(() => navigator.hardwareConcurrency);
        if (cores >= 4) assert.notEqual(backend, 'ort-wasm x1', 'expected wasm threads in the offscreen document');
    });

    for (const fixture of FIXTURES) {
        test(`Ctrl+A + invoke diacritizes every Arabic element type: ${fixture}`, async () => {
            const page = await openFixture(fixture);
            await selectAll(page);
            const baseline = await markCount(page);
            // pages can ship marks inside their own script JSON (a vocalized
            // quote in an article payload) — assert we don't ADD any there
            const scriptMarks = () => page.evaluate((MARKS) =>
                [...document.querySelectorAll('script,style')].reduce((n, el) =>
                    n + (el.textContent.match(new RegExp(`[${MARKS}]`, 'g')) || []).length, 0), MARKS);
            const scriptMarksBefore = await scriptMarks();

            await armRun(page);
            const t0 = performance.now();
            await invokeOn(page);
            const {count, firstMs, totalMs} = await waitForStable(page, baseline, t0);
            assert.ok(count > baseline, 'no tashkeel appeared within the deadline');
            console.log(`# ${fixture}: first marks after ${(firstMs / 1000).toFixed(1)}s, ` +
                `${count - baseline} marks added after ~${(totalMs / 1000).toFixed(1)}s`);

            // Inspect the final HTML: group Arabic text nodes by element type.
            const report = await page.evaluate((MARKS) => {
                const CAN_TASHKEEL = /[ء-ي]/g;
                const MARK = new RegExp(`[${MARKS}]`);
                const perTag = {};
                const violations = [];
                const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
                for (let node = walker.nextNode(); node; node = walker.nextNode()) {
                    const text = node.textContent;
                    const capable = (text.match(CAN_TASHKEEL) || []).length;
                    if (capable === 0) continue;
                    // Same exclusions the extension applies: unrendered text,
                    // and form controls whose text IS their submitted value.
                    if (node.parentElement && node.parentElement.closest(
                        'script,style,noscript,template,option,select,textarea'))
                        continue; // intentionally untouched
                    const tag = node.parentElement ? node.parentElement.tagName.toLowerCase() : '?';
                    const entry = perTag[tag] ??= {nodes: 0, dotted: 0, capableChars: 0};
                    entry.nodes++;
                    entry.capableChars += capable;
                    if (MARK.test(text)) entry.dotted++;
                    else if (capable >= 2)
                        violations.push({tag, text: text.slice(0, 60)});
                }
                return {perTag, violations};
            }, MARKS);

            const tags = Object.entries(report.perTag)
                .sort((a, b) => b[1].nodes - a[1].nodes);
            for (const [tag, s] of tags)
                console.log(`# ${fixture} <${tag}>: ${s.dotted}/${s.nodes} nodes dotted (${s.capableChars} capable chars)`);

            // Ratio floor rather than exact zero: fixtures are re-downloaded
            // every run, and a stray short Arabic node the model legitimately
            // leaves bare must not fail the build. A real regression moves
            // this far below 1.
            const totalNodes = tags.reduce((n, [, s]) => n + s.nodes, 0);
            const dottedNodes = tags.reduce((n, [, s]) => n + s.dotted, 0);
            const ratio = dottedNodes / totalNodes;
            assert.ok(ratio >= 0.99,
                `only ${dottedNodes}/${totalNodes} (${(ratio * 100).toFixed(1)}%) Arabic nodes dotted; ` +
                `examples left undotted: ${JSON.stringify(report.violations.slice(0, 5))}`);

            // script/style content must stay untouched
            assert.equal(await scriptMarks(), scriptMarksBefore,
                'script/style content must never be diacritized');

            // Save the dotted page for inspection.
            const out = join(process.env.E2E_SNAPSHOT_DIR || tmpdir(), `tashkeel-e2e-${fixture}`);
            await writeFile(out, await page.content());
            console.log(`# dotted page saved to ${out}`);
            await page.close();
        });
    }

    test('infinite-scroll re-run: only newly loaded content is processed', async () => {
        const fixture = LIVE;
        const page = await openFixture(fixture);

        // First full run.
        await selectAll(page);
        await armRun(page);
        const t0 = performance.now();
        await invokeOn(page);
        const first = await waitForStable(page, 0, t0);
        assert.ok(first.count > 0);

        // Re-run with nothing new: everything is already vocalised, so the
        // mark count must not change.
        await selectAll(page);
        await armRun(page);
        await invokeOn(page);
        await new Promise(r => setTimeout(r, 4000));
        const afterRerun = await markCount(page);
        assert.equal(afterRerun, first.count,
            're-running on an already-vocalised page must not re-process anything');

        // Simulate content loaded by scrolling, then Ctrl+A again.
        await page.evaluate(() => {
            const div = document.createElement('div');
            div.id = 'scrolled-in';
            div.textContent = 'محتوى جديد تم تحميله بالتمرير: أعلنت الحكومة اليوم عن خطة جديدة ' +
                'لتحسين وسائل النقل العام في المدن الكبرى في مختلف أنحاء البلاد';
            document.body.appendChild(div);
        });
        await selectAll(page);
        await armRun(page);
        const t1 = performance.now();
        await invokeOn(page);
        const incremental = await waitForStable(page, afterRerun, t1);

        const newDivMarks = await page.evaluate((MARKS) =>
            (document.getElementById('scrolled-in').textContent
                .match(new RegExp(`[${MARKS}]`, 'g')) || []).length, MARKS);
        assert.ok(newDivMarks > 10, 'the scrolled-in content must receive tashkeel');
        assert.equal(incremental.count - first.count, newDivMarks,
            'a re-run must add marks only inside the newly loaded content');
        assert.ok(incremental.totalMs < first.totalMs / 2,
            `incremental run (${incremental.totalMs.toFixed(0)}ms) should be far faster ` +
            `than the full run (${first.totalMs.toFixed(0)}ms)`);
        console.log(`# incremental re-run: full page ${(first.totalMs / 1000).toFixed(1)}s, ` +
            `new-content-only ${(incremental.totalMs / 1000).toFixed(1)}s (+${newDivMarks} marks)`);
        await page.close();
    });

    test('whole-page menu ignores a surviving selection', async () => {
        // Regression: the "Add tashkeel to the whole page" menu item used to
        // route through the selection probe, so any leftover selection
        // silently narrowed the scope to just that selection.
        const fixture = LIVE;
        const page = await openFixture(fixture);

        // Leave a small selection active, then invoke the whole-page entry
        // exactly like the menu handler does.
        await page.evaluate(() => {
            const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
            let node;
            while ((node = walker.nextNode()) && !/[ء-ي]{4}/.test(node.textContent));
            const range = document.createRange();
            range.selectNodeContents(node);
            const sel = window.getSelection();
            sel.removeAllRanges();
            sel.addRange(range);
        });
        await armRun(page);
        const t0 = performance.now();
        await sw.evaluate(async (url) => {
            const [tab] = await chrome.tabs.query({url});
            if (!tab) throw new Error(`no tab matched ${url} (closed, or host permission missing)`);
            await globalThis.__tashkeelInvokeWholePage(tab);
        }, page.url());
        const {count} = await waitForStable(page, 0, t0);
        assert.ok(count > 500,
            `whole-page mode must dot far more than the selection (got ${count} marks)`);
        await page.close();
    });

    test('whole-page still works after a selection-scoped run in the same frame', async () => {
        // Regression: the background marks selection-bearing frames so a
        // vanished selection isn't escalated to a whole-page rewrite. If that
        // marker outlives its run, every later whole-page invocation in the
        // frame dies with "the selection was lost".
        const fixture = LIVE;
        const page = await openFixture(fixture);

        // A selection-scoped run (Remove tashkeel on a selection).
        await page.evaluate(() => {
            const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
            let node;
            while ((node = walker.nextNode()) && !/[ء-ي]{4}/.test(node.textContent));
            const range = document.createRange();
            range.selectNodeContents(node);
            const sel = window.getSelection();
            sel.removeAllRanges();
            sel.addRange(range);
        });
        await invokeOn(page, 'content_undo.js');
        await new Promise(r => setTimeout(r, 1000));

        // Selection collapses, then a whole-page run in the same frame.
        await page.evaluate(() => window.getSelection().removeAllRanges());
        await armRun(page);
        const t0 = performance.now();
        await invokeOn(page);
        const {count} = await waitForStable(page, 0, t0);
        assert.ok(count > 500,
            `whole-page run after a selection-scoped run must still dot the page (got ${count} marks)`);
        await page.close();
    });

    test('partially-vocalised node: the rest of the node can still be dotted', async () => {
        // Regression for the registry-skip bug: dotting one sentence of a
        // node must not block dotting the rest of that same node later.
        const fixture = FIXTURES[0];
        const page = await openFixture(fixture);
        const nodeText = 'جملة أولى عادية تماما بلا تشكيل. جملة ثانية منفصلة كليا عن الأولى.';
        await page.evaluate((nodeText) => {
            const div = document.createElement('div');
            div.id = 'two-sentences';
            div.textContent = nodeText;
            document.body.appendChild(div);
        }, nodeText);

        const firstLen = 'جملة أولى عادية تماما بلا تشكيل.'.length;
        const selectPart = (from, to) => page.evaluate(({from, to}) => {
            const textNode = document.getElementById('two-sentences').firstChild;
            const range = document.createRange();
            range.setStart(textNode, from);
            range.setEnd(textNode, to);
            const sel = window.getSelection();
            sel.removeAllRanges();
            sel.addRange(range);
        }, {from, to});
        const divMarks = () => page.evaluate((MARKS) =>
            (document.getElementById('two-sentences').textContent
                .match(new RegExp(`[${MARKS}]`, 'g')) || []).length, MARKS);

        // Dot only the first sentence, polling the div directly.
        await selectPart(0, firstLen);
        await invokeOn(page);
        let deadline = Date.now() + 60000;
        while (Date.now() < deadline && (await divMarks()) === 0)
            await new Promise(r => setTimeout(r, 300));
        const afterFirstSentence = await divMarks();
        assert.ok(afterFirstSentence > 0, 'first sentence must get tashkeel');

        // Now select the second (still bare) sentence of the SAME node.
        const div = await page.evaluate(() =>
            document.getElementById('two-sentences').textContent);
        const secondStart = div.indexOf('جملة ثانية');
        assert.ok(secondStart > 0);
        await selectPart(secondStart, div.length);
        await invokeOn(page);
        deadline = Date.now() + 60000;
        while (Date.now() < deadline && (await divMarks()) <= afterFirstSentence)
            await new Promise(r => setTimeout(r, 300));
        const afterSecondSentence = await divMarks();
        assert.ok(afterSecondSentence > afterFirstSentence,
            'the bare rest of a partially-vocalised node must still be processed');
        await page.close();
    });

    test('a page node made only of presentation forms (PDF text) is diacritized', async () => {
        // Regression: the content script's own Arabic check knew only the
        // plain letters, so such nodes never reached the model.
        const page = await openFixture(`${FIXTURES[0]}?presentation`);
        await page.evaluate(() => {
            // positional glyphs of الكتاب, then the one-glyph ligature for Allah
            document.body.innerHTML = '<p id="pdf">\uFE8D\uFEDF\uFEDC\uFE98\uFE8E\uFE8F \uFDF2</p>';
        });
        await armRun(page);
        await invokeOn(page);
        const read = () => page.evaluate(() => document.getElementById('pdf').textContent);
        const deadline = Date.now() + 10000;
        while (Date.now() < deadline && !/[\u064B-\u0652]/.test(await read()))
            await new Promise(r => setTimeout(r, 100));
        const out = await read();
        assert.match(out, /[\u064B-\u0652]/, 'must receive tashkeel');
        assert.equal(out.replace(/[\u064B-\u0652]/g, ''), 'الكتاب الله');
        // Remove tashkeel gives the page back its original glyphs
        await invokeOn(page, 'content_undo.js');
        assert.equal(await read(), '\uFE8D\uFEDF\uFEDC\uFE98\uFE8E\uFE8F \uFDF2');
        await page.close();
    });

    // --- model-host lifecycle regressions ----------------------------------
    // Each of these failed against the v1.2 pre-review background.js
    // (commit 9377b70) and passes now; see the commit that added them.

    test('three tabs invoked together on a closed host share one new host (x3 rounds)', async () => {
        // Regression: concurrent first requests each saw "no document" and
        // both called createDocument; the second threw "Only a single
        // offscreen document may be created" and its page rolled back.
        for (let round = 0; round < 3; round++) {
            await closeHost();
            const runs = await Promise.all([0, 1, 2].map(() => fullRun(FIXTURES[0])));
            for (const r of runs)
                assert.ok(r.ratio >= 0.99, `round ${round + 1}: page only ${(r.ratio * 100).toFixed(1)}% dotted`);
        }
    });

    test('idle-close requests during a run do not break it', async () => {
        // Regression: the host's idle timer can fire just as a new request
        // starts; the old worker closed the document unconditionally and the
        // in-flight request died. Simulate the worst case: an idle request
        // every 50 ms for the whole run, from an extension page (as the
        // offscreen document sends it).
        const ext = await browser.newPage();
        await ext.goto(sw.url().replace('background.js', 'paste.html'));
        await ext.evaluate(() => {
            globalThis.__spam = setInterval(() =>
                chrome.runtime.sendMessage({target: 'background', type: 'offscreen-idle'}).catch(() => {}), 50);
        });
        try {
            const r = await fullRun(FIXTURES[0]);
            assert.ok(r.ratio >= 0.99, `page only ${(r.ratio * 100).toFixed(1)}% dotted under idle requests`);
        } finally {
            await ext.evaluate(() => clearInterval(globalThis.__spam));
            await ext.close();
        }
    });

    test('a host that never answers is replaced once and the request succeeds', async () => {
        // Regression: if the offscreen document exists but nothing in it
        // listens (its script failed, or another page holds the slot), every
        // request failed until the browser restarted. paste.html has no
        // message listener, so it stands in for a dead host.
        await closeHost();
        await sw.evaluate(() => chrome.offscreen.createDocument({
            url: 'paste.html', reasons: ['WORKERS'], justification: 'e2e: dead model host'}));
        const r = await fullRun(FIXTURES[0]);
        assert.ok(r.ratio >= 0.99, `page only ${(r.ratio * 100).toFixed(1)}% dotted after a dead host`);
    });

    test('works without runtime.getContexts (fallback path), twice in a row', async () => {
        // Without getContexts the worker always calls createDocument and
        // treats "single offscreen document" as "exists". Hiding the API says
        // nothing about older Chromes, which differ in other ways (109 rejects
        // the WORKERS reason; see tests/manifest.test.mjs).
        await closeHost();
        await sw.evaluate(() => {
            globalThis.__realGetContexts = chrome.runtime.getContexts;
            Object.defineProperty(chrome.runtime, 'getContexts', {value: undefined, configurable: true, writable: true});
        });
        try {
            assert.equal(await sw.evaluate(() => typeof chrome.runtime.getContexts), 'undefined');
            for (let run = 0; run < 2; run++) { // 1st creates the host, 2nd finds it existing
                const r = await fullRun(FIXTURES[0]);
                assert.ok(r.ratio >= 0.99, `run ${run + 1}: page only ${(r.ratio * 100).toFixed(1)}% dotted`);
                }
        } finally {
            await sw.evaluate(() => {
                Object.defineProperty(chrome.runtime, 'getContexts',
                    {value: globalThis.__realGetContexts, configurable: true, writable: true});
            });
        }
    });

    // -- text split over several nodes, frames and text boxes ----------------

    let blankSeq = 0;
    /** A tab whose body is just `html`. */
    async function openHtml(html) {
        const page = await openFixture(`regression-page.html?html=${++blankSeq}`);
        await page.evaluate(h => { document.body.innerHTML = h; }, html);
        return page;
    }
    /** Run content.js on the tab and wait for it to finish. */
    async function runOn(page) {
        const before = await markCount(page);
        await armRun(page);
        await invokeOn(page);
        await page.waitForFunction(() => !document.documentElement.hasAttribute('data-tashkeel-busy'));
        // the run may not have started yet when nothing is marked
        if (await markCount(page) === before) await new Promise(r => setTimeout(r, 1500));
        await page.waitForFunction(() => !document.documentElement.hasAttribute('data-tashkeel-busy'));
    }
    const SENTENCE = 'يجلس الأطفال في المكتبة الكبيرة كل يوم';
    const bodyText = page => page.evaluate(() => document.body.textContent);

    test('formatting inside a word or sentence does not change the marks', async () => {
        const plain = await openHtml(`<p>${SENTENCE}</p>`);
        await runOn(plain);
        const expected = await bodyText(plain);
        assert.match(expected, new RegExp(`[${MARKS}]`));
        await plain.close();

        for (const html of [
            '<p style="font-size:16px"><span style="float:right;font-size:48px">ي</span>جلس الأطفال في المكتبة الكبيرة كل يوم</p>', // a drop cap
            '<p>يجلس <b>ال</b>أطفال في المكتبة الكبيرة كل يوم</p>',                            // a bold first letter
            '<p>يجلس ال<!-- react --><!-- -->أطفال في المكتبة الكبيرة كل يوم</p>',             // comments between text nodes
            '<p>يجلس <a href="#"><i>الأطفال</i></a> في المكتبة الكبيرة كل يوم</p>',              // a link in the sentence
            '<p><span>يجلس</span> <mark style="padding:0 2px">ال</mark>أطفال في المكتبة الكبيرة كل يوم</p>', // search highlight
        ]) {
            const page = await openHtml(html);
            const original = await page.evaluate(() => document.body.innerHTML);
            await runOn(page);
            assert.equal(await bodyText(page), expected, html);
            // Running again must not touch the pieces: each is part of a marked word.
            await runOn(page);
            assert.equal(await bodyText(page), expected, `second run: ${html}`);
            await invokeOn(page, 'content_undo.js');
            assert.equal(await page.evaluate(() => document.body.innerHTML), original, `undo: ${html}`);
            await page.close();
        }
    });

    test('only text that runs on is joined, judged by the real layout', async () => {
        const page = await openHtml('');
        /** The gaps makeGapBetween reports between the text nodes of `html`. */
        const gaps = html => page.evaluate(async (h) => {
            const {makeGapBetween, collectTextNodes} = await import('/content_runtime.mjs');
            document.body.innerHTML = h;
            const nodes = collectTextNodes(document.body), gap = makeGapBetween();
            return nodes.slice(1).map((n, i) => gap(nodes[i], n));
        }, html);
        const cases = [
            ['<b>ا</b>ب', ['']],
            ['<a><i>ا</i></a><b>ب</b>', ['']],
            ['ا<wbr>ب', ['']],
            ['ا<script>1</script>ب', ['']],
            ['<span style="display:contents">ا</span>ب', ['']],
            ['ا<img>ب', [' ']],
            ['<a style="margin-inline-end:12px">ا</a><a>ب</a>', [' ']],
            ['<a style="padding:0 8px">ا</a><a style="padding:0 8px">ب</a>', [' ']],
            ['<ul><li style="display:inline">ا</li><li style="display:inline">ب</li></ul>', [' ']],
            ['<style>.d::after{content:"·"}</style><a class="d">ا</a><a>ب</a>', [' ']],
            ['<style>.e::after{content:""}</style><a class="e">ا</a><a>ب</a>', ['']],
            ['ا<br>ب', [null]],
            ['<p>ا</p><p>ب</p>', [null]],
            ['ا<div></div>ب', [null]],
            ['<table><tr><td>ا</td><td>ب</td></tr></table>', [null]],
            ['<div style="display:flex"><span>ا</span><span>ب</span></div>', [null]],
            ['<span style="float:right">ا</span>ب', [null]],
            ['<p style="font-size:16px"><span style="float:right;font-size:48px">ا</span>ب</p>', ['']],
            ['<p style="font-size:16px"><span style="float:right">ا</span>ب</p>', [null]],
            ['<span style="position:absolute">ا</span>ب', [null]],
            ['<button>ا</button><button>ب</button>', [null]],
            ['<ruby>ا<rt>ب</rt></ruby>', [null]],
        ];
        for (const [html, expected] of cases)
            assert.deepEqual(await gaps(html), expected, html);
        await page.close();
    });

    test('text in an embedded frame and in an editable area is processed and restored', async () => {
        const page = await openHtml(`<div id="ed" contenteditable>${SENTENCE}</div>`);
        await page.evaluate(async (src, text) => {
            const frame = document.createElement('iframe');
            const loaded = new Promise(r => { frame.onload = r; });
            frame.src = src;
            document.body.append(frame);
            await loaded;
            frame.contentDocument.body.innerHTML = `<p>${text}</p>`;
        }, `${origin}/regression-page.html?frame`, SENTENCE);
        const read = () => page.evaluate(() => [
            document.getElementById('ed').textContent,
            document.querySelector('iframe').contentDocument.body.textContent]);
        await runOn(page);
        const marked = new RegExp(`[${MARKS}]`);
        await page.waitForFunction(m => new RegExp(m).test(
            document.querySelector('iframe').contentDocument.body.textContent), {timeout: 15000}, `[${MARKS}]`);
        for (const text of await read()) assert.match(text, marked);
        await invokeOn(page, 'content_undo.js');
        assert.deepEqual(await read(), [SENTENCE, SENTENCE]);
        await page.close();
    });

    test('selected text in a text box is processed, and the page hears about it', async () => {
        const page = await openHtml(`<p>${SENTENCE}</p><textarea id="box">${SENTENCE}</textarea>`);
        await page.evaluate(() => {
            const box = document.getElementById('box');
            box.addEventListener('input', () => { box.dataset.heard = box.value; });
            box.focus();
            box.setSelectionRange(0, box.value.indexOf(' ')); // the first word only
        });
        await armRun(page);
        await invokeOn(page);
        await page.waitForFunction(() => document.getElementById('box').dataset.heard, {timeout: 15000});
        const {value, heard, outside} = await page.evaluate(() => {
            const box = document.getElementById('box');
            return {value: box.value, heard: box.dataset.heard, outside: document.querySelector('p').textContent};
        });
        assert.equal(heard, value);
        assert.match(value.split(' ')[0], new RegExp(`[${MARKS}]`));
        assert.equal(value.slice(value.indexOf(' ')), SENTENCE.slice(SENTENCE.indexOf(' ')), 'the rest is untouched');
        assert.equal(outside, SENTENCE);
        await invokeOn(page, 'content_undo.js');
        assert.equal(await page.evaluate(() => document.getElementById('box').value), SENTENCE);
        await page.close();
    });

    test('text inside web components is processed and restored, closed ones too', async () => {
        const page = await openHtml('<p id="out">يجلس الأطفال في المكتبة الكبيرة كل يوم</p><x-open></x-open><x-closed></x-closed>');
        await page.evaluate(text => {
            window.roots = ['open', 'closed'].map(mode => {
                const root = document.querySelector(`x-${mode}`).attachShadow({mode});
                root.innerHTML = `<p>${text}</p><input value="${text}">`;
                return root;
            });
        }, SENTENCE);
        const read = () => page.evaluate(() => window.roots.map(r => r.querySelector('p').textContent));
        const marked = new RegExp(`[${MARKS}]`);
        await runOn(page);
        for (const text of await read()) assert.match(text, marked);
        await invokeOn(page, 'content_undo.js');
        assert.deepEqual(await read(), [SENTENCE, SENTENCE]);

        // A selection inside the component stays inside it.
        await page.evaluate(() => {
            const p = window.roots[0].querySelector('p'), range = document.createRange();
            range.selectNodeContents(p);
            const selection = window.roots[0].getSelection();
            selection.removeAllRanges();
            selection.addRange(range);
        });
        await runOn(page);
        const [open, closed] = await read();
        assert.match(open, marked);
        assert.equal(closed, SENTENCE);
        assert.equal(await page.evaluate(() => document.getElementById('out').textContent), SENTENCE);

        // So does a selection in a text box in it, and Remove finds the box again.
        await page.evaluate(() => { getSelection().removeAllRanges(); window.roots[1].querySelector('input').select(); });
        await runOn(page);
        const box = () => page.evaluate(() => window.roots[1].querySelector('input').value);
        await page.waitForFunction(t => window.roots[1].querySelector('input').value !== t, {timeout: 10000}, SENTENCE);
        assert.match(await box(), marked);
        await page.evaluate(() => { window.roots[1].querySelector('input').blur(); getSelection().removeAllRanges(); });
        await invokeOn(page, 'content_undo.js');
        assert.equal(await box(), SENTENCE);
        await page.close();
    });

    test('a word with one mark gets the others, and running again changes nothing', async () => {
        const page = await openHtml('<p><a href="#">رسمياً</a></p>');
        await runOn(page);
        const once = await bodyText(page);
        const count = t => (t.match(new RegExp(`[${MARKS}]`, 'g')) || []).length;
        assert.ok(count(once) > count('رسمياً'), once);
        await runOn(page);
        assert.equal(await bodyText(page), once);
        await invokeOn(page, 'content_undo.js');
        assert.equal(await bodyText(page), 'رسمياً');
        await page.close();
    });

    test('text the page changes during a run is never overwritten', async () => {
        const page = await openHtml(`<p>${SENTENCE}</p>`.repeat(400));
        await page.evaluate(() => {
            // Edit the last paragraph as soon as the run begins, and drop another.
            new MutationObserver((_, observer) => {
                observer.disconnect();
                const all = document.querySelectorAll('p');
                all[399].textContent = 'edited';
                all[398].remove();
            }).observe(document.documentElement, {attributes: true, attributeFilter: ['data-tashkeel-busy']});
        });
        await runOn(page);
        const {last, first, count} = await page.evaluate(() => {
            const all = [...document.querySelectorAll('p')].map(p => p.textContent);
            return {last: all.at(-1), first: all[0], count: all.length};
        });
        assert.equal(last, 'edited');
        assert.equal(count, 399);
        assert.match(first, new RegExp(`[${MARKS}]`));
        await page.close();
    });

    test('a page in another language is left alone, unless its text is selected', async () => {
        const page = await openHtml('<p>پدر و مادر چند روز پیش به خانه آمدند و گفتند که این کتاب بزرگ است و همه باید پول بدهند</p>');
        await invokeOn(page);
        await page.waitForFunction(() => /Persian/.test(document.getElementById('__tashkeel-toast')?.textContent), {timeout: 10000});
        assert.equal(await page.evaluate(() => document.querySelector('p').textContent), 'پدر و مادر چند روز پیش به خانه آمدند و گفتند که این کتاب بزرگ است و همه باید پول بدهند');
        await selectAll(page);
        await runOn(page);
        assert.match(await page.evaluate(() => document.querySelector('p').textContent), new RegExp(`[${MARKS}]`));
        await page.close();
    });

    test('where extensions cannot run, the paste page opens and says why', async () => {
        const tab = await browser.newPage();
        await tab.goto('chrome://version/');
        for (const [text, expected] of [['', ''], [SENTENCE, SENTENCE]]) {
            await tab.bringToFront();
            const opened = browser.waitForTarget(
                // the tab itself has the same URL, and no page yet
                t => t.type() === 'page' && t.url().includes('paste.html'), {timeout: 10000});
            await sw.evaluate(async (selected) => {
                const [active] = await chrome.tabs.query({active: true, lastFocusedWindow: true});
                await globalThis.__tashkeelInvoke(active, 'content.js', selected);
            }, text);
            const paste = await (await opened).page();
            await paste.waitForFunction(v => document.getElementById('input')?.value === v
                && !document.getElementById('notice').hidden, {timeout: 10000}, expected);
            // handed-over text is processed right away
            if (text) await paste.waitForFunction(m => new RegExp(m).test(document.getElementById('output').value),
                {timeout: 15000}, `[${MARKS}]`);
            await paste.close();
        }
        // Remove has nothing to undo there, so it opens nothing.
        await tab.bringToFront();
        await sw.evaluate(async () => {
            const [active] = await chrome.tabs.query({active: true, lastFocusedWindow: true});
            await globalThis.__tashkeelInvoke(active, 'content_undo.js');
        });
        assert.ok(!browser.targets().some(t => t.url().includes('paste.html')));
        await tab.close();
    });

    test('a model that fails to load reports an error, and the next use recovers', async () => {
        // Inference runs in ORT's proxy worker, so a load failure has to cross
        // worker, offscreen document and service worker; losing it on the way
        // would leave the page waiting forever.
        const model = join(extDir, 'model', 'catt_eo_int8.onnx');
        const page = await browser.newPage();
        /** Run the paste page once; resolves when it finishes, rejects if it hangs. */
        const run = async () => {
            await page.evaluate((text) => {
                document.getElementById('input').value = text;
                document.getElementById('run').click();
            }, 'ذهب الطالب');
            await page.waitForFunction(() => !document.getElementById('run').disabled, {timeout: 30000});
            return page.evaluate(() => ({
                status: document.getElementById('status').textContent,
                output: document.getElementById('output').value,
            }));
        };
        try {
            await page.goto(sw.url().replace('background.js', 'paste.html'));
            await closeHost();
            await rename(model, `${model}.away`);
            try {
                const failed = await run();
                assert.match(failed.status, /^Failed: /, 'the failure must be shown');
                assert.equal(failed.output, '');
            } finally {
                await rename(`${model}.away`, model);
            }
            const recovered = await run();
            assert.equal(recovered.status, '');
            assert.match(recovered.output, /[\u064B-\u0652]/, 'the failed load must not be remembered');
        } finally {
            await page.close();
        }
    });

    test('the paste page stays responsive while a long text is processed', async () => {
        // Regression: extension pages share one main thread, so inference on the
        // offscreen document's own thread froze the paste page for the whole run.
        // A 50 ms heartbeat on the page measures the longest stall.
        await sw.evaluate(() => globalThis.__tashkeelEnsureModel()); // model load is not what we time
        const page = await browser.newPage();
        try {
            await page.goto(sw.url().replace('background.js', 'paste.html'));
            const {totalMs, stallMs, output} = await page.evaluate(async (text) => {
                let last = performance.now(), stallMs = 0;
                const beat = () => {
                    const now = performance.now();
                    stallMs = Math.max(stallMs, now - last);
                    last = now;
                };
                const timer = setInterval(beat, 50);
                document.getElementById('input').value = text;
                const run = document.getElementById('run');
                const t0 = performance.now();
                run.click();
                while (run.disabled && performance.now() - t0 < 60000)
                    await new Promise(r => setTimeout(r, 50));
                beat();
                clearInterval(timer);
                return {totalMs: performance.now() - t0, stallMs, output: document.getElementById('output').value};
            }, 'ذهب الطالب إلى المدرسة صباحا. '.repeat(150));
            console.log(`# paste page: ${Math.round(totalMs)}ms run, longest stall ${Math.round(stallMs)}ms`);
            assert.match(output, /[\u064B-\u0652]/, 'the pasted text must be diacritized');
            assert.ok(totalMs > 500, `test setup: run too short to judge (${totalMs}ms)`);
            assert.ok(stallMs < totalMs / 3, `page froze for ${stallMs}ms of a ${totalMs}ms run`);
        } finally {
            await page.close();
        }
    });
});
