import {chunkSegments} from './text_encoding.mjs';

// The model runs in an offscreen document (offscreen.js): ONNX Runtime Web
// there gets wasm threads (cross-origin isolated extension page), which a
// service worker cannot, and is not torn down by service-worker idle
// termination mid-page. This worker only routes requests to it.

const OFFSCREEN_URL = 'offscreen.html';

// Lifecycle state of the model host, shared by every request:
//   creating  pending createDocument (callers wait for it, so nobody messages
//             a document whose listener is not registered yet)
//   closing   pending closeDocument after an idle request (callers wait for
//             it, then create a fresh document)
//   inflight  requests sent and not yet answered (an idle request that races
//             with one of them is ignored)
let creating = null;
let closing = null;
let inflight = 0;

/** @returns {Promise<boolean>} whether the offscreen document exists */
async function hasOffscreen() {
    // Defensive: chrome.runtime.getContexts exists from Chrome 116, the
    // manifest minimum. Without it, fall back to creating and treating
    // "already exists" as yes (see below).
    if (!chrome.runtime.getContexts) return false;
    const existing = await chrome.runtime.getContexts({
        contextTypes: ['OFFSCREEN_DOCUMENT'],
        documentUrls: [chrome.runtime.getURL(OFFSCREEN_URL)],
    });
    return existing.length > 0;
}

/** Create the offscreen document unless it exists (concurrent-call safe). */
async function ensureOffscreen() {
    if (closing) await closing;
    if (creating) { await creating; return; }
    if (await hasOffscreen()) return;
    if (!creating) {
        creating = chrome.offscreen.createDocument({
            url: OFFSCREEN_URL,
            reasons: ['WORKERS'],
            justification: 'Runs the on-device diacritization model with WebAssembly threads.',
        }).catch((e) => {
            // No getContexts, or a lost creation race: the document already existed.
            if (!/single offscreen document/i.test(String((e && e.message) || e))) throw e;
        }).finally(() => { creating = null; });
    }
    await creating;
}

/**
 * Send a request to the model host.
 * @param {object} msg
 * @returns {Promise<any>} the host's response (throws on {ok: false})
 */
async function askOffscreen(msg) {
    inflight++;
    try {
        for (let attempt = 0; ; attempt++) {
            await ensureOffscreen();
            let res;
            try {
                res = await chrome.runtime.sendMessage({target: 'offscreen', ...msg});
            } catch (e) {
                res = undefined; // e.g. "Receiving end does not exist"
            }
            if (res && res.ok) return res;
            if (res) throw new Error(res.error || 'model host error'); // it answered: a real error
            // No answer: the document exists but nothing in it listens (its
            // script failed, it was torn down, or another page holds the
            // offscreen slot). Replace it once, then give up.
            // Safe to close here even with other requests in flight: a BUSY
            // host still answers (sendMessage has no timeout and waits for
            // sendResponse), so we only get here for a host that cannot
            // answer anyone. Do not add a timeout-based "dead" check: a long
            // chunk on a slow machine would be misread as dead and killed.
            if (attempt >= 1) throw new Error('model host did not answer');
            modelPromise = null;
            closing = chrome.offscreen.closeDocument()
                .catch(() => { /* already gone */ })
                .finally(() => { closing = null; });
        }
    } finally {
        inflight--;
    }
}

// Lazy + memoized: the service worker wakes for plenty of model-free work
// (Remove tashkeel, opening the paste page, frame probes) and must not pay
// for the model host for those. The add-tashkeel call sites prefetch so the
// model loads while the content script collects text.
let modelPromise = null;
function getModel() {
    if (!modelPromise) {
        const attempt = askOffscreen({type: 'load'}).then(res => {
            console.log('Tashkeel: model ready on', res.backend);
            globalThis.__tashkeelBackend = res.backend; // observability (e2e tests)
            return res.backend;
        });
        modelPromise = attempt;
        // a transient load failure must not poison every later request
        attempt.catch(() => {
            if (modelPromise === attempt) modelPromise = null;
        });
        // observability (e2e tests)
        globalThis.__tashkeelModelReady = attempt.then(() => true, () => false);
    }
    return modelPromise;
}
// observability (e2e tests): force the lazy load and await readiness
globalThis.__tashkeelEnsureModel = () => getModel().then(() => true, () => false);

// The host asks to be closed after a few idle minutes, releasing its memory.
// Ignored while any request is in flight: the host's idle timer and a new
// click can race, and closing then would drop that request.
chrome.runtime.onMessage.addListener((msg) => {
    if (!msg || msg.target !== 'background' || msg.type !== 'offscreen-idle') return;
    if (inflight > 0 || creating || closing) return;
    modelPromise = null;
    closing = chrome.offscreen.closeDocument()
        .catch(() => { /* already gone */ })
        .finally(() => { closing = null; });
});

// Probe every frame for a live selection (in the DOM or inside a focused
// input/textarea), then inject `file` into exactly the frames that have
// one — or into the top frame alone (whole-page mode) when none does.
// The entry files self-select their behavior from the frame's state.
async function invoke(tab, file, selectionText = '') {
    if (!tab || tab.id === undefined) return;
    if (file === 'content.js')
        getModel(); // prefetch: load overlaps with text collection
    try {
        const probes = await chrome.scripting.executeScript({
            target: {tabId: tab.id, allFrames: true},
            // NOTE: executeScript serializes this function, so it cannot
            // import. It must mirror the "usable selection" definition in
            // content_runtime.mjs (scopedTextNodes + activeEditable) — if
            // either changes, change both, or the router will inject
            // content.js into frames whose entry point then does nothing.
            func: () => {
                // Chrome's PDF viewer: the text is out of reach
                if (document.contentType === 'application/pdf') return 'blocked';
                const shadowOf = el => el.shadowRoot
                    || (el instanceof HTMLElement && chrome.dom && chrome.dom.openOrClosedShadowRoot(el)) || null;
                let s = window.getSelection();
                while (s && s.rangeCount > 0 && s.anchorNode) {
                    if (!s.getRangeAt(0).collapsed) return true;
                    const host = [s.anchorNode, s.anchorNode.childNodes[s.anchorOffset]]
                        .find(n => n && n.nodeType === 1 && shadowOf(n));
                    const inner = host && shadowOf(host).getSelection && shadowOf(host).getSelection();
                    if (!inner || !shadowOf(host).contains(inner.anchorNode)) break;
                    s = inner;
                }
                let el = document.activeElement;
                for (let r; el && (r = shadowOf(el)) && r.activeElement;) el = r.activeElement;
                if (el && (el.tagName === 'TEXTAREA' || el.tagName === 'INPUT')) {
                    try {
                        return el.selectionStart != null && el.selectionStart !== el.selectionEnd;
                    } catch (e) { /* unsupported input type */ }
                }
                return false;
            },
        });
        if (probes.some(p => p && p.frameId === 0 && p.result === 'blocked')) {
            if (file === 'content.js') openPastePage(selectionText, true);
            return;
        }
        const frameIds = probes.filter(p => p && p.result === true).map(p => p.frameId);
        const target = frameIds.length > 0
            ? {tabId: tab.id, frameIds}
            // no selection anywhere: whole-page mode in every reachable frame,
            // matching the explicit whole-page menu (and letting no-selection
            // Remove tashkeel restore iframe work)
            : {tabId: tab.id, allFrames: true};
        if (file === 'content.js') {
            // Probe and injection are two round trips; the selection can
            // collapse in between (page script, stray click). Tell the entry
            // point whether this was a selection request, so it reports the
            // lost selection instead of silently rewriting the whole frame.
            // Written unconditionally (not only when true) so a value left
            // behind by an earlier run can never be read as current.
            await chrome.scripting.executeScript({
                target,
                func: (selectionOnly) => { window.__tashkeelSelectionOnly = selectionOnly; },
                args: [frameIds.length > 0],
            });
        }
        await chrome.scripting.executeScript({target, files: [file]});
    } catch (e) {
        console.warn('Tashkeel: cannot run on this page', e);
        if (file === 'content.js' && isBlocked(e)) openPastePage(selectionText, true);
    }
}

/** Whether Chrome refused because extensions may not touch the page at all. */
function isBlocked(e) {
    return /cannot access|cannot be scripted|error page/i.test(String(e && e.message));
}

let pasteText = ''; // text waiting for the paste page that is about to open
/**
 * Open the paste page, where any text can be processed.
 * @param {string} [text]      put in the box and processed right away
 * @param {boolean} [blocked]  explain that the current page is out of reach
 */
function openPastePage(text = '', blocked = false) {
    pasteText = text;
    chrome.tabs.create({url: chrome.runtime.getURL('paste.html') + (blocked ? '#blocked' : '')});
}
// Handed over in a message, not in the URL, which would end up in the history.
chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (!msg || !(msg.target === 'background' && msg.type === 'paste-text')) return false;
    sendResponse(pasteText);
    pasteText = '';
    return false;
});

chrome.action.onClicked.addListener(tab => invoke(tab, 'content.js'));

// observability (e2e tests): drive the real routing rather than a copy
globalThis.__tashkeelInvoke = invoke;
globalThis.__tashkeelInvokeWholePage = (tab) => invokeWholePage(tab);

chrome.runtime.onInstalled.addListener(() => {
    chrome.contextMenus.removeAll(() => {
        // English-first labels: the audience is Arabic learners.
        chrome.contextMenus.create({
            id: 'tashkeel-selection',
            title: 'Add tashkeel (أضف تشكيل)',
            contexts: ['selection'],
        });
        chrome.contextMenus.create({
            id: 'tashkeel-page',
            title: 'Add tashkeel to the whole page',
            contexts: ['page'],
        });
        chrome.contextMenus.create({
            id: 'tashkeel-remove',
            title: 'Remove tashkeel (أزل تشكيل)',
            contexts: ['selection', 'page'],
        });
        chrome.contextMenus.create({
            id: 'tashkeel-paste-page',
            title: 'Open paste page (works in Google Docs etc.)',
            contexts: ['action'],
        });
        chrome.contextMenus.create({
            id: 'tashkeel-rate',
            title: '★ Rate Tashkeel on the Web Store',
            contexts: ['action'],
        });
    });
});

// The published listing's reviews tab. Hardcoded to the real store id/slug so
// the link works from every build (an unpacked dev copy gets a different
// chrome.runtime.id, which would 404).
const REVIEW_URL = 'https://chromewebstore.google.com/detail/tashkeel/nfhaaolfpbcpnbelginmniofbepfefbl/reviews';

// Explicit whole-page request: no selection probe — a stray surviving
// selection anywhere in the tab must not narrow the scope the user asked for.
async function invokeWholePage(tab) {
    if (!tab || tab.id === undefined) return;
    getModel(); // prefetch
    try {
        const [{result: type}] = await chrome.scripting.executeScript({
            target: {tabId: tab.id},
            func: () => document.contentType,
        });
        if (type === 'application/pdf') {
            openPastePage('', true);
            return;
        }
        await chrome.scripting.executeScript({
            target: {tabId: tab.id, allFrames: true},
            files: ['content_page.js'],
        });
    } catch (e) {
        console.warn('Tashkeel: cannot run on this page', e);
        if (isBlocked(e)) openPastePage('', true);
    }
}

chrome.contextMenus.onClicked.addListener((info, tab) => {
    if (info.menuItemId === 'tashkeel-remove')
        invoke(tab, 'content_undo.js');
    else if (info.menuItemId === 'tashkeel-page')
        invokeWholePage(tab);
    else if (info.menuItemId === 'tashkeel-paste-page')
        openPastePage();
    else if (info.menuItemId === 'tashkeel-rate')
        chrome.tabs.create({url: REVIEW_URL});
    else
        invoke(tab, 'content.js', info.selectionText);
});

chrome.commands.onCommand.addListener(async (command, tab) => {
    if (command !== 'add-tashkeel') return;
    // the tab argument only exists on newer Chrome; fall back to a query
    if (!tab)
        [tab] = await chrome.tabs.query({active: true, currentWindow: true});
    invoke(tab, 'content.js');
});

function post(port, message) {
    try {
        port.postMessage(message);
        return true;
    } catch (e) {
        return false; // port gone (tab navigated or closed) — stop quietly
    }
}

async function handleRequest(port, segments) {
    // Count the whole page as in flight, not just each chunk's round trip,
    // so an idle-close request arriving between two chunks cannot close the
    // host and force a model reload mid-page.
    inflight++;
    try {
        await handleRequestInner(port, segments);
    } finally {
        inflight--;
    }
}

/** @param {chrome.runtime.Port} port @param {{id: number, text: string, gap?: string|null}[]} segments */
async function handleRequestInner(port, segments) {
    try {
        await getModel();
    } catch (e) {
        console.error('Tashkeel: model failed to load', e);
        post(port, {type: 'fatal', reason: 'model failed to load'});
        return;
    }

    // Each chunk is one round trip to the model host; results stream back
    // to the page per chunk, so the first marks appear before the page ends.
    try {
        for (const chunk of chunkSegments(segments)) {
            const {results} = await askOffscreen({type: 'diacritize', texts: chunk.map(s => s.text), gaps: chunk.map(s => s.gap ?? null)});
            for (let j = 0; j < chunk.length; j++) {
                if (!post(port, {type: 'result', id: chunk[j].id, text: results[j]}))
                    return;
            }
        }
        post(port, {type: 'done'});
    } catch (e) {
        console.error('Tashkeel: diacritization failed', e);
        post(port, {type: 'fatal', reason: String((e && e.message) || e)});
    }
}

chrome.runtime.onConnect.addListener((port) => {
    if (port.name !== 'tashkeel') return;
    port.onMessage.addListener((msg) => {
        if (msg && msg.type === 'diacritize' && Array.isArray(msg.segments))
            handleRequest(port, msg.segments);
    });
});
