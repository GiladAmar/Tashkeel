// Service worker: click/context-menu -> inject the in-place diacritizer, then
// STREAM diacritized segments back to the page over a Port (same behaviour as
// the Hebrew "Nekudot" app). The model runs in an offscreen document (service
// workers can't use WebGL); the SW fetches each chunk from it and streams the
// per-segment results to the content script as they arrive.

const OFFSCREEN_PATH = 'offscreen.html';
const CHARS_PER_CHUNK = 4000; // group segments into ~this many chars per model round-trip

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.removeAll(() => {
    chrome.contextMenus.create({
      id: 'tashkeel-selection', title: 'Add tashkeel (selection)', contexts: ['selection'],
    });
    chrome.contextMenus.create({
      id: 'tashkeel-page', title: 'Add tashkeel to the whole page', contexts: ['page'],
    });
  });
  ensureOffscreen(); // start loading + warming the model right away
});

// Warm the model once whenever the service worker (re)starts.
chrome.runtime.onStartup.addListener(() => { ensureOffscreen(); });

let creating = null;
async function ensureOffscreen() {
  if (chrome.offscreen.hasDocument && await chrome.offscreen.hasDocument()) return;
  if (creating) { await creating; return; }
  creating = chrome.offscreen.createDocument({
    url: OFFSCREEN_PATH,
    reasons: ['WORKERS'],
    justification: 'Run the TensorFlow.js diacritization model (needs WebGL/DOM).',
  }).catch((e) => { if (!String(e).includes('single offscreen')) throw e; })
    .finally(() => { creating = null; });
  await creating;
}

// Ask the offscreen model to diacritize a batch of texts (aligned by index).
async function diacritizeChunk(texts) {
  await ensureOffscreen();
  const resp = await chrome.runtime.sendMessage({
    target: 'offscreen', type: 'diacritizeBatch', texts,
  });
  if (!resp || !resp.ok) throw new Error(resp && resp.error || 'no response from model');
  return resp.results;
}

// Group segments into ~CHARS_PER_CHUNK-char chunks, never splitting a segment.
function chunkSegments(segments, charsPerChunk = CHARS_PER_CHUNK) {
  const chunks = [];
  let chunk = [], chars = 0;
  for (const seg of segments) {
    if (chunk.length > 0 && chars + seg.text.length > charsPerChunk) {
      chunks.push(chunk); chunk = []; chars = 0;
    }
    chunk.push(seg); chars += seg.text.length;
  }
  if (chunk.length > 0) chunks.push(chunk);
  return chunks;
}

function post(port, message) {
  try { port.postMessage(message); return true; }
  catch (e) { return false; } // port gone (tab navigated/closed) — stop quietly
}

async function handleRequest(port, segments) {
  try {
    for (const chunk of chunkSegments(segments)) {
      const results = await diacritizeChunk(chunk.map((s) => s.text));
      for (let j = 0; j < chunk.length; j++) {
        if (!post(port, { type: 'result', id: chunk[j].id, text: results[j] })) return;
      }
      await new Promise((r) => setTimeout(r, 0)); // yield between chunks
    }
    post(port, { type: 'done' });
  } catch (e) {
    console.error('Tashkeel: diacritization failed', e);
    post(port, { type: 'fatal', reason: String((e && e.message) || e) });
  }
}

chrome.runtime.onConnect.addListener((port) => {
  if (port.name !== 'tashkeel') return;
  port.onMessage.addListener((msg) => {
    if (msg && msg.type === 'diacritize' && Array.isArray(msg.segments))
      handleRequest(port, msg.segments);
  });
});

// Inject the in-place diacritizer. `wholePage` forces whole-page scope.
async function invoke(tab, wholePage) {
  if (!tab || tab.id === undefined) return;
  ensureOffscreen(); // prefetch: model load overlaps with text collection
  try {
    await chrome.scripting.executeScript({
      target: { tabId: tab.id, allFrames: true },
      func: (wp) => { window.__tashkeelWholePage = !!wp; },
      args: [!!wholePage],
    });
    await chrome.scripting.executeScript({
      target: { tabId: tab.id, allFrames: true },
      files: ['content.js'],
    });
  } catch (e) {
    console.warn('Tashkeel: cannot run on this page', e);
  }
}

chrome.action.onClicked.addListener((tab) => invoke(tab, false));
chrome.contextMenus.onClicked.addListener((info, tab) => {
  invoke(tab, info.menuItemId === 'tashkeel-page');
});
