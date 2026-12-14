// Runs inside the offscreen document. Receives a batch of texts, returns
// the diacritized versions (aligned by index).

// Warm up immediately when this document is created, so the model (backend +
// 10MB weights + kernel compile) is loaded and hot before the first request.
ShakkalaModel.load((s) => console.log('Tashkeel:', s)).catch((e) => console.warn('Tashkeel warmup failed', e));
chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (!msg || msg.target !== 'offscreen' || msg.type !== 'diacritizeBatch') return;
  ShakkalaModel.diacritizeBatch(msg.texts)
    .then((results) => sendResponse({ ok: true, results }))
    .catch((e) => sendResponse({ ok: false, error: String(e && e.message || e) }));
  return true; // async response
});
