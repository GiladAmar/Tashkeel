// Injected on click / context-menu. Diacritizes in place: the current
// selection if there is one, otherwise the whole frame. Segments are sent to
// the background over a Port and each result is applied to its node AS IT
// ARRIVES (progressive), matching the Hebrew "Nekudot" app. Applied edits are
// recorded so a fatal error / service-worker death rolls them back.
(function () {
  if (window.__tashkeelBusy) return;
  if (!document.body) return; // frame with no body (e.g. bare <frameset>)
  window.__tashkeelBusy = true;
  const wholePage = window.__tashkeelWholePage === true;
  delete window.__tashkeelWholePage;

  const SKIP = new Set(['SCRIPT', 'STYLE', 'NOSCRIPT', 'TEXTAREA', 'INPUT', 'CODE']);
  const AR_LETTER = /[ء-يٮ-ۓٱ]/;
  const hasArabic = (s) => AR_LETTER.test(s);
  function isMostlyDiacritized(s) {
    const marks = (s.match(/[ً-ْٰ]/g) || []).length;
    const letters = (s.match(/[ء-يٱ]/g) || []).length;
    return letters > 0 && marks / letters > 0.2;
  }

  let toastEl = null;
  function toast(text, sticky) {
    if (window !== window.top) return; // one toast, from the top frame
    if (!toastEl) {
      toastEl = document.createElement('div');
      toastEl.dir = 'rtl';
      toastEl.style.cssText = 'position:fixed;z-index:2147483647;left:50%;top:14px;transform:translateX(-50%);background:#222;color:#fff;padding:8px 16px;border-radius:6px;font:14px system-ui,sans-serif;box-shadow:0 2px 10px rgba(0,0,0,.3);max-width:80vw';
      document.body.appendChild(toastEl);
    }
    toastEl.textContent = text;
    if (!sticky) { const el = toastEl; toastEl = null; setTimeout(() => el.remove(), 4000); }
  }

  // Build {segments, pending}. pending: id -> { apply(text) -> rollback | null }.
  function collect() {
    const segments = [];
    const pending = new Map();
    let id = 0;

    // 1) selection inside an <input>/<textarea>
    const el = document.activeElement;
    if (!wholePage && el && (el.tagName === 'TEXTAREA' || el.tagName === 'INPUT')) {
      try {
        const s = el.selectionStart, e = el.selectionEnd;
        if (s != null && s !== e) {
          const value = el.value, middle = value.slice(s, e);
          if (hasArabic(middle) && !isMostlyDiacritized(middle)) {
            const myId = id++;
            segments.push({ id: myId, text: middle });
            pending.set(myId, {
              apply(text) {
                if (el.value !== value) return null;
                el.value = value.slice(0, s) + text + value.slice(e);
                try { el.setSelectionRange(s, s + text.length); } catch (_) {}
                el.dispatchEvent(new Event('input', { bubbles: true }));
                return () => { el.value = value; };
              },
            });
          }
          return { segments, pending, scope: 'editable' };
        }
      } catch (_) { /* unsupported input type */ }
    }

    // 2) DOM text nodes: selection range, or whole frame
    const sel = window.getSelection();
    const hasSelection = sel && sel.rangeCount > 0 && !sel.getRangeAt(0).collapsed;
    const range = (!wholePage && hasSelection) ? sel.getRangeAt(0) : null;
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT, {
      acceptNode(node) {
        const p = node.parentNode;
        if (!p || SKIP.has(p.nodeName)) return NodeFilter.FILTER_REJECT;
        const v = node.nodeValue;
        if (!v || !hasArabic(v) || isMostlyDiacritized(v)) return NodeFilter.FILTER_REJECT;
        if (range && !range.intersectsNode(node)) return NodeFilter.FILTER_REJECT;
        return NodeFilter.FILTER_ACCEPT;
      },
    });
    let n;
    while ((n = walker.nextNode())) {
      const node = n, original = n.nodeValue, myId = id++;
      segments.push({ id: myId, text: original });
      pending.set(myId, {
        apply(text) {
          if (node.nodeValue !== original) return null;
          node.nodeValue = text;
          return () => { node.nodeValue = original; };
        },
      });
    }
    return { segments, pending, scope: range ? 'selection' : 'page' };
  }

  const { segments, pending, scope } = collect();
  if (segments.length === 0) {
    if (scope !== 'page' || window === window.top) {
      toast('Tashkeel: no undiacritized Arabic text found');
    }
    window.__tashkeelBusy = false;
    return;
  }

  // Stream results over a port, applying each as it arrives.
  const rollbacks = [];
  let done = false, applied = 0;
  if (window === window.top) toast('Tashkeel: adding tashkeel…', true);

  const port = chrome.runtime.connect({ name: 'tashkeel' });

  function finish() { window.__tashkeelBusy = false; }
  function rollbackAll() { for (let i = rollbacks.length - 1; i >= 0; i--) try { rollbacks[i](); } catch (_) {} }

  port.onMessage.addListener((msg) => {
    if (!msg) return;
    if (msg.type === 'result') {
      const entry = pending.get(msg.id);
      if (entry) {
        const rb = entry.apply(msg.text);
        if (rb) { rollbacks.push(rb); applied++; }
        pending.delete(msg.id);
      }
    } else if (msg.type === 'done') {
      done = true;
      if (window === window.top) toast('Tashkeel: done (' + applied + ' text blocks)');
      try { port.disconnect(); } catch (_) {}
      finish();
    } else if (msg.type === 'fatal') {
      done = true;
      rollbackAll();
      toast('Tashkeel error: ' + (msg.reason || 'unknown'));
      try { port.disconnect(); } catch (_) {}
      finish();
    }
  });

  // Service-worker death (crash/reload/OOM) closes the port with no 'done'.
  port.onDisconnect.addListener(() => {
    if (done) return;
    rollbackAll();
    toast('Tashkeel: interrupted — try again');
    finish();
  });

  port.postMessage({ type: 'diacritize', segments });
})();
