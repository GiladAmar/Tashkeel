/*
 * Shakkala Arabic diacritizer — inference core (mirrors the repo's
 * text_encoding.mjs). Depends on a global `tf` (tfjs-core + a backend +
 * tfjs-layers) already loaded. Exposes global `ShakkalaModel`.
 *
 * Model + dictionaries: Shakkala (MIT, (c) 2017 Shakkala Project / Ahmad Barqawi).
 * See models/shakkala/LICENSE-Shakkala.md and ../CONTRACT.md.
 */
(function () {
  const MODEL_LEN = 315;                  // model timesteps
  const MAX_INPUT = MODEL_LEN - 1;        // contract: len(input) < 315
  const ROWS_PER_PREDICT = 32;            // windows packed per model.predict
  const BASE = 'models/shakkala/';

  const ARABIC_LETTER_RE = /[ء-يٱ]/;       // harakat only attach to these
  const TASHKEEL_RE = /[ً-ْ]/g;            // U+064B..U+0652 (strip before re-predict)

  let model = null;
  let inVocab = null;                     // { char: id }
  let UNK = 1;
  let DIACRITIC = null;                   // [28] class id -> string ('' for none)
  let ready = null;

  async function fetchJSON(name) {
    const r = await fetch(chrome.runtime.getURL(BASE + name));
    if (!r.ok) throw new Error('failed to fetch ' + name + ': ' + r.status);
    return r.json();
  }

  async function load(onStatus) {
    if (ready) return ready;
    ready = (async () => {
      onStatus && onStatus('loading dictionaries...');
      const [iv, oc] = await Promise.all([
        fetchJSON('input_vocab.json'),
        fetchJSON('output_classes.json'),
      ]);
      inVocab = iv;
      UNK = iv['<UNK>'] != null ? iv['<UNK>'] : 1;
      // Build the class->diacritic table. Structural tokens and the tatweel
      // "no diacritic" classes (4, 8) map to '' so nothing is appended.
      DIACRITIC = new Array(28).fill('');
      for (let i = 0; i < 28; i++) {
        const s = oc[String(i)];
        DIACRITIC[i] = (!s || s === '<PAD>' || s === '<UNK>' || s === '<GO>' ||
                        s === '<EOS>' || s === 'ـ') ? '' : s;
      }

      onStatus && onStatus('starting tfjs backend...');
      try { await tf.setBackend('webgl'); await tf.ready(); }
      catch (e) { await tf.setBackend('cpu'); await tf.ready(); }

      onStatus && onStatus('loading model (~10 MB)...');
      model = await tf.loadLayersModel(chrome.runtime.getURL(BASE + 'model.json'));

      onStatus && onStatus('warming up...');
      await predictRows(['ا']); // compile kernels/shaders now
      onStatus && onStatus('ready (' + tf.getBackend() + ')');
      return true;
    })();
    return ready;
  }

  function removeTashkeel(text) { return text.replace(TASHKEEL_RE, ''); }

  // Split into windows of at most MAX_INPUT code points, breaking after the
  // last space that fits. Concatenating the windows reproduces the input.
  function splitWindows(text) {
    const chars = Array.from(text);
    if (chars.length === 0) return [];
    if (chars.length <= MAX_INPUT) return [text];
    const windows = [];
    let start = 0;
    while (start < chars.length) {
      let end = Math.min(start + MAX_INPUT, chars.length);
      if (end < chars.length) {
        let brk = end;
        while (brk > start && chars[brk - 1] !== ' ') brk--;
        if (brk > start) end = brk;
      }
      windows.push(chars.slice(start, end).join(''));
      start = end;
    }
    return windows;
  }

  // Run one batch (<= ROWS_PER_PREDICT) of windows and reconstruct each string.
  function predictRows(windows) {
    return tf.tidy(() => {
      const batch = windows.length;
      const charArrs = windows.map((w) => Array.from(w));
      const data = new Float32Array(batch * MODEL_LEN); // 0 == <PAD>
      for (let b = 0; b < batch; b++) {
        const chars = charArrs[b];
        for (let i = 0; i < chars.length; i++) {
          const id = inVocab[chars[i]];
          data[b * MODEL_LEN + i] = id === undefined ? UNK : id;
        }
      }
      const input = tf.tensor2d(data, [batch, MODEL_LEN], 'float32');
      const logits = model.predict(input);         // [batch, 315, 28]
      const cls = tf.argMax(logits, -1).dataSync(); // [batch*315]
      const results = new Array(batch);
      for (let b = 0; b < batch; b++) {
        const chars = charArrs[b];
        let out = '';
        for (let i = 0; i < chars.length; i++) {
          const ch = chars[i];
          out += ARABIC_LETTER_RE.test(ch) ? ch + DIACRITIC[cls[b * MODEL_LEN + i]] : ch;
        }
        results[b] = out;
      }
      return results;
    });
  }

  // Diacritize an array of texts, aligned to input. Existing tashkeel is
  // stripped first; all windows across all texts are batched for throughput.
  async function diacritizeBatch(texts, onStatus) {
    await load(onStatus);
    const perText = texts.map(() => []);
    const windows = [], owner = [];
    texts.forEach((text, ti) => {
      for (const w of splitWindows(removeTashkeel(text))) { windows.push(w); owner.push(ti); }
    });
    for (let i = 0; i < windows.length; i += ROWS_PER_PREDICT) {
      const res = predictRows(windows.slice(i, i + ROWS_PER_PREDICT));
      for (let j = 0; j < res.length; j++) perText[owner[i + j]].push(res[j]);
      await new Promise((r) => setTimeout(r, 0)); // yield between predicts
    }
    return texts.map((_, ti) => perText[ti].join(''));
  }

  async function diacritize(text, onStatus) {
    return (await diacritizeBatch([text], onStatus))[0];
  }

  self.ShakkalaModel = { load, diacritize, diacritizeBatch, MODEL_LEN, MAX_INPUT };
})();
