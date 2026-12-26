# Tashkeel — Arabic Diacritizer (standalone Chrome extension)

A self-contained MV3 Chrome extension that adds Arabic diacritics (tashkeel) on-device
using the **Shakkala** model (v3) converted to TensorFlow.js. No network calls — the
model, dictionaries, and tfjs runtime are all bundled.

## Load it
1. Chrome → `chrome://extensions`
2. Toggle **Developer mode** (top right)
3. **Load unpacked** → select this `extension/` folder
4. Pin the extension; click its icon.

## Use it (same UX as the Hebrew "Nekudot" extension)
- **Click the toolbar icon** — diacritizes in place:
  - if you have text selected, only the selection;
  - otherwise the whole page.
- **Right-click** → **Add tashkeel (selection)** or **Add tashkeel to the whole page**.
- Editable fields (`input`/`textarea`) with a selection are spliced in place; page text
  nodes are rewritten directly. Text that already has tashkeel is skipped.

There is **no popup / copy-paste window** — clicking just converts the text.

## How it works
- `lib/tf-*.min.js` — TensorFlow.js (core + cpu + webgl + layers), loaded locally (CSP-safe).
- `models/shakkala/` — `model.json` + weight shards, plus `input_vocab.json`,
  `output_classes.json`, and the Shakkala MIT license.
- `shakkala.js` — vocab lookup → pad to 315 → `model.predict` → argmax → reconstruct.
  Long text is split on whitespace into <315-char chunks. Backend: WebGL, CPU fallback.
- `background.js` — service worker: routes the toolbar click / context menu, injects
  `content.js`, and relays collected Arabic segments to the model.
- `offscreen.html/js` — hosts the model (service workers can't use WebGL). **The model is
  loaded and warmed up once** when the offscreen document is created (on install, on
  browser startup, and on first use), then kept resident so every later click is fast.
- `content.js` — collects Arabic text nodes in scope (selection or whole frame), sends
  them for diacritization, and writes the results back into the DOM.

## Model contract
See `../CONTRACT.md` for the exact vocab, 28 output classes, MAX_LENGTH=315, padding,
and reconstruction algorithm.

## Testing status
- The model and the reconstruction logic in `shakkala.js` are verified in Node to match
  the original Shakkala Keras model byte-for-byte on sample MSA sentences
  (`../test_extension_logic.mjs`, `../verify.mjs`).
- The browser integration (popup UI, context menu, offscreen, WebGL) has NOT been run in
  a real Chrome instance from this build environment — load it unpacked to smoke-test.

## License
Shakkala model + dictionaries: MIT — see `LICENSE-Shakkala.md`. TensorFlow.js: Apache-2.0.
