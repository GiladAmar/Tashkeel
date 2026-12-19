# Tashkeel

A Chrome extension that adds Arabic diacritics (tashkeel / harakat) to text on
any web page, in one click. Highlight Arabic text and click the icon — or click
with nothing selected to vocalise the whole page. Everything runs on your device
with ONNX Runtime Web (WebAssembly); no server, no account, works offline.

This is the Arabic sibling of Nekudot (Hebrew niqqud). It shares the same
in-browser pipeline — selection/whole-page/editable-field/paste-page modes,
incremental re-runs, one-click undo — with the language core swapped for Arabic.

## The model

Diacritization uses **CATT** (Character-based Arabic Tashkeel Transformer,
https://github.com/abjadai/catt, Apache-2.0): a character-level transformer
encoder, rebuilt from its ONNX release as a fused graph with int8 weights
(`model/catt_eo_int8.onnx`, ~19 MB; `scripts/build_onnx_model.py`). It runs on
ONNX Runtime Web's WebAssembly engine in an offscreen document, with wasm
threads (`offscreen.js`). See `docs/CATT_MODEL.md` for the model's I/O
contract, and `THIRD_PARTY_LICENSES.md` / `model/LICENSE-CATT.txt` for
licensing.

Versions up to 1.1 used Shakkala. CATT gets about half as many words wrong
(`eval/README.md`), and in this runtime it is also faster: a page that took
Shakkala ~37 s takes ~4 s (`dev/bench/README.md`).

### Benchmarks

- `npm run eval` — accuracy of the shipped model on three test sets.
- `npm run bench` — speed, memory and accuracy of each candidate model and
  runtime in real Chromium (setup in `dev/bench/README.md`).

## Local setup

Install the requirements:

`npm i`

Build the extension:

`npm run build`

Then load the `dist/` folder as an unpacked extension:
https://webkul.com/blog/how-to-install-the-unpacked-extension-in-chrome/

## Tests

- `npm test` — unit tests (encoding, the real model, quantizer, manifest, jsdom real-page pipeline).
- `npm run fixtures` — download live Arabic news homepages as optional real-page fixtures.
- `npm run test:e2e` — end-to-end tests in headless Chrome with the built extension.
- `npm run eval` — accuracy benchmark (word/diacritic error rates) for the shipped model and candidate replacements; see `eval/README.md`.
