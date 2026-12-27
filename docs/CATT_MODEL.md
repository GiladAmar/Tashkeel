# CATT encoder-only in the browser: I/O contract

The extension's diacritizer is **CATT encoder-only** (`best_eo_mlm_ns_epoch_193`)
from https://github.com/abjadai/catt (Apache-2.0, arXiv:2407.03236). It replaced
Shakkala in version 1.2 because it gets about half as many words wrong; see
`eval/README.md` for the numbers.

## Files (`model/`)

| file | what |
|---|---|
| `catt_eo_int8.onnx` | the model, ~19 MB: fused ONNX graph (opset 17 + `com.microsoft`), MatMul weights dynamically quantized to int8 |
| `LICENSE-CATT.txt` | Apache 2.0 |

Built by `scripts/build_onnx_model.py` from CATT's released ONNX (download
instructions in the script). The build is deterministic: rebuilding gives a
byte-identical file.

## Graph

```
ids int32 [B, T]  (0 = <PAD>)
  -> tok_emb (41 x 512) + sinusoidal positions (computed in-graph for T)
  -> 6 x post-norm encoder layer:
       qkv = x · Wqkv (one packed int8 MatMul) -> split
       x = LayerNorm(x + Wo · MultiHeadAttention(q, k, v; 16 heads,
                        key-padding mask from ids, fill -10000))
       x = LayerNorm(x + W2 · relu(W1 x + b1) + b2)      (eps 1e-12)
  -> Linear 512 -> 18 -> ArgMax
classes int32 [B, T]  (also output: logits [B, T, 18], unused at runtime)
```

The released export spells attention and LayerNorm out as dozens of small ops
and takes a `[B,1,T,T]` bool mask built by the caller. The rebuilt graph
computes the same function with fused kernels; the build script refuses to
write output unless (1) a NumPy forward pass using the named weights matches
the released model and (2) the fused fp32 graph matches that NumPy pass (max
|logit diff| ~1e-5, identical argmax). On 4 wasm threads it is ~30% faster
than the released graph (`dev/bench/README.md`); single-threaded it is the same.

Dynamic int8 quantization picks one activation scale per MatMul input, i.e.
per batch, so a text's marks can differ slightly depending on what else is in
its batch. On the full test sets this does not move the totals: each sentence
alone and five random page-like batchings give 13.7% (learner; range
13.2–14.1%) and 20.6% (WikiNews; 20.5–20.6%), measured by
`dev/significance.mjs`. Individual words do flip (about 2.6% of words in short
sentences), so the accuracy tests diacritize each case alone.

## Runtime

ONNX Runtime Web, wasm backend (`ort/ort-wasm-simd-threaded.{mjs,wasm}`), in
an **offscreen document** (`offscreen.html` / `offscreen.js`), not the service
worker: the manifest makes extension pages cross-origin isolated (COOP/COEP),
so the offscreen document gets SharedArrayBuffer and wasm threads, which a
service worker cannot have. Threads: half the logical cores, at most 4; 1 if
isolation is unavailable. The session runs in ORT's proxy worker
(`ort.env.wasm.proxy`), because extension pages share one main thread and
inference there froze the paste page. That worker needs ORT unbundled, so the
build copies it to `dist/ort/`. The document closes itself (via the service worker)
after 5 idle minutes, releasing its memory; reloading takes ~0.5 s.

## Input

- Ids: `0 <PAD>`, `1 <BOS>`, `2 <EOS>`, `3` space, `4..39` the 36 Arabic letters
  U+0621–U+063A and U+0641–U+064A (in Buckwalter order, see `LETTERS` in
  `text_encoding.mjs`), `40 <MASK>`. Alef wasla (ٱ) reads as alef; Persian
  keheh (ک) and Farsi yeh (ی), common stand-ins in Arabic web text, read as
  ك and ي; decomposed hamza/madda (ا + U+0654) compose with their letter.
  Arabic presentation forms (U+FB50–FDFF, U+FE70–FEFC; text copied from some
  PDFs) are replaced by their NFKC letters, in the output too, so that every
  letter of a ligature (ﻻ, ﷲ) carries its own mark and the word still joins up.
  Marks stored as glyphs (U+FE70–FE7F, U+FC5E–FC63, U+FCF2–FCF4) count as marks
  after a letter and stay untouched on their own. Whole-phrase signs (ﷺ) and
  the rial sign stay untouched.
- The model only ever saw bare letters and single spaces. Characters that sit
  inside a word (tatweel, superscript alef, soft hyphen, zero-width and bidi
  controls, annotation marks) are skipped without breaking the word. Any other
  character (punctuation, digits, Latin, newline, other Persian letters)
  becomes **one** word break. Both are re-emitted verbatim in the output.
- **Every row ends with `<EOS>`.** CATT's training and reference inference drop
  the first and last column of a padded `[<BOS> … <EOS>]` batch, so all but the
  longest row of every batch kept its `<EOS>`. Leaving it off cost about 2
  points of word error rate on the learner benchmark (15.4% vs 13.7%).
- **One text piece per row.** Packing unrelated segments into a shared row
  (as the Shakkala pipeline did) cost about 3.5 WER points (17.2% vs 13.7%). Pieces are instead
  sorted by length and batched under a token budget (`TOKENS_PER_PREDICT`).
- Windows: at most `MAX_INPUT` = 400 tokens per row, cut at word breaks. The
  positional table allows 1024, but cost per token grows with row length;
  window 400 vs 200 measured 19.5% vs 19.9% WikiNews WER for ~12% more time
  on long paragraphs. See the comment on `MAX_INPUT`.
- Speed: see `dev/bench/README.md` (about 3,000+ characters/second on 4 threads
  of a CI-class CPU).

## Output classes

`<PAD> <BOS> <EOS> <NT> <SD> <SDD> <SF> <SFF> <SK> <SKK> F K N a i o u ~`,
i.e. no mark (`<NT>`, and the structural classes), shadda + damma / dammatan /
fatha / fathatan / kasra / kasratan, fathatan, kasratan, dammatan, fatha, kasra,
sukun, damma, shadda. Marks are emitted vowel-first (`َّ` = fatha, shadda),
Unicode's canonical order, so the output is already NFC.
