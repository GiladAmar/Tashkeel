# CATT encoder-only in the browser: I/O contract

The extension's diacritizer is **CATT encoder-only** (`best_eo_mlm_ns_epoch_193`)
from https://github.com/abjadai/catt (Apache-2.0, arXiv:2407.03236). It replaced
Shakkala in version 1.2 because it gets about half as many words wrong; see
`eval/README.md` for the numbers.

## Files (`model/`)

| file | what |
|---|---|
| `weights_manifest.json` | tfjs weights manifest + `config` (d_model 512, 16 heads, 6 layers, max_len 1024, 18 classes) |
| `group1-shard{1..5}of5.bin` | weights, ~19 MB. 2-D matrices are uint8 (per-tensor affine, dequantized by `tf.io.decodeWeights` at load); biases and LayerNorm vectors are float32 |
| `LICENSE-CATT.txt` | Apache 2.0 |

At load time the dequantized weights take ~76 MB of float32 memory in the
service worker.

## Architecture (`catt_model.mjs`)

```
ids [B, T] -> tok_emb (41 x 512) + sinusoidal positions
           -> 6 x post-norm encoder layer:
                x = LN(x + W_o · MHA(x W_q, x W_k, x W_v; 16 heads, key pad mask -10000))
                x = LN(x + W2 · relu(W1 x + b1) + b2)          (LN eps 1e-12, biased var)
           -> Linear 512 -> 18 -> argmax per position
```

Weight names (`l{0..5}.attn.w_{q,k,v,o}`, `l{n}.ffn.{w1,b1,w2,b2}`,
`l{n}.norm{1,2}.{gamma,beta}`, `tok_emb`, `cls.{w,b}`) are assigned by
`arabic_model_build/catt/convert_catt.py`. That script refuses to write output
unless a NumPy re-implementation using the named weights reproduces
onnxruntime's logits (max |diff| ≈ 1e-5, identical argmax).

## Input

- Ids: `0 <PAD>`, `1 <BOS>`, `2 <EOS>`, `3` space, `4..39` the 36 Arabic letters
  U+0621–U+063A and U+0641–U+064A (in Buckwalter order, see `LETTERS` in
  `text_encoding.mjs`), `40 <MASK>`. Alef wasla (ٱ) reads as alef.
- The model only ever saw bare letters and single spaces. Any other character
  (punctuation, digits, Latin, newline, Persian letters) becomes **one** word
  break and is re-emitted verbatim in the output, unmarked.
- **Every row ends with `<EOS>`.** CATT's training and reference inference drop
  the first and last column of a padded `[<BOS> … <EOS>]` batch, so all but the
  longest row of every batch kept its `<EOS>`. Leaving it off cost about 2
  points of word error rate on the learner benchmark (15.4% vs 13.7%).
- **One text piece per row.** Packing unrelated segments into a shared row
  (as the Shakkala pipeline did) cost about 3.5 WER points (17.2% vs 13.7%). Pieces are instead
  sorted by length and batched under a token budget (`TOKENS_PER_PREDICT`).
- Windows: at most `MAX_INPUT` = 200 tokens per row, cut at word breaks. The
  positional table allows 1024, but cost per token grows with row length; on
  100 WikiNews lines, 400 → 200 tokens cost 0.6 WER points (20.3% → 20.9%) and
  saved 21% of the time. See the comment on `MAX_INPUT`.
- Speed (tfjs wasm, one thread, this repo's CI-class CPU): roughly 2.5–4 ms per
  character, about 2× Shakkala. 93% of the time is matrix multiplication.

## Output classes

`<PAD> <BOS> <EOS> <NT> <SD> <SDD> <SF> <SFF> <SK> <SKK> F K N a i o u ~`,
i.e. no mark (`<NT>`, and the structural classes), shadda + damma / dammatan /
fatha / fathatan / kasra / kasratan, fathatan, kasratan, dammatan, fatha, kasra,
sukun, damma, shadda. Marks are emitted vowel-first (`َّ` = fatha, shadda),
Unicode's canonical order, so the output is already NFC.
