# Browser inference benchmark

Which model, runtime and configuration should the extension ship? Each
candidate runs in real Chromium (headless, fresh browser per configuration,
HTTP cache off) on identical inputs, end to end: plain Arabic text in,
diacritized text out, through each model's own text pipeline.

## Run it

```bash
python dev/bench/prepare_models.py           # builds dev/bench/models/ (git-ignored)
CHROME=/path/to/chrome npm run bench         # default set: the model comparison
node dev/bench/run_bench.mjs --all           # + tuning and GPU configurations
node dev/bench/run_bench.mjs --configs "CATT fused int8: ort-wasm x4,..."
```

`prepare_models.py` downloads CATT's and Rababa's released ONNX files,
builds the shipped model with `scripts/build_onnx_model.py`, and restores the
two previous models (Shakkala v1.1, CATT-on-tfjs v1.2-dev) from git history.
Results go to `dev/bench/results.json`.

What each configuration measures (`page.mjs`):

| column | meaning |
|---|---|
| init | runtime import + backend init + weight download + session build |
| short | warm p50 / p95 of the 100-char learner sentence (a typical selection) |
| para | warm p50 / p95 of a ~600-char news paragraph |
| page | median of 3 runs over 60 WikiNews lines (~15k chars) through the batch path the extension uses for a whole page |
| WER | word error rate on the full learner set and an 80-line WikiNews slice, scored like `eval/` |

## Results (2026-12-19, 4-core x86 container, no GPU)

Whole-page memory: every ONNX Runtime configuration grew the browser's RSS by
~350–400 MB during the run; tfjs grew it more.

### 1. Which model — each on its best runtime

| configuration | init ms | short p50/p95 ms | para p50/p95 ms | page s | WER learner | WER wiki |
|---|---|---|---|---|---|---|
| Shakkala v1.1: tfjs-wasm (what v1.1 shipped) | 135 | 802 / 862 | 1449 | 36.8 | 30.0% | 34.6% |
| Rababa fp32: ort-wasm (batch dim freed) | 582 | 506 / 558 | 6096 / 6293 | 17.8 | 31.3% | 37.7% |
| Rababa int8: ort-wasm | — | — (first call 2.5 s) | — | did not finish in 25 min | — | — |
| CATT v1.2-dev: tfjs-wasm (hand-ported encoder) | 284 | 38 / 43 | 1387 / 1476 | 37.2 | 13.7% | 20.1% |
| CATT released fp32: ort-wasm | 692 | 29 / 37 | 765 / 843 | 21.1 | 13.7% | 20.0% |
| CATT released int8: ort-wasm | 457 | 15 / 27 | 468 / 512 | 13.2 | 13.7% | 20.0% |
| CATT released int8: ort-wasm x4 threads | 509 | 14 / 30 | 209 / 400 | 6.2 | 13.7% | 20.0% |
| CATT fused fp32: ort-wasm | 543 | 26 / 31 | 743 / 789 | 20.2 | 13.7% | 20.0% |
| CATT fused int8: ort-wasm | 382 | 14 / 20 | 437 / 482 | 12.0 | 12.8% | 19.9% |
| CATT fused int8: ort-wasm x2 threads | 472 | 14 / 27 | 245 / 291 | 6.2 | 12.8% | 19.9% |
| CATT fused int8: ort-wasm x4 threads | 465 | 24 / 48 | 180 / 361 | 4.3 | 12.8% | 19.9% |

(CATT rows at window 200; Shakkala and Rababa use their own pipelines.)

### 2. Tuning the chosen configuration (fused int8, 4 threads)

| change | page s | WER learner | WER wiki | verdict |
|---|---|---|---|---|
| window 200 (baseline above) | 4.3 | 12.8% | 19.9% | |
| **window 400** | 4.8 | 12.8% | **19.5%** | **shipped**: measurably more accurate than 200 (see below) for ~12% time on long text |
| window 128 | 5.6 | 12.8% | 20.9% | worse and slower (more rows) |
| token budget 4096 / 1024 per run | 4.8 / 5.5 | 14.5% / 13.7% | 20.1% | no measurable accuracy difference (below); 2048 is fastest |
| block-wise int8 weights (MatMulNBits q8) | 8.8 | 13.7% | 20.1% | batch-independent, but 2x slower in wasm |
| block-wise int4 weights (q4, 12 MB) | 7.2 | 14.1% | 20.0% | smaller, slower, no better |

The WER columns above come from one batching of a 227-word set and an
80-line WikiNews subset, so differences under ~1 point there are noise. The
accuracy verdicts were checked on the full sets with a **paired bootstrap**
over sentences (`node dev/significance.mjs`: same sentences, resampled
together, 2,000 rounds; difference against the shipped setting, 95% interval):

| change vs shipped (window 400, budget 2048) | learner (227 words) | WikiNews (16,209 words) | verdict |
|---|---|---|---|
| window 200 | +0.00 [+0.00, +0.00] | **+0.80 [+0.47, +1.13]** | worse: window 400 kept |
| window 128 | +0.00 [+0.00, +0.00] | **+1.63 [+1.15, +2.12]** | worse |
| budget 1024 | +0.44 [−0.91, +1.83] | −0.02 [−0.14, +0.11] | no measurable difference |
| budget 4096 | +0.00 [+0.00, +0.00] | +0.01 [−0.07, +0.10] | no measurable difference |

Learner sentences are all shorter than 128 tokens, so the window cannot
matter there. The token budget only changes how rows are batched, so its only
accuracy effect is the int8 batch effect, which the full sets show is small:

| WER | each sentence alone | file order (headline) | 5 seeded random page batchings: mean (range) |
|---|---|---|---|
| learner_msa | 13.7% | 13.7% | 13.7% (13.2–14.1%) |
| wikinews_test | 20.6% | 20.6% | 20.6% (20.5–20.6%) |

### 3. Not measurable here

WebGPU (ONNX Runtime's `webgpu` EP) and tfjs WebGL need a real GPU; in this
headless container they fall back to software rendering and time out. The
WebGPU build of ONNX Runtime also costs a 29 MB wasm instead of 15 MB. Run
`node dev/bench/run_bench.mjs --configs "GPU: CATT fused fp32 ort-webgpu"` on
a machine with a GPU before considering it.

## Findings

1. **Accuracy is decided by the model, not the runtime.** CATT roughly halves
   word errors against Shakkala and Rababa. Every CATT runtime scores the same
   within noise; the int8 rows' learner spread (12.8–14.5%) is the batch
   effect below, not a real difference. Full-set numbers: `eval/README.md`.
2. **ONNX Runtime Web beats the hand-ported tfjs encoder 2.8x on one thread**
   (int8 kernels; tfjs's uint8 weights were dequantized to fp32 at load, so
   its maths ran in fp32), and threads add another ~2.8x on page-sized input.
3. **The fused graph** (`scripts/build_onnx_model.py`: packed QKV,
   `MultiHeadAttention`, `LayerNormalization`, in-graph mask and argmax) is no
   faster than the released graph on one thread, but ~30% faster on four,
   where its attention kernel parallelizes across heads. It also lets the page
   pass int32 ids instead of int64 ids plus a `[B,1,T,T]` mask.
4. **Dynamic int8 is slightly batch-dependent**: one activation scale per
   MatMul input means a text's marks can change with its batch-mates. On the
   full sets it does not move the headline: each sentence alone, the file
   order and five random page-like batchings all give 13.7% (learner;
   random batchings 13.2–14.1%) and 20.6% (WikiNews; 20.5–20.6%). About 2.6%
   of words change between batchings of short sentences. Block-wise formats
   remove the effect but are 2x slower in wasm.
5. **Threads need an extension page**, not the service worker (no Workers, no
   SharedArrayBuffer there). Hence the offscreen document with COOP/COEP in
   the manifest. Thread count: half the logical cores, at most 4.
   Measured cost of using all 4 cores instead (shipped settings, same
   workload, `tune: window 400 x2` vs `x4`): page 7.1 s -> 4.3 s, paragraph
   p50 402 -> 262 ms, short selection 12 -> 17 ms, total CPU +11% (75.4 ->
   83.6 s). The CPU is spent in the offscreen document's own process, not on
   the page's main thread.

## Shipped configuration

CATT encoder-only, fused graph, dynamic int8 (`model/catt_eo_int8.onnx`,
19.1 MB) on ONNX Runtime Web 1.31 wasm (15 MB) in an offscreen document,
threads = min(4, cores/2), window 400, token budget 2048. In the extension's
own end-to-end test (`npm run test:e2e`, 2 threads on this container) the
regression page shows its first marks after 0.3 s and finishes in 1.8 s
(v1.2-dev on tfjs: 5.9 s / 13.5 s).
