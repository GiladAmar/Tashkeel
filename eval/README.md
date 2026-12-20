# Accuracy benchmark

How often does the extension put the wrong tashkeel on a word? This directory
measures that for the shipped model (CATT since v1.2) and for the candidates
it was chosen from,
using the same pipeline and the same scorer for all of them.

It was set up after a 2★ store review showed several wrong vowels on a simple
learner sentence (مرحباً، اسمي أحمد…). That review was right: on that kind of
text, Shakkala gets **about 1 word in 3 wrong**.

```bash
npm run eval                        # the shipped model + score everything
node eval/run_eval.mjs --score-only # just re-score existing predictions
npm test                            # includes tests/eval_metrics.test.mjs
```

## Results (2026-12-19)

**WER** = share of words with at least one wrong mark, which is what a reader notices.
**Lenient** treats sukun and no mark as the same, since references and models
disagree about writing it (on the lam of ال, on long vowels) without it changing
the reading. **No-CE** ignores each word's last letter (the grammatical case
ending, the hardest part). DER is the same per letter.

### Learner MSA: 60 textbook sentences, 227 words (the extension's real audience)

| model | WER | WER lenient | WER no-CE | DER | size in the extension |
|---|---:|---:|---:|---:|---:|
| **Extension v1.2 (CATT-EO fused int8, ONNX Runtime Web)** | **13.7%** | **13.7%** | **5.3%** | **3.7%** | 19 MB |
| CATT encoder-only, int8 (reference onnxruntime) | 13.2% | 13.2% | 5.3% | 3.5% | ~21 MB |
| CATT encoder-only, fp32 (reference onnxruntime) | 14.1% | 14.1% | 5.7% | 3.7% | 78 MB |
| CATT encoder-decoder | 16.7% | 16.7% | 6.2% | 5.0% | 93 MB, autoregressive |
| Rababa CBHG | 31.3% | 18.1% | 23.8% | 9.0% | 60 MB |
| Shakkala (v1.1) | 30.0% | 30.0% | 15.4% | 9.0% | 5 MB (fp16) |

### WikiNews: MSA news, 400 lines, 16,216 words

| model | WER | WER lenient | WER no-CE | DER |
|---|---:|---:|---:|---:|
| **Extension v1.2 (CATT-EO fused int8, window 400)** | **20.7%** | **20.0%** | **10.7%** | **5.8%** |
| CATT encoder-only, int8 (reference) | 22.7% | 22.0% | 13.0% | 6.9% |
| CATT encoder-only, fp32 (reference) | 22.8% | 22.1% | 13.0% | 6.9% |
| CATT encoder-decoder (authors' published output) | 20.1% | 19.6% | 11.0% | 7.3% |
| Shakkala (v1.1) | 37.8% | 37.4% | 24.8% | 12.3% |
| Rababa CBHG | 39.8% | 26.6% | 30.1% | 12.0% |

### CATT benchmark: MSA, 743 lines, 11,236 words

| model | WER | WER lenient | WER no-CE | DER |
|---|---:|---:|---:|---:|
| **Extension v1.2** | **35.5%** | **34.9%** | **29.3%** | **10.6%** |
| CATT encoder-only, reference (fp32 and int8 identical) | 35.5% | 34.9% | 29.4% | 10.6% |
| Shakkala (v1.1) | 50.8% | 50.4% | 40.4% | 16.5% |
| Rababa CBHG | 53.4% | 42.4% | 45.5% | 17.2% |

All of these are high because this reference is only partly diacritized: about
10% of its consonants carry no mark at all. Use it for ranking models, not for
absolute numbers.

## Findings

1. **CATT encoder-only roughly halves the word error rate** compared with
   Shakkala on every set: 30% → 13% on learner sentences, 38% → 23% on news.
   Errors inside the word (no-CE) drop about 3x. On the reviewer's sentence it
   gets every word right except اسْمَي and أَحْمَدَ.
2. **Int8 quantization costs nothing**: it scores the same or slightly better,
   is 21 MB instead of 78 MB, and is faster. That makes CATT-EO realistic for an
   extension (Shakkala ships at about 5 MB). It is also faster than Shakkala
   here, because a transformer runs every position at once where Shakkala's
   LSTM runs them one after another: 55 s for WikiNews in onnxruntime against
   185 s for Shakkala in tfjs-wasm. The two runtimes differ, so treat that as
   indicative only.
3. **The encoder-decoder variant isn't worth it in a browser.** It is slightly
   better on news (20.1% vs 22.1%) and worse on learner text. It decodes one
   character at a time, so it is far slower, and it is larger.
4. **Rababa is no improvement.** Its released model was trained on classical
   Tashkeela text, like Shakkala. Its lenient scores beat Shakkala's because it
   leaves the sukun off the lam of ال, but its real errors (no-CE) are worse,
   and it is 12x bigger.
5. **Case endings are still the weak spot for everyone**: CATT-EO has 13% WER
   overall against 5% without them. Typical misses: the predicate of a nominal
   sentence (طَبِيبٌ → طَبِيبٍ, أَحْمَدُ → أَحْمَدَ) and adverbs of time
   (يَوْمَ → يَوْمِ).

## Test sets (`data/`)

| file | what | source / licence |
|---|---|---|
| `learner_msa.txt` | 60 short first-person textbook sentences (introductions, family, routine), fully vocalized with case endings. Written for this benchmark, so it is out-of-domain for every model. | This repo (MIT). Gold written by hand; **have a native speaker review it** before treating small differences as significant. |
| `wikinews_test.txt` | The standard WikiNews MSA diacritization test set (Darwish et al., 2017). | From the CATT repo's `benchmarking/` (Apache-2.0). The underlying text is from Wikinews (CC BY 2.5). |
| `catt_test.txt` | The CATT paper's MSA test set. | CATT repo (Apache-2.0), https://github.com/abjadai/catt |

Gold conventions: long vowels (ا و ي ى) and the alef of ال are left bare;
hamzat al-wasl is bare; ال takes a sukun on a moon letter and a shadda on the
following sun letter. A model that writes `مِنْ` for `مِنَ` before ال, or a sukun
on a long vowel, is counted as wrong under strict scoring. Lenient scoring
forgives the second case.

## How it works

- `metrics.mjs`: the scorer. It is pure, unit-tested, and documents every
  convention at the top of the file. Labels are canonicalised, so shadda
  before or after the vowel counts as the same. Words are aligned on their bare
  letters, so a model that drops punctuation (CATT and Rababa both do) is
  scored fairly. Any reference word a model loses counts as wrong.
- `run_eval.mjs`: runs the extension's shipped model (`model/catt_eo_int8.onnx`
  on ONNX Runtime Web's wasm engine, as the extension does) through its real
  `diacritize_batch` / `chunkSegments` path into `predictions/extension/`
  (not committed; `npm run eval` regenerates it in a few minutes),
  then scores every `predictions/<model>/` directory.
- `../dev/candidates/predict_*.py`: run the
  candidate models from their released ONNX exports with onnxruntime. The
  setup steps are in each file's docstring. Their weights and source are not
  vendored here; only their prediction files are committed, so the tables can
  be re-scored without heavy dependencies.

**Sanity check.** Re-scoring the CATT authors' own published WikiNews outputs
with this scorer gives Shakkala 37.2% WER (this pipeline: 37.8%) and CATT-EO
22.1% WER (this pipeline: 22.8%; the gap is from splitting long lines into
windows). So the harness reproduces the reference runs.

**Contamination caveat.** WikiNews has been public since 2017. GPT-4's
published output scores 2% WER on it, which looks like memorisation. The
learner set is new, which is why it counts most here.

The extension scores better than the reference run on WikiNews (20.7% vs
22.8%). The likely reason (not isolated): CATT's reference inference chops
the last column off each padded batch, so the longest row in every batch
loses its `<EOS>`, while the extension gives every row one; its 400-character
windows also differ from the reference script's 1000-character ones.

## Port into the extension (done, v1.2)

CATT-EO ships as a fused int8 ONNX graph on ONNX Runtime Web
(`predictions/extension/`). Two things the port surfaced, both now handled
in `text_encoding.mjs` and documented in `../docs/CATT_MODEL.md`:

- every row must end with `<EOS>` (without it: 15.4% vs 13.7% learner WER);
- one text piece per row; packing several segments into a row, as the
  Shakkala pipeline did, cost 17.2% vs 13.7%.

Speed, memory and the runtime choice are measured separately, in real
Chromium, by `../dev/bench/` (`npm run bench`).

## Word-level changes from v1.1 to v1.2

`node dev/compare_words.mjs` compares each word of Shakkala (v1.1) and the extension (v1.2) against gold, scored leniently:

| Set | Words | Fixed by v1.2 | Broken by v1.2 |
|---|---:|---:|---:|
| learner_msa | 227 | 47 (20.7%) | 10 (4.4%) |
| wikinews_test | 16,987 | 3,642 (21.4%) | 819 (4.8%) |

Some of the WikiNews "broken" words are spelling conventions, not wrong readings:
- a linking vowel before al-, such as مِنَ or عَنِ where gold has مِنْ;
- a missing fatha on أ inside ال.

The real regressions are case endings on predicates, for example مُغْلَقُ for مُغْلَقٌ. The learner-set ones, including اسْمَي after a greeting, are listed as known errors in `tests/diacritization_accuracy.test.mjs`. The released CATT weights make the same mistakes, so the port did not cause them.
