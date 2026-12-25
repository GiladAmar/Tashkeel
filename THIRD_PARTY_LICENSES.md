# Third-party licenses

## CATT — Arabic diacritization model

The Arabic tashkeel model shipped in `model/catt_eo_int8.onnx` is the **CATT
encoder-only** model (`best_eo_mlm_ns_epoch_193`), rebuilt from the ONNX
export in CATT's v2 GitHub release as a fused ONNX graph with int8 weights by
`scripts/build_onnx_model.py`. The character/class tables
(`text_encoding.mjs`) re-implement CATT's tokenizer.

- Project: CATT — Character-based Arabic Tashkeel Transformer
- Source: https://github.com/abjadai/catt
- Paper: "CATT: Character-based Arabic Tashkeel Transformer", arXiv:2407.03236 (2024)
- License: Apache License 2.0 (the repository moved from CC-BY-NC to Apache 2.0;
  the released model weights are distributed under it)
- Modifications: same weights and function, re-expressed with fused ONNX
  kernels (verified against the released model), then weights dynamically
  quantized to int8.

The full Apache 2.0 license text ships next to the model as
`model/LICENSE-CATT.txt`. See `docs/CATT_MODEL.md` for the model's I/O contract.

## ONNX Runtime Web — inference engine

The model runs on ONNX Runtime's WebAssembly build (`ort/`, from the
`onnxruntime-web` npm package; the JavaScript API ships unmodified beside
it as `ort/ort.wasm.min.mjs`).

- Project: ONNX Runtime, https://github.com/microsoft/onnxruntime
- License: MIT, Copyright (c) Microsoft Corporation. The full text ships as
  `ort/LICENSE-onnxruntime.txt` (source: `licenses/LICENSE-onnxruntime.txt`).

Versions 1.0–1.2 ran on TensorFlow.js (Apache-2.0), which is no longer
shipped; it is only a development dependency of the benchmark in `dev/bench/`.

## Shakkala — previous model (no longer shipped)

Versions up to 1.1 shipped the **Shakkala** model (MIT, Copyright (c) 2017
Shakkala Project / Ahmad Barqawi, https://github.com/Barqawiz/Shakkala). Its
conversion tooling is kept in `dev/shakkala_build/` for reference, and its
predictions remain in `eval/predictions/shakkala/` as the accuracy baseline.

Shakkala's license, for the files kept in `dev/shakkala_build/`:

```
MIT License

Copyright (c) 2017 Shakkala Project (Ahmad Barqawi)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
