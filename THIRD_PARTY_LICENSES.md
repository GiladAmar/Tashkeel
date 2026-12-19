# Third-party licenses

## CATT — Arabic diacritization model

The Arabic tashkeel model shipped in `model/` (`weights_manifest.json` + weight
shards) is the **CATT encoder-only** model (`best_eo_mlm_ns_epoch_193`),
converted from the ONNX export in CATT's v2 GitHub release to tfjs's weights
format and quantized to 8 bits per weight by
`arabic_model_build/catt/convert_catt.py`. The forward pass (`catt_model.mjs`)
and the character/class tables (`text_encoding.mjs`) re-implement CATT's
architecture and tokenizer.

- Project: CATT — Character-based Arabic Tashkeel Transformer
- Source: https://github.com/abjadai/catt
- Paper: "CATT: Character-based Arabic Tashkeel Transformer", arXiv:2407.03236 (2024)
- License: Apache License 2.0 (the repository moved from CC-BY-NC to Apache 2.0;
  the released model weights are distributed under it)
- Modifications: weights converted from ONNX and quantized (uint8, per tensor);
  inference re-implemented in TensorFlow.js.

The full Apache 2.0 license text ships next to the model as
`model/LICENSE-CATT.txt`. See `docs/CATT_MODEL.md` for the model's I/O contract.

## Shakkala — previous model (no longer shipped)

Versions up to 1.1 shipped the **Shakkala** model (MIT, Copyright (c) 2017
Shakkala Project / Ahmad Barqawi, https://github.com/Barqawiz/Shakkala). Its
conversion tooling is kept in `arabic_model_build/` for reference, and its
predictions remain in `eval/predictions/shakkala/` as the accuracy baseline.

Shakkala's license, for the files kept in `arabic_model_build/`:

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
