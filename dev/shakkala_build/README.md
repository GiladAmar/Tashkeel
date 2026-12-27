# Arabic model build

**Current model (v1.2+): CATT.** `../scripts/build_onnx_model.py` rebuilds
CATT's released ONNX encoder-only model as a fused int8 ONNX graph
(`../model/catt_eo_int8.onnx`) and verifies it against the released model.
Its docstring has the setup steps; see `../docs/CATT_MODEL.md`.

**Previous model (up to v1.1): Shakkala.** The rest of this directory documents how the Shakkala model was converted to TensorFlow.js for the extension (`../model/`). `CONTRACT.md` describes the model's inputs and outputs; its summary was `docs/SHAKKALA_MODEL.md` (in git history before v1.2).

- `convert.py`: converts the Keras model to `tfjs_model/`.
- `dump_dicts.py`, `input_vocab.json`, `output_classes.json`: the character maps.
- `infer.py`, `refgen.py`, `ref.json`, `sanity.txt`: reference outputs from the Python model.
- `verify.mjs`, `test_extension_logic.mjs`: check the converted model against those references.
- `extension/`: the first prototype extension.

## Rebuilding

The source model is not kept here. Clone it at the commit used:

```bash
git clone https://github.com/Barqawiz/Shakkala arabic_model_build/Shakkala
git -C arabic_model_build/Shakkala checkout a01b2e81a2816ba65b57e5cfc01356abf9453b2c
```

The weights are `Shakkala/shakkala/model/second_model6.h5`.
