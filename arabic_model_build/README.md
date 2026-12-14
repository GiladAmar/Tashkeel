# Arabic model build

How the Shakkala model was converted to TensorFlow.js for the extension (`../model/`). `CONTRACT.md` describes the model's inputs and outputs; `docs/SHAKKALA_MODEL.md` has the summary.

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
