# dev/ — research and tooling, never shipped

Nothing in this folder is part of the extension. `npm run build` bundles only
the entry points listed in `package.json` (`content*.js`, `background.js`,
`paste.html`, `offscreen.html`) and copies `model/`, `ort/` and `images/`;
`tests/manifest.test.mjs` / the e2e suite cover what ships. This folder keeps
the experiments behind the current choices, so they can be revisited.

| folder | what |
|---|---|
| `bench/` | Browser benchmark: every candidate model and runtime in real Chromium — latency, page throughput, memory, CPU and accuracy. Results and the reasoning for the shipped configuration: `bench/README.md`. |
| `candidates/` | Python scripts that produced the other models' predictions in `eval/predictions/` (CATT via onnxruntime, Rababa, arabic-diacritizer). |
| `shakkala_build/` | How the previous model (Shakkala, up to v1.1) was converted to TensorFlow.js. Historical. |

The accuracy benchmark of the shipped model is not here: it is `eval/`
(`npm run eval`), because it tests the extension's own code path.

Development-only dependencies used here: `@tensorflow/tfjs-core`,
`@tensorflow/tfjs-backend-wasm`, `@tensorflow/tfjs-layers` (to time the
previous runtimes) and `esbuild` (to bundle the benchmark page). The Python
scripts need their own venv (`pip install onnx onnxruntime numpy`, plus
`onnx_ir` for the block-wise quantization variants).
