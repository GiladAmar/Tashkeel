"""Prepare every candidate model for the browser benchmark (dev/bench/run_bench.mjs).

Writes into dev/bench/models/ (git-ignored):
  catt_eo.onnx          CATT encoder-only, released encoder + head merged, fp32
  catt_eo_int8.onnx     same, dynamic int8 (onnxruntime.quantization)
  catt_fused.onnx       CATT rebuilt with fused kernels (scripts/build_onnx_model.py)
  catt_fused_int8.onnx  same, dynamic int8 = what the extension ships
  catt_fused_q8/q4.onnx same, block-wise int8 / int4 weights (MatMulNBits)
  catt_tfjs_u8/         the v1.2 tfjs weights, from git history
  rababa.onnx           Rababa CBHG release ONNX, batch dim made dynamic if
                        the graph allows it (else left at its fixed 32)
  rababa_int8.onnx      same, dynamic int8
  shakkala/             the v1.1 Shakkala tfjs-layers model, from git history

Usage (Python 3.10+, pip install onnx onnxruntime numpy):
    python dev/bench/prepare_models.py [--cache DIR]
--cache: a directory that already holds the downloads (eo/encoder.onnx,
eo/decoder.onnx, cbhg_0.1.onnx), to skip fetching them again.
"""
from __future__ import annotations

import argparse
import io
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import onnx
import onnx.numpy_helper
import onnxruntime as ort
from onnx import compose
from onnxruntime.quantization import QuantType, quantize_dynamic

ROOT = Path(__file__).resolve().parents[2]  # repo root
OUT = ROOT / "dev" / "bench" / "models"
CATT_EO_URL = "https://github.com/abjadai/catt/releases/download/v2/eo_model_onnx.zip"
RABABA_URL = "https://github.com/secryst/rababa-models/releases/download/0.1/diacritization_model_arabic.onnx"
# Shakkala v1.1 as on main before CATT (on main, so it survives any merge style).
SHAKKALA_COMMIT = "26d1d6b311e3f8c075769d54d7644d09b1d594b5"
# The tfjs CATT port (never released). This commit exists only if the CATT
# branch was merged with its history; if it is gone, that baseline is skipped.
CATT_TFJS_COMMIT = "47f161cc927a2bb96987a4bdcd6d0a0bc3502697"


def fetch(url: str) -> bytes:
    """Download a URL into memory."""
    with urllib.request.urlopen(url) as r:  # noqa: S310 (fixed, trusted URLs)
        return r.read()


def catt(cache: Path | None) -> None:
    """Merge CATT-EO encoder + head into one graph, then quantize to int8."""
    src = cache / "eo" if cache and (cache / "eo" / "encoder.onnx").exists() else None
    if src is None:
        src = OUT / "_catt_eo"
        src.mkdir(parents=True, exist_ok=True)
        zipfile.ZipFile(io.BytesIO(fetch(CATT_EO_URL))).extractall(src)
    enc, dec = onnx.load(src / "encoder.onnx"), onnx.load(src / "decoder.onnx")
    merged = compose.merge_models(enc, dec, io_map=[("encoder_output", "enc_src")])
    onnx.checker.check_model(merged)
    onnx.save(merged, OUT / "catt_eo.onnx")
    quantize_dynamic(OUT / "catt_eo.onnx", OUT / "catt_eo_int8.onnx", weight_type=QuantType.QInt8)


def rababa(cache: Path | None) -> None:
    """Fetch Rababa's ONNX; try to free its fixed batch of 32; quantize."""
    raw = (cache / "cbhg_0.1.onnx").read_bytes() if cache and (cache / "cbhg_0.1.onnx").exists() \
        else fetch(RABABA_URL)
    model = onnx.load_from_string(raw)
    dyn = onnx.load_from_string(raw)
    for vi in list(dyn.graph.input) + list(dyn.graph.output):
        vi.type.tensor_type.shape.dim[0].dim_param = "batch"
    # The export bakes all-zero initial states shaped for batch 32 into its
    # recurrent nodes; the state input is optional and defaults to zeros, so
    # dropping it frees the batch dimension without changing the maths.
    zero_inits = {i.name for i in dyn.graph.initializer
                  if not onnx.numpy_helper.to_array(i).any()}
    for n in dyn.graph.node:  # graph order, so Expand sees its source first
        if n.op_type == "Constant" and not onnx.numpy_helper.to_array(n.attribute[0].t).any():
            zero_inits.add(n.output[0])
        elif n.op_type == "ConstantOfShape" and all(
                not onnx.numpy_helper.to_array(a.t).any() for a in n.attribute):
            zero_inits.add(n.output[0])  # no value attribute = zeros
        elif n.op_type == "Expand" and n.input[0] in zero_inits:
            zero_inits.add(n.output[0])
    for n in dyn.graph.node:
        if n.op_type in ("GRU", "LSTM", "RNN"):
            for k in (5, 6):  # initial_h, initial_c
                if len(n.input) > k and n.input[k] in zero_inits:
                    n.input[k] = ""
    # Keep the dynamic-batch version only if it still runs and agrees with the
    # original on a batch of 32 and runs at batch 1 (constants may bake in 32).
    try:
        onnx.save(dyn, OUT / "_rababa_dyn.onnx")
        s0 = ort.InferenceSession(raw)
        s1 = ort.InferenceSession(str(OUT / "_rababa_dyn.onnx"))
        x = np.random.randint(1, 40, size=(32, 50)).astype(np.int64)
        ln = np.full((32,), 50, dtype=np.int64)
        same = np.allclose(s0.run(None, {"src": x, "lengths": ln})[0], s1.run(None, {"src": x, "lengths": ln})[0], atol=1e-4)
        s1.run(None, {"src": x[:1], "lengths": ln[:1]})
        model = dyn if same else model
        print("rababa: dynamic batch", "OK" if same else "changes outputs; keeping fixed 32")
    except Exception as e:  # noqa: BLE001 (any failure -> keep the original)
        print("rababa: dynamic batch not possible, keeping fixed 32:", str(e).splitlines()[0])
    (OUT / "_rababa_dyn.onnx").unlink(missing_ok=True)
    onnx.save(model, OUT / "rababa.onnx")
    quantize_dynamic(OUT / "rababa.onnx", OUT / "rababa_int8.onnx", weight_type=QuantType.QInt8)


def from_git(commit: str, dst: Path) -> None:
    """Restore the model/ directory of an earlier commit into dst (skip if unreachable)."""
    if subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", f"{commit}^{{commit}}"],
                      capture_output=True).returncode != 0:
        print(f"skipping {dst.name}: commit {commit[:12]} is not in this clone's history")
        return
    dst.mkdir(parents=True, exist_ok=True)
    names = subprocess.run(["git", "-C", str(ROOT), "ls-tree", "--name-only", commit, "model/"],
                           check=True, capture_output=True, text=True).stdout.split()
    for name in names:
        blob = subprocess.run(["git", "-C", str(ROOT), "show", f"{commit}:{name}"],
                              check=True, capture_output=True).stdout
        (dst / Path(name).name).write_bytes(blob)


def catt_fused(cache: Path | None) -> None:
    """The shipped build (fused graph, int8) plus block-wise weight variants."""
    src = cache / "eo" if cache and (cache / "eo" / "encoder.onnx").exists() else OUT / "_catt_eo"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "build_onnx_model.py"), "--onnx-dir", str(src),
                    "--out", str(OUT / "catt_fused_int8.onnx"), "--fp32-out", str(OUT / "catt_fused.onnx")],
                   check=True)
    try:  # needs onnx_ir (pip install onnx_ir)
        from onnxruntime.quantization.matmul_nbits_quantizer import (
            DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer)
    except ImportError as e:
        print("skipping block-wise variants:", e)
        return
    for bits in (8, 4):
        q = MatMulNBitsQuantizer(onnx.load(OUT / "catt_fused.onnx"), algo_config=DefaultWeightOnlyQuantConfig(
            block_size=32, is_symmetric=True, accuracy_level=4, bits=bits))
        q.process()
        q.model.save_model_to_file(str(OUT / f"catt_fused_q{bits}.onnx"), use_external_data_format=False)


def main() -> None:
    """Build every model the benchmark configurations reference."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=None)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    catt(args.cache)
    catt_fused(args.cache)
    rababa(args.cache)
    from_git(SHAKKALA_COMMIT, OUT / "shakkala")
    from_git(CATT_TFJS_COMMIT, OUT / "catt_tfjs_u8")
    for f in sorted(OUT.rglob("*")):
        if f.is_file():
            print(f"{f.stat().st_size / 1e6:8.1f} MB  {f.relative_to(OUT)}")


if __name__ == "__main__":
    main()
