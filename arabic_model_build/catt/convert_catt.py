"""Convert CATT encoder-only (ONNX release) weights to the tfjs weights format.

CATT (https://github.com/abjadai/catt, Apache-2.0) "EO" = a 6-layer post-norm
transformer encoder (d_model 512, 16 heads, FFN 2048, ReLU, sinusoidal
positions, LayerNorm eps 1e-12) + one Linear(512 -> 18). The extension runs
that forward pass itself in tfjs-core ops (catt_model.mjs), so all it needs is
the raw weights, named, in tfjs's binary weights format.

The ONNX export inlines the attention/FFN projections as anonymous MatMul
initialisers; they are named here from their consumer order inside each layer
(q, k, v, out, ffn1, ffn2). This mapping is VERIFIED, not assumed: a NumPy
re-implementation of the forward pass using the named weights must match
onnxruntime's output (argmax identical, max |diff| tiny) or the script fails.

Usage:
    python convert_catt.py --onnx-dir PATH/eo --out ../../model_catt --dtype uint8
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

D_MODEL, N_HEAD, N_LAYERS, MAX_LEN = 512, 16, 6, 1024
PER_LAYER = ["attn.w_q", "attn.w_k", "attn.w_v", "attn.w_o", "ffn.w1", "ffn.w2"]


def load_named_weights(onnx_dir: Path) -> dict[str, np.ndarray]:
    """Read encoder + classifier initialisers and give every tensor a stable name."""
    enc = onnx.load(str(onnx_dir / "encoder.onnx"))
    inits = {t.name: numpy_helper.to_array(t) for t in enc.graph.initializer}
    # MatMul weight initialisers in graph (= execution) order
    matmuls = [i for n in enc.graph.node if n.op_type == "MatMul"
               for i in n.input if i in inits and inits[i].ndim == 2]
    assert len(matmuls) == N_LAYERS * len(PER_LAYER), f"expected 36 projection weights, got {len(matmuls)}"

    w: dict[str, np.ndarray] = {"tok_emb": inits["encoder.emb.tok_emb.weight"]}
    for layer in range(N_LAYERS):
        for k, name in enumerate(PER_LAYER):
            w[f"l{layer}.{name}"] = inits[matmuls[layer * len(PER_LAYER) + k]]
        p = f"encoder.layers.{layer}."
        w[f"l{layer}.ffn.b1"] = inits[p + "ffn.linear1.bias"]
        w[f"l{layer}.ffn.b2"] = inits[p + "ffn.linear2.bias"]
        for norm in ("norm1", "norm2"):
            w[f"l{layer}.{norm}.gamma"] = inits[p + norm + ".gamma"]
            w[f"l{layer}.{norm}.beta"] = inits[p + norm + ".beta"]

    dec = onnx.load(str(onnx_dir / "decoder.onnx"))
    dinits = {t.name: numpy_helper.to_array(t) for t in dec.graph.initializer}
    w["cls.w"] = next(v for v in dinits.values() if v.ndim == 2)  # (512, 18)
    w["cls.b"] = dinits["decoder.bias"]
    return {k: v.astype(np.float32) for k, v in w.items()}


def sinusoid(n: int) -> np.ndarray:
    """CATT's SinusoidalPositionalEncoding table for the first n positions."""
    pos = np.arange(n, dtype=np.float32)[:, None]
    i2 = np.arange(0, D_MODEL, 2, dtype=np.float32)
    enc = np.zeros((n, D_MODEL), dtype=np.float32)
    enc[:, 0::2] = np.sin(pos / (10000 ** (i2 / D_MODEL)))
    enc[:, 1::2] = np.cos(pos / (10000 ** (i2 / D_MODEL)))
    return enc


def layer_norm(x: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """LayerNorm over the last axis with biased variance, as CATT defines it."""
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return g * (x - mu) / np.sqrt(var + eps) + b


def reference_forward(w: dict[str, np.ndarray], ids: np.ndarray, pad_id: int = 0) -> np.ndarray:
    """NumPy forward pass of CATT-EO: ids [B, T] -> logits [B, T, 18]."""
    B, T = ids.shape
    x = w["tok_emb"][ids] + sinusoid(T)[None]
    valid = ids != pad_id
    mask = valid[:, None, :, None] & valid[:, None, None, :]  # [B,1,T,T]
    dh = D_MODEL // N_HEAD
    for l in range(N_LAYERS):
        def heads(t: np.ndarray) -> np.ndarray:
            return t.reshape(B, T, N_HEAD, dh).transpose(0, 2, 1, 3)
        q, k, v = (heads(x @ w[f"l{l}.attn.w_{n}"]) for n in "qkv")
        score = q @ k.transpose(0, 1, 3, 2) / np.sqrt(dh)
        score = np.where(mask, score, -10000.0)
        score = np.exp(score - score.max(-1, keepdims=True))
        score /= score.sum(-1, keepdims=True)
        att = (score @ v).transpose(0, 2, 1, 3).reshape(B, T, D_MODEL) @ w[f"l{l}.attn.w_o"]
        x = layer_norm(x + att, w[f"l{l}.norm1.gamma"], w[f"l{l}.norm1.beta"])
        h = np.maximum(0, x @ w[f"l{l}.ffn.w1"] + w[f"l{l}.ffn.b1"]) @ w[f"l{l}.ffn.w2"] + w[f"l{l}.ffn.b2"]
        x = layer_norm(x + h, w[f"l{l}.norm2.gamma"], w[f"l{l}.norm2.beta"])
    return x @ w["cls.w"] + w["cls.b"]


def onnx_forward(onnx_dir: Path, ids: np.ndarray, pad_id: int = 0) -> np.ndarray:
    """The released ONNX pipeline's logits, for verification."""
    valid = ids != pad_id
    mask = valid[:, None, :, None] & valid[:, None, None, :]
    enc = ort.InferenceSession(str(onnx_dir / "encoder.onnx"))
    dec = ort.InferenceSession(str(onnx_dir / "decoder.onnx"))
    h = enc.run(None, {"src": ids.astype(np.int64), "src_mask": mask})[0]
    return dec.run(None, {"enc_src": h})[0]


def verify(w: dict[str, np.ndarray], onnx_dir: Path) -> None:
    """Fail loudly unless the named weights reproduce onnxruntime's output."""
    rng = np.random.default_rng(0)
    ids = rng.integers(3, 40, size=(2, 57))   # letters 3..39 + spaces
    ids[1, 40:] = 0                            # second row padded
    ref, got = onnx_forward(onnx_dir, ids), reference_forward(w, ids)
    valid = ids != 0
    diff = float(np.abs(ref - got)[valid].max())
    same = bool((ref.argmax(-1) == got.argmax(-1))[valid].all())
    print(f"verify: max |logit diff| = {diff:.2e}, argmax identical = {same}")
    if not same or diff > 1e-3:
        raise SystemExit("weight mapping does NOT reproduce the ONNX model")


def quantize_uint8(a: np.ndarray) -> tuple[np.ndarray, dict]:
    """tfjs per-tensor affine uint8: value = q * scale + min."""
    lo, hi = float(a.min()), float(a.max())
    scale = (hi - lo) / 255 if hi > lo else 1.0
    q = np.clip(np.round((a - lo) / scale), 0, 255).astype(np.uint8)
    return q, {"dtype": "uint8", "min": lo, "scale": scale}


def write_tfjs(w: dict[str, np.ndarray], out: Path, dtype: str, shard_mb: int = 4) -> None:
    """Write weights_manifest.json + binary shards in tfjs's weights format."""
    out.mkdir(parents=True, exist_ok=True)
    specs, blobs = [], []
    for name, a in w.items():
        spec = {"name": name, "shape": list(a.shape), "dtype": "float32"}
        # vectors (biases, norms) stay float32: tiny, and precision-sensitive
        if dtype == "uint8" and a.ndim == 2:
            q, spec["quantization"] = quantize_uint8(a)
            blobs.append(q.tobytes())
        elif dtype == "float16" and a.ndim == 2:
            spec["quantization"] = {"dtype": "float16"}
            blobs.append(a.astype(np.float16).tobytes())
        else:
            blobs.append(a.astype("<f4").tobytes())
        specs.append(spec)
    data = b"".join(blobs)
    size = shard_mb * 1024 * 1024
    paths = []
    for i in range(0, len(data), size):
        p = f"group1-shard{i // size + 1}of{(len(data) + size - 1) // size}.bin"
        (out / p).write_bytes(data[i:i + size])
        paths.append(p)
    manifest = {
        "format": "catt-eo-weights",
        "config": {"d_model": D_MODEL, "n_head": N_HEAD, "n_layers": N_LAYERS,
                   "max_len": MAX_LEN, "n_classes": int(w["cls.b"].shape[0])},
        "weightsManifest": [{"paths": paths, "weights": specs}],
    }
    (out / "weights_manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"wrote {len(data) / 1e6:.1f} MB in {len(paths)} shards to {out}")


def main() -> None:
    """Convert, verify, write."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx-dir", required=True, type=Path, help="dir with encoder.onnx + decoder.onnx (EO)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--dtype", choices=["float32", "float16", "uint8"], default="uint8")
    args = ap.parse_args()
    w = load_named_weights(args.onnx_dir)
    verify(w, args.onnx_dir)
    write_tfjs(w, args.out, args.dtype)


if __name__ == "__main__":
    main()
