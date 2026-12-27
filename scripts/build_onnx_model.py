"""Build the extension's CATT model: a clean, fused ONNX graph, int8 weights.

CATT (https://github.com/abjadai/catt, Apache-2.0) "EO" is a 6-layer post-norm
transformer encoder (d_model 512, 16 heads, FFN 2048, ReLU, sinusoidal
positions, LayerNorm eps 1e-12) + one Linear(512 -> 18). Its released ONNX
(opset 11) spells attention and LayerNorm out as dozens of small ops and
takes a [B,1,T,T] bool mask; profiling it in onnxruntime put ~half the time
in mask filling (Where), Softmax and the attention matmuls.

This script reads the released weights and writes the SAME function as one
graph built from fused kernels:
  * one packed QKV MatMul per layer + com.microsoft.MultiHeadAttention with a
    [B,T] key-padding mask (mask_filter_value -10000, as CATT uses),
  * ONNX LayerNormalization (opset 17),
  * positions computed in-graph, mask derived in-graph from the ids,
  * ArgMax in-graph: input int32 ids [B,T] -> output int32 classes [B,T],
so the browser only passes ids in and class ids out.

Weights are then dynamically quantised to int8 (onnxruntime.quantization).
Both steps are VERIFIED, not assumed: the fp32 graph must match a NumPy
reference forward pass, which must match the released ONNX (argmax identical
on every non-pad token); the int8 graph's argmax agreement is reported, and
end-to-end accuracy is checked separately with `npm run eval`.

Usage (pip install onnx onnxruntime numpy):
    curl -LO https://github.com/abjadai/catt/releases/download/v2/eo_model_onnx.zip
    unzip eo_model_onnx.zip -d eo
    python scripts/build_onnx_model.py --onnx-dir eo --out model/catt_eo_int8.onnx
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic

D_MODEL, N_HEAD, N_LAYERS, D_FF = 512, 16, 6, 2048
PER_LAYER = ["attn.w_q", "attn.w_k", "attn.w_v", "attn.w_o", "ffn.w1", "ffn.w2"]
LN_EPS = 1e-12
MASK_FILL = -10000.0
PAD_ID = 0


def load_named_weights(onnx_dir: Path) -> dict[str, np.ndarray]:
    """Read encoder + classifier initialisers and give every tensor a stable name.

    The released export inlines the projections as anonymous MatMul
    initialisers; they are named from their order inside each layer
    (q, k, v, out, ffn1, ffn2) and the mapping is checked by verify_reference.
    """
    enc = onnx.load(str(onnx_dir / "encoder.onnx"))
    inits = {t.name: numpy_helper.to_array(t) for t in enc.graph.initializer}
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
    """CATT's positional table: even dims sin, odd dims cos."""
    pos = np.arange(n, dtype=np.float32)[:, None]
    i2 = np.arange(0, D_MODEL, 2, dtype=np.float32)
    enc = np.zeros((n, D_MODEL), dtype=np.float32)
    enc[:, 0::2] = np.sin(pos / (10000 ** (i2 / D_MODEL)))
    enc[:, 1::2] = np.cos(pos / (10000 ** (i2 / D_MODEL)))
    return enc


def layer_norm(x: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    """LayerNorm over the last axis with biased variance, as CATT defines it."""
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return g * (x - mu) / np.sqrt(var + LN_EPS) + b


def reference_forward(w: dict[str, np.ndarray], ids: np.ndarray) -> np.ndarray:
    """NumPy forward pass of CATT-EO: ids [B, T] -> logits [B, T, 18]."""
    B, T = ids.shape
    x = w["tok_emb"][ids] + sinusoid(T)[None]
    valid = ids != PAD_ID
    mask = valid[:, None, :, None] & valid[:, None, None, :]  # [B,1,T,T]
    dh = D_MODEL // N_HEAD
    for l in range(N_LAYERS):
        def heads(t: np.ndarray) -> np.ndarray:
            return t.reshape(B, T, N_HEAD, dh).transpose(0, 2, 1, 3)
        q, k, v = (heads(x @ w[f"l{l}.attn.w_{n}"]) for n in "qkv")
        score = np.where(mask, q @ k.transpose(0, 1, 3, 2) / np.sqrt(dh), MASK_FILL)
        score = np.exp(score - score.max(-1, keepdims=True))
        score /= score.sum(-1, keepdims=True)
        att = (score @ v).transpose(0, 2, 1, 3).reshape(B, T, D_MODEL) @ w[f"l{l}.attn.w_o"]
        x = layer_norm(x + att, w[f"l{l}.norm1.gamma"], w[f"l{l}.norm1.beta"])
        h = np.maximum(0, x @ w[f"l{l}.ffn.w1"] + w[f"l{l}.ffn.b1"]) @ w[f"l{l}.ffn.w2"] + w[f"l{l}.ffn.b2"]
        x = layer_norm(x + h, w[f"l{l}.norm2.gamma"], w[f"l{l}.norm2.beta"])
    return x @ w["cls.w"] + w["cls.b"]


def released_forward(onnx_dir: Path, ids: np.ndarray) -> np.ndarray:
    """The released two-file ONNX pipeline's logits."""
    valid = ids != PAD_ID
    mask = valid[:, None, :, None] & valid[:, None, None, :]
    enc = ort.InferenceSession(str(onnx_dir / "encoder.onnx"))
    dec = ort.InferenceSession(str(onnx_dir / "decoder.onnx"))
    h = enc.run(None, {"src": ids.astype(np.int64), "src_mask": mask})[0]
    return dec.run(None, {"enc_src": h})[0]


def build_graph(w: dict[str, np.ndarray]) -> onnx.ModelProto:
    """Write CATT-EO as a fused ONNX graph: int32 ids [B,T] -> int32 classes [B,T]."""
    inits: list[onnx.TensorProto] = []
    nodes: list[onnx.NodeProto] = []

    def const(name: str, arr: np.ndarray) -> str:
        inits.append(numpy_helper.from_array(np.asarray(arr), name))
        return name

    def node(op: str, inputs: list[str], out: str, domain: str = "", **attrs) -> str:
        nodes.append(helper.make_node(op, inputs, [out], name=out, domain=domain, **attrs))
        return out

    # key-padding mask [B,T] int32 (1 = real token) for MultiHeadAttention
    is_pad = node("Equal", ["ids", const("pad_id", np.array(PAD_ID, np.int32))], "is_pad")
    keep = node("Not", [is_pad], "keep")
    kpm = node("Cast", [keep], "key_padding_mask", to=TensorProto.INT32)

    # token embedding + sinusoidal positions computed for this T
    emb = node("Gather", [const("tok_emb", w["tok_emb"]), "ids"], "emb")
    shape = node("Shape", ["ids"], "ids_shape")
    T = node("Gather", [shape, const("one_i64", np.array(1, np.int64))], "T")
    pos_i = node("Range", [const("zero_i64", np.array(0, np.int64)), T,
                           const("step_i64", np.array(1, np.int64))], "pos_i")
    pos = node("Cast", [pos_i], "pos", to=TensorProto.FLOAT)
    pos_col = node("Unsqueeze", [pos, const("ax1", np.array([1], np.int64))], "pos_col")
    inv_freq = 1.0 / (10000 ** (np.arange(0, D_MODEL, 2, dtype=np.float32) / D_MODEL))
    ang = node("Mul", [pos_col, const("inv_freq", inv_freq[None, :].astype(np.float32))], "ang")  # [T,256]
    s = node("Unsqueeze", [node("Sin", [ang], "sin"), const("ax2", np.array([2], np.int64))], "sin3")
    c = node("Unsqueeze", [node("Cos", [ang], "cos"), const("ax2b", np.array([2], np.int64))], "cos3")
    pe = node("Reshape", [node("Concat", [s, c], "sincos", axis=2),
                          const("pe_shape", np.array([-1, D_MODEL], np.int64))], "posenc")  # [T,512] interleaved
    x = node("Add", [emb, pe], "x0")

    for l in range(N_LAYERS):
        p = f"l{l}."
        wqkv = np.concatenate([w[p + "attn.w_q"], w[p + "attn.w_k"], w[p + "attn.w_v"]], axis=1)
        qkv = node("MatMul", [x, const(p + "wqkv", wqkv)], p + "qkv")
        q, k, v = p + "q", p + "k", p + "v"
        nodes.append(helper.make_node("Split", [qkv, const(p + "split", np.array([D_MODEL] * 3, np.int64))],
                                      [q, k, v], name=p + "split", axis=2))
        att = node("MultiHeadAttention", [q, k, v, "", kpm], p + "mha", domain="com.microsoft",
                   num_heads=N_HEAD, mask_filter_value=MASK_FILL)
        att = node("MatMul", [att, const(p + "wo", w[p + "attn.w_o"])], p + "att_out")
        x = node("LayerNormalization", [node("Add", [x, att], p + "res1"),
                                        const(p + "ln1.g", w[p + "norm1.gamma"]),
                                        const(p + "ln1.b", w[p + "norm1.beta"])], p + "ln1", axis=-1, epsilon=LN_EPS)
        h = node("MatMul", [x, const(p + "w1", w[p + "ffn.w1"])], p + "ff1")
        h = node("Relu", [node("Add", [h, const(p + "b1", w[p + "ffn.b1"])], p + "ff1b")], p + "relu")
        h = node("Add", [node("MatMul", [h, const(p + "w2", w[p + "ffn.w2"])], p + "ff2"),
                         const(p + "b2", w[p + "ffn.b2"])], p + "ff2b")
        x = node("LayerNormalization", [node("Add", [x, h], p + "res2"),
                                        const(p + "ln2.g", w[p + "norm2.gamma"]),
                                        const(p + "ln2.b", w[p + "norm2.beta"])], p + "ln2", axis=-1, epsilon=LN_EPS)

    logits = node("Add", [node("MatMul", [x, const("cls.w", w["cls.w"])], "cls_mm"),
                          const("cls.b", w["cls.b"])], "logits")
    cls = node("ArgMax", [logits], "cls_i64", axis=-1, keepdims=0)
    node("Cast", [cls], "classes", to=TensorProto.INT32)

    graph = helper.make_graph(
        nodes, "catt_eo",
        [helper.make_tensor_value_info("ids", TensorProto.INT32, ["batch", "len"])],
        [helper.make_tensor_value_info("classes", TensorProto.INT32, ["batch", "len"]),
         helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", "len", int(w["cls.b"].shape[0])])],
        inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17),
                                                    helper.make_opsetid("com.microsoft", 1)])
    model.ir_version = 8
    model.producer_name = "tashkeel/scripts/build_onnx_model.py"
    onnx.checker.check_model(model)
    return model


def test_ids(rng: np.random.Generator) -> np.ndarray:
    """A padded batch of plausible ids (letters 4..40, spaces 3)."""
    ids = rng.integers(3, 41, size=(3, 77)).astype(np.int32)
    ids[1, 50:] = PAD_ID
    ids[2, 20:] = PAD_ID
    return ids


def agreement(a: np.ndarray, b: np.ndarray, ids: np.ndarray) -> float:
    """Fraction of non-pad tokens whose class (argmax) agrees."""
    valid = ids != PAD_ID
    return float((a.argmax(-1) == b.argmax(-1))[valid].mean())


def main() -> None:
    """Build, verify and quantise the model."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx-dir", required=True, type=Path, help="dir with the released encoder.onnx + decoder.onnx")
    ap.add_argument("--out", required=True, type=Path, help="output .onnx (int8)")
    ap.add_argument("--fp32-out", type=Path, default=None, help="also keep the fp32 fused graph here")
    args = ap.parse_args()

    w = load_named_weights(args.onnx_dir)
    ids = test_ids(np.random.default_rng(0))
    valid = ids != PAD_ID

    # 1. named weights + NumPy forward == released ONNX
    ref = reference_forward(w, ids)
    rel = released_forward(args.onnx_dir, ids)
    d = float(np.abs(ref - rel)[valid].max())
    print(f"reference vs released: max |diff| {d:.2e}, argmax agreement {agreement(ref, rel, ids):.4f}")
    if d > 1e-3 or agreement(ref, rel, ids) < 1.0:
        raise SystemExit("weight mapping does NOT reproduce the released model")

    # 2. fused graph == reference
    model = build_graph(w)
    with tempfile.TemporaryDirectory() as tmp:
        fp32 = args.fp32_out or Path(tmp) / "fp32.onnx"
        onnx.save(model, fp32)
        got = ort.InferenceSession(str(fp32)).run(["logits"], {"ids": ids})[0]
        d = float(np.abs(ref - got)[valid].max())
        print(f"fused fp32 vs reference: max |diff| {d:.2e}, argmax agreement {agreement(ref, got, ids):.4f}")
        if d > 1e-3 or agreement(ref, got, ids) < 1.0:
            raise SystemExit("fused graph does NOT match the reference forward pass")

        # 3. int8 weights (MatMuls only; attention, norms, embedding stay fp32)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        quantize_dynamic(fp32, args.out, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"],
                         extra_options={"DefaultTensorType": TensorProto.FLOAT})
    q = ort.InferenceSession(str(args.out)).run(["logits"], {"ids": ids})[0]
    print(f"int8 vs reference: argmax agreement {agreement(ref, q, ids):.4f} on random ids "
          f"(run `npm run eval` for accuracy on real text)")
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
