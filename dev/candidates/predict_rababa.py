"""Produce Rababa (CBHG) predictions for the eval test sets.

Rababa (https://github.com/interscript/rababa) ships a CBHG diacritizer based
on almodhfer/Arabic_Diacritization, trained on Tashkeela. Its released ONNX
export is run here with onnxruntime, re-implementing the small pre/post
processing of the library's Ruby/Python runtime:
  - keep only Arabic letters + space (its "valid_arabic_cleaners"),
  - encode with its fixed input alphabet (pad "P" = 0),
  - argmax over 17 classes: pad, the 15 haraqat combinations, start symbol.

Setup (outside this repo):
    curl -LO https://github.com/secryst/rababa-models/releases/download/0.1/diacritization_model_arabic.onnx
    pip install onnxruntime numpy

Usage:
    python dev/candidates/predict_rababa.py --model PATH/diacritization_model_arabic.onnx

Writes eval/predictions/rababa_cbhg/<set>.txt.
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

EVAL_DIR = Path(__file__).resolve().parents[2] / "eval"
SETS = ["learner_msa", "wikinews_test", "catt_test"]
STRIP_RE = re.compile("[\u064b-\u0652\u0670\u0640]")

# From rababa's ArabicEncoderWithStartSymbol (python/arabic/util/text_encoders.py).
INPUT_CHARS = list("بض.غىهظخة؟:طس،؛فندؤلوئآك-يذاصشحزءمأجإ ترقعث")
INPUT_TO_ID = {c: i + 1 for i, c in enumerate(INPUT_CHARS)}  # 0 is the pad "P"
TARGETS = ["", "", "\u064e", "\u064b", "\u064f", "\u064c", "\u0650", "\u064d", "\u0652", "\u0651",
           "\u0651\u064e", "\u0651\u064b", "\u0651\u064f", "\u0651\u064c", "\u0651\u0650", "\u0651\u064d", ""]
# index 0 = pad, 1..15 = ALL_POSSIBLE_HARAQAT in order, 16 = start symbol "s"
VALID = set("ىعظحرسيشضق ثلصطكآماإهزءأفؤغجئدةخوبذتن")
MAX_LEN = 200   # the model's configured max_len
BATCH = 32      # the ONNX export has a fixed batch dimension


def read_lines(path: Path) -> list[str]:
    """Read a line-per-sentence file, keeping blank lines so files stay parallel."""
    lines = path.read_text(encoding="utf-8").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def clean(text: str) -> str:
    """Rababa's cleaner: Arabic letters and spaces only, whitespace collapsed."""
    kept = "".join(c for c in STRIP_RE.sub("", text) if c in VALID)
    return " ".join(kept.split())


def windows(text: str, size: int = MAX_LEN) -> list[str]:
    """Split text into pieces of at most `size` chars, breaking at spaces."""
    words, pieces, cur = text.split(" "), [], ""
    for w in words:
        cand = f"{cur} {w}" if cur else w
        if len(cand) <= size:
            cur = cand
        else:
            if cur:
                pieces.append(cur)
            cur = w[:size]
    if cur:
        pieces.append(cur)
    return pieces


def predict_pieces(sess: ort.InferenceSession, pieces: list[str]) -> list[str]:
    """Diacritize pieces in fixed-size batches (sorted by length, longest first)."""
    order = sorted(range(len(pieces)), key=lambda i: -len(pieces[i]))
    out: list[str] = [""] * len(pieces)
    for b in range(0, len(order), BATCH):
        idx = order[b:b + BATCH]
        seqs = [[INPUT_TO_ID[c] for c in pieces[i]] for i in idx]
        width = max(1, max(len(s) for s in seqs))
        src = np.zeros((BATCH, width), dtype=np.int64)
        lengths = np.ones((BATCH,), dtype=np.int64)  # dummy rows: length 1
        for r, s in enumerate(seqs):
            src[r, :len(s)] = s
            lengths[r] = max(1, len(s))
        cls = sess.run(None, {"src": src, "lengths": lengths})[0].argmax(-1)
        for r, i in enumerate(idx):
            out[i] = "".join(c + (TARGETS[cls[r, k]] if c != " " else "")
                             for k, c in enumerate(pieces[i]))
    return out


def main() -> None:
    """Run Rababa over every test set and write predictions."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--sets", nargs="*", default=SETS)
    args = ap.parse_args()

    sess = ort.InferenceSession(str(args.model))
    out_dir = EVAL_DIR / "predictions" / "rababa_cbhg"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.sets:
        t0 = time.time()
        lines = read_lines(EVAL_DIR / "data" / f"{name}.txt")
        line_pieces = [windows(clean(line)) for line in lines]
        flat = [p for ps in line_pieces for p in ps]
        preds = iter(predict_pieces(sess, flat))
        outputs = [" ".join(next(preds) for _ in ps) for ps in line_pieces]
        (out_dir / f"{name}.txt").write_text("\n".join(outputs) + "\n", encoding="utf-8")
        print(f"rababa_cbhg: {name} predicted in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
