"""Produce CATT predictions for the eval test sets.

CATT (Character-based Arabic Tashkeel Transformer, Apache-2.0,
https://github.com/abjadai/catt) is run from its released ONNX exports with
onnxruntime, using the CATT repo's own ONNX inference code, so no PyTorch is
needed.

Setup (outside this repo):
    git clone --depth 1 https://github.com/abjadai/catt.git
    curl -LO https://github.com/abjadai/catt/releases/download/v2/eo_model_onnx.zip
    curl -LO https://github.com/abjadai/catt/releases/download/v2/ed_model_onnx.zip
    unzip eo_model_onnx.zip -d eo && unzip ed_model_onnx.zip -d ed
    pip install onnxruntime numpy tqdm

Usage:
    python dev/candidates/predict_catt.py --catt-repo PATH --model-dir PATH/eo --kind eo
    python dev/candidates/predict_catt.py --catt-repo PATH --model-dir PATH/ed --kind ed

Writes eval/predictions/catt_<kind>/<set>.txt (or --name), one output line per
input line. An int8 encoder (onnxruntime.quantization.quantize_dynamic) can be
evaluated by pointing --model-dir at it with e.g. --name catt_eo_int8.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[2] / "eval"
SETS = ["learner_msa", "wikinews_test", "catt_test"]
# Same marks eval/metrics.mjs strips to build the undiacritized input.
STRIP_RE = re.compile("[\u064b-\u0652\u0670\u0640]")


def read_lines(path: Path) -> list[str]:
    """Read a line-per-sentence file, keeping blank lines so files stay parallel."""
    lines = path.read_text(encoding="utf-8").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def windows(text: str, size: int) -> list[str]:
    """Split text into pieces of at most `size` chars, breaking at spaces.

    CATT's positional encoding covers 1024 positions (incl. BOS/EOS), so long
    paragraphs are split, as the extension would have to.
    """
    pieces, cur = [], ""
    for w in text.split(" "):
        cand = f"{cur} {w}" if cur else w
        if len(cand) <= size:
            cur = cand
        else:
            if cur:
                pieces.append(cur)
            cur = w[:size]
    if cur:
        pieces.append(cur)
    return pieces or [""]


def main() -> None:
    """Run the chosen CATT variant over every test set and write predictions."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catt-repo", required=True, type=Path, help="clone of abjadai/catt")
    ap.add_argument("--model-dir", required=True, type=Path, help="dir holding encoder.onnx + decoder.onnx")
    ap.add_argument("--kind", choices=["eo", "ed"], required=True, help="encoder-only or encoder-decoder")
    ap.add_argument("--sets", nargs="*", default=SETS)
    ap.add_argument("--name", help="predictions dir name (default: catt_<kind>)")
    ap.add_argument("--window", type=int, default=1000, help="max chars per model call")
    args = ap.parse_args()

    sys.path.insert(0, str(args.catt_repo))
    from catt_models_onnx import CATTEncoderDecoder, CATTEncoderOnly  # type: ignore

    cls = CATTEncoderOnly if args.kind == "eo" else CATTEncoderDecoder
    model = cls(encoder_path=str(args.model_dir / "encoder.onnx"),
                decoder_path=str(args.model_dir / "decoder.onnx"))

    name_ = args.name or f"catt_{args.kind}"
    out_dir = EVAL_DIR / "predictions" / name_
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.sets:
        lines = [STRIP_RE.sub("", line) for line in read_lines(EVAL_DIR / "data" / f"{name}.txt")]
        line_pieces = [windows(line, args.window) for line in lines]
        flat = [p for ps in line_pieces for p in ps]
        t0 = time.time()
        # CATT drops non-Arabic characters itself; the scorer aligns by word.
        preds = iter(model.do_tashkeel_batch(flat, batch_size=16, verbose=False))
        outputs = [" ".join(next(preds) for _ in ps) for ps in line_pieces]
        (out_dir / f"{name}.txt").write_text("\n".join(o.replace("\n", " ") for o in outputs) + "\n",
                                             encoding="utf-8")
        print(f"{name_}: {name} predicted in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
