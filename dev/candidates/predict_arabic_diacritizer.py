"""Produce predictions from the `arabic-diacritizer` PyPI package (MIT).

A BiLSTM + attention model trained on Tashkeela, with an optional exact-match
sentence cache (a lookup table of its training sentences). Both modes are
scored, since the cache can only help on text it has memorised.

Setup:  pip install torch arabic-diacritizer
Usage:  python dev/candidates/predict_arabic_diacritizer.py [--no-cache]

Writes eval/predictions/arabic_diacritizer[_nocache]/<set>.txt.
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

from diacritize import Diacritizer  # type: ignore

EVAL_DIR = Path(__file__).resolve().parents[2] / "eval"
SETS = ["learner_msa", "wikinews_test", "catt_test"]
STRIP_RE = re.compile("[\u064b-\u0652\u0670\u0640]")


def read_lines(path: Path) -> list[str]:
    """Read a line-per-sentence file, keeping blank lines so files stay parallel."""
    lines = path.read_text(encoding="utf-8").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def main() -> None:
    """Run the package over every test set and write predictions."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-cache", action="store_true", help="model only, skip the sentence cache")
    ap.add_argument("--sets", nargs="*", default=SETS)
    args = ap.parse_args()

    model = Diacritizer.from_pretrained(no_cache=args.no_cache)
    name = "arabic_diacritizer" + ("_nocache" if args.no_cache else "")
    out_dir = EVAL_DIR / "predictions" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    for set_name in args.sets:
        t0 = time.time()
        lines = [STRIP_RE.sub("", line) for line in read_lines(EVAL_DIR / "data" / f"{set_name}.txt")]
        outputs = [model.diacritize(line).replace("\n", " ") if line.strip() else "" for line in lines]
        (out_dir / f"{set_name}.txt").write_text("\n".join(outputs) + "\n", encoding="utf-8")
        print(f"{name}: {set_name} predicted in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
