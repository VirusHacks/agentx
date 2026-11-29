"""Render train/lambda_sweep.json as train/lambda_sweep.html (4 panels, shared lambda axis).

    python train/plot_lambda_sweep.py

Rows: score, wrong commits per 300 requests. Columns: with the p >= 0.05 floor, without it.
Series: dev (line), 5-fold CV (band = fold mean +- 1 sd; the mean equals the dev score because nothing
is fitted on dev), stress-5..7 average, synthetic 10,000 (reference). The page template (palette, hover
tooltips, table view, dark mode) is train/lambda_sweep_template.html; the data is inlined into it.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    with open(ROOT / "train" / "lambda_sweep.json", encoding="utf-8") as fh:
        data = json.load(fh)
    template = (ROOT / "train" / "lambda_sweep_template.html").read_text(encoding="utf-8")
    (ROOT / "train" / "lambda_sweep.html").write_text(template.replace("__DATA__", json.dumps(data)),
                                                      encoding="utf-8")
    print("wrote train/lambda_sweep.html")


if __name__ == "__main__":
    main()
