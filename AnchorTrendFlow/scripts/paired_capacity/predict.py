"""Read one CS2 cell's chronological Excel files and print SOH forecasts in percent."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from anchortrendflow.data.capacity import read_history
from anchortrendflow.experiments.capacity import PAIRED_OUT, predict_capacity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbooks", nargs="+", type=Path, help="oldest first, one cell")
    parser.add_argument("--run", type=Path, default=PAIRED_OUT / "selected/H40_seed0")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--csv", type=Path, help="Optional output file, in SOH percent")
    args = parser.parse_args()
    if args.device == "cpu" or (args.device is None and not torch.cuda.is_available()):
        torch.set_num_threads(min(4, torch.get_num_threads()))
    cfg = json.loads((args.run / "run.json").read_text(encoding="utf-8"))["config"]
    q, total = read_history(args.workbooks, paired=cfg.get("paired_curves", False))
    samples = predict_capacity(args.run, q, total, args.device)[:, 0] * 100.
    frame = pd.DataFrame(np.percentile(samples, [10, 50, 90], axis=0).T,
                         columns=["p10_pct", "median_pct", "p90_pct"])
    frame.insert(0, "lead", np.arange(1, len(frame)+1))
    print(frame.round(5).to_string(index=False))
    if args.csv:
        args.csv.parent.mkdir(exist_ok=True, parents=True)
        frame.to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
