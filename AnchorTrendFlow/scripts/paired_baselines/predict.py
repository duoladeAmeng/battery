"""Read a single chronological CALCE history once and compare paired forecasts."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from anchortrendflow.data.capacity import read_history
from anchortrendflow.experiments import baselines as ref
from anchortrendflow.experiments import capacity as cap
from train_baselines import ATF, MASKED, PROFILES, EXTRA, POOLS, directory, predict_history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbooks", nargs="+", type=Path)
    parser.add_argument("--pool", choices=POOLS, default="shared")
    parser.add_argument("--horizon", type=int, choices=ref.HS, default=40)
    parser.add_argument("--seed", type=int, choices=ref.SEEDS, default=0)
    parser.add_argument("--mix", action="store_true", help="Include the two channel-fusion controls")
    parser.add_argument("--device", choices=["cpu", "cuda"],
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    q, total = read_history(args.workbooks, paired=True)
    models = [*PROFILES, ATF]
    if args.pool == "shared":
        models.append(MASKED)
    if args.mix:
        models.extend(EXTRA)
    frame = pd.DataFrame({"lead": np.arange(1, args.horizon+1)})
    for name in models:
        path = directory(args.pool, name, args.horizon, args.seed)
        if name in (ATF, MASKED):
            samples = cap.predict_capacity(path, q, total, args.device)
            pred = np.median(samples, axis=0)
        else:
            pred = predict_history(path, q, total, args.device)
        if pred.shape != (1, args.horizon) or not np.isfinite(pred).all():
            raise ValueError(f"Invalid forecast from {name}")
        frame[name] = pred[0] * 100
    print(frame.round(5).to_string(index=False))
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
