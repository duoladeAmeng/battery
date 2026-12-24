"""Paired AnchorTrendFlow ablations on the archived CALCE L50 windows."""
import argparse
from contextlib import redirect_stdout
from functools import lru_cache
import json

import pandas as pd

from anchortrendflow.paths import DATA_L50, PAPER
from anchortrendflow.training import load_windows, main as train

VARIANTS = {
    "base": [],
    "anchor": ["--anchor-penalty", "1"],
    "scale": ["--offset-velocity"],
    "both": ["--offset-velocity", "--anchor-penalty", "1"],
    "support": ["--offset-velocity"],
    "support_loss": [],
}

RUN_DIRS = {
    "base": "original",
    "scale": "velocity_scale",
    "anchor": "anchor_fixed",
    "both": "velocity_anchor_fixed",
    "support": "velocity_anchor_adaptive",
    "support_loss": "anchor_adaptive",
    "history_attention": "history_attention",
}


def support_weight(horizon):
    """Heuristic for sparse, overlapping training windows on this stride-one dataset."""
    counts = pd.read_csv(DATA_L50 / "processed/window_counts.csv", index_col="split")
    return max(1.0, 10 * horizon / int(counts.at["train", str(horizon)]))


def run_folder(method, horizon, seed):
    # Share identical training runs while keeping all selected weights together.
    if method in ("both", "support_loss") and support_weight(horizon) == 1:
        method = "support" if method == "both" else "anchor"
    return PAPER / "runs" / RUN_DIRS[method] / f"H{horizon}_seed{seed}"


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", choices=VARIANTS, nargs="+", default=list(VARIANTS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--horizons", type=int, nargs="+", default=[40, 30, 20, 10])
    args = parser.parse_args()
    cached = lru_cache(maxsize=3)(load_windows)
    for horizon in args.horizons:
        for seed in args.seeds:
            for variant in args.variants:
                folder = run_folder(variant, horizon, seed)
                record = folder / "run.json"
                if not record.exists():
                    folder.mkdir(parents=True, exist_ok=True)
                    command = ["--data-root", str(DATA_L50),
                               "--horizon", str(horizon), "--seed", str(seed),
                               "--flow-source", "reference_transport", "--cuda-graph",
                               "--epochs", "500", "--draws", "10", "--batch-size", "32",
                               "--output", str(folder), *VARIANTS[variant]]
                    if variant in ("support", "support_loss"):
                        command.extend(["--anchor-penalty", str(support_weight(horizon))])
                    print(f"Training H={horizon} seed={seed} {variant}", flush=True)
                    with (folder / "train.log").open("w", encoding="utf-8") as stream:
                        with redirect_stdout(stream):
                            train(command, cached)
                run_info = json.loads(record.read_text(encoding="utf-8"))
                val = run_info["metrics"]["val"]["soh_rmse_percentage_points"]
                print(f"H={horizon} seed={seed} {variant} validation RMSE {val:.5f}", flush=True)


if __name__ == "__main__":
    run()
