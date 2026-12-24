"""Run paired DiT ablations on the archived L50 windows."""
from anchortrendflow.paths import ROOT, PAPER, BASELINE, DATA_L50
import json
import argparse
import subprocess
import sys
import numpy as np
import pandas as pd

VARIANTS = {
    "history_attention": ["--history-attention"],
    "offset_velocity": ["--offset-velocity"],
    "velocity_attention": ["--offset-velocity", "--history-attention"],
    "anchor_loss": ["--anchor-penalty", "1"],
    "anchor_velocity": ["--offset-velocity", "--anchor-penalty", "1"],
}

def summarize(output, variant):
    rows = []
    label_name = "attention" if variant == "history_attention" else variant
    for run in sorted(output.glob("H*_seed*/run.json")):
        r = json.loads(run.read_text())
        old_dir = BASELINE / "runs" / f"L50_H{r['future_length']}_seed{r['seed']}"
        for split in ("val", "test"):
            with np.load(run.parent / f"{split}_predictions.npz") as new, np.load(old_dir / f"{split}_predictions.npz") as old:
                for key in ("battery_id", "origin_cycle", "target_cycles", "reference"):
                    np.testing.assert_array_equal(new[key], old[key])
                row = dict(H=r["future_length"], seed=r["seed"], split=split, windows=len(new["reference"]))
                for label, data in (("base", old), (label_name, new)):
                    error = 100 * (np.median(data["samples"], axis=0) - data["reference"])
                    row[f"{label}_rmse"] = np.sqrt(np.mean(error**2))
                    row[f"{label}_mae"] = np.mean(np.abs(error))
                np.testing.assert_allclose(row[f"{label_name}_rmse"],r["metrics"][split]["soh_rmse_percentage_points"])
                rows.append(row)
    frame = pd.DataFrame(rows)
    tables = PAPER / "tables" if variant == "history_attention" else output
    tables.mkdir(parents=True, exist_ok=True)
    prefix = "history_attention_" if variant == "history_attention" else ""
    frame.to_csv(tables / f"{prefix}paired_metrics.csv", index=False)
    summary = frame.groupby(["split","H"])[["base_rmse",f"{label_name}_rmse","base_mae",f"{label_name}_mae"]].mean()
    summary.to_csv(tables / f"{prefix}comparison.csv")
    print(summary.loc["val"].round(4).to_string(), flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, default="history_attention")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    parent = PAPER / "runs" if args.variant == "history_attention" else ROOT / "archive/pilots"
    OUT = parent / args.variant
    for h in (40,30,20,10):
        for seed in args.seeds:
            run = OUT / f"H{h}_seed{seed}"
            if (run/"run.json").exists():
                continue
            command = [sys.executable, str(ROOT/"scripts/legacy/train_calce.py"), "--data-root",str(DATA_L50),
                    *VARIANTS[args.variant],"--flow-source","reference_transport","--horizon",str(h),
                    "--epochs","500","--draws","10","--seed",str(seed),"--output",str(run)]
            print(f"Training H={h} seed={seed}",flush=True)
            run.mkdir(parents=True, exist_ok=True)
            with (run / "train.log").open("w", encoding="utf-8") as log:
                subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        summarize(OUT, args.variant)

