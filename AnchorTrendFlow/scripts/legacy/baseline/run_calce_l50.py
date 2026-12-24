"""Run the original L50 baseline and collect all twelve run records."""
import argparse
import json
import subprocess
import sys

import pandas as pd

from anchortrendflow.paths import BASELINE, DATA_L50, ROOT

TABLES = BASELINE / "tables"


def summarize():
    rows=[]
    for path in sorted((BASELINE / "runs").glob("*/run.json")):
        r=json.loads(path.read_text(encoding="utf-8"))
        for split, m in r["metrics"].items():
            rows.append(dict(H=r["future_length"],seed=r["seed"],split=split,
                             windows=m["windows"],rmse=m["soh_rmse_percentage_points"],
                             mae=m["soh_mae_percentage_points"],
                             persistence_rmse=m["persistence_rmse_percentage_points"]))
    if rows:
        TABLES.mkdir(parents=True, exist_ok=True)
        frame=pd.DataFrame(rows)
        frame.to_csv(TABLES/"metrics_by_seed.csv",index=False)
        frame.groupby(["split","H"])[["rmse","mae","persistence_rmse"]].agg(["mean","std"]).to_csv(TABLES/"metrics_summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize", action="store_true", help="Read existing run records only")
    if parser.parse_args().summarize:
        summarize()
        return
    if not (DATA_L50 / "processed/protocol.json").exists():
        subprocess.run([sys.executable, str(ROOT / "scripts/data/prepare_calce_l50.py")],
                       cwd=ROOT, check=True)
    logs = BASELINE / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    for horizon in (10, 20, 30, 40):
        for seed in (0, 1, 2):
            name = f"L50_H{horizon}_seed{seed}"
            run = BASELINE / "runs" / name
            if (run / "run.json").exists():
                continue
            command = [sys.executable, str(ROOT / "scripts/legacy/train_calce.py"),
                       "--data-root", str(DATA_L50), "--horizon", str(horizon),
                       "--seed", str(seed), "--epochs", "500", "--draws", "10",
                       "--flow-source", "reference_transport", "--output", str(run)]
            print(f"Starting {name}", flush=True)
            with (logs / f"{name}.log").open("w", encoding="utf-8") as stream:
                subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
            summarize()
            print(f"Completed {name}", flush=True)


if __name__ == "__main__":
    main()
