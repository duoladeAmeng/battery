"""Summarize matched non-gated CALCE 16-to-20, 500-epoch SOH experiments."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from anchortrendflow.paths import RESULTS_L16
import numpy as np


WORK = RESULTS_L16 / "runs"
TABLES = RESULTS_L16 / "tables"
FIGURES = RESULTS_L16 / "figures"
MODELS = ("soh", "multiscale_trend_zero_hf", "multiscale_level", "multiscale_trend")
LABELS = ("SOH only", "Multiscale\nHF zeroed", "Multiscale\nHF levels", "Multiscale\nHF levels + changes")


def run_path(model: str, seed: int) -> Path:
    suffix = "" if seed == 0 else f"_seed{seed}"
    return WORK / f"calce_rolling_{model}_L16_H20{suffix}_epoch500" / "run.json"


def main() -> None:
    rows = []
    for seed in range(3):
        for model in MODELS:
            run = json.loads(run_path(model, seed).read_text(encoding="utf-8"))
            for split in ("val", "test"):
                metric = run["metrics"][split]
                rows.append({"seed": seed, "model": model, "split": split,
                             "rmse_pp": metric["soh_rmse_percentage_points"],
                             "mae_pp": metric["soh_mae_percentage_points"]})
    csv_path = TABLES / "calce_multiscale_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    means = {}
    for split in ("val", "test"):
        for model in MODELS:
            group = [row for row in rows if row["split"] == split and row["model"] == model]
            means[f"{split}_{model}"] = {
                key: float(np.mean([row[key] for row in group]))
                for key in ("rmse_pp", "mae_pp")}
    (TABLES / "calce_multiscale_summary.json").write_text(
        json.dumps(means, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    for ax, key, name in zip(axes, ("rmse_pp", "mae_pp"), ("RMSE", "MAE")):
        for split, marker, color in (("val", "o", "#176b91"),
                                     ("test", "s", "#c54a3d")):
            for seed in range(3):
                values = [next(row[key] for row in rows if row["seed"] == seed
                               and row["model"] == model and row["split"] == split)
                          for model in MODELS]
                ax.plot(range(len(MODELS)), values, color=color, marker=marker, alpha=.7,
                        label=split if seed == 0 else None)
        ax.set_xticks(range(len(MODELS)), LABELS)
        ax.set(xlim=(-.2, len(MODELS) - .8), ylabel=f"SOH {name} (percentage points)",
               title=f"CALCE 16→20 {name}, 3 seeds")
        ax.grid(axis="y", alpha=.2)
        ax.legend(frameon=False)
    fig.savefig(FIGURES / "calce_multiscale_comparison.png", dpi=180)
    plt.close(fig)
    print(json.dumps(means, indent=2))


if __name__ == "__main__":
    main()
