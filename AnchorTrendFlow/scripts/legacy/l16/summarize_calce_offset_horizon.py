"""Summarize anchored-offset and horizon-conditioning CALCE pilot runs."""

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
MODELS = ("absolute", "offset", "offset+horizon")
LABELS = ("Absolute SOH", "Anchored offset", "Anchored offset\n+ horizon condition")


def directory(model: str, seed: int) -> Path:
    if model == "absolute":
        suffix = "" if seed == 0 else f"_seed{seed}"
        name = f"calce_rolling_multiscale_trend_L16_H20{suffix}_epoch500"
    else:
        prefix = "calce_offset_only" if model == "offset" else "calce_offset_horizon"
        name = f"{prefix}_L16_H20_seed{seed}_epoch500"
    return WORK / name


def main() -> None:
    rows = []
    curves = {}
    for model in MODELS:
        for seed in range(3):
            run = json.loads((directory(model, seed) / "run.json").read_text(encoding="utf-8"))
            for split in ("val", "test"):
                metric = run["metrics"][split]
                rows.append({"model": model, "seed": seed, "split": split,
                             "rmse_pp": metric["soh_rmse_percentage_points"],
                             "mae_pp": metric["soh_mae_percentage_points"]})
                curves[(model, seed, split)] = metric["per_horizon_rmse_percentage_points"]
    with (TABLES / "calce_offset_horizon_summary.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    means = {}
    for split in ("val", "test"):
        for model in MODELS:
            group = [r for r in rows if r["split"] == split and r["model"] == model]
            means[f"{split}_{model}"] = {
                metric: float(np.mean([r[metric] for r in group]))
                for metric in ("rmse_pp", "mae_pp")}
    (TABLES / "calce_offset_horizon_summary.json").write_text(
        json.dumps(means, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    for ax, metric, title in zip(axes, ("rmse_pp", "mae_pp"), ("RMSE", "MAE")):
        for split, color, marker in (("val", "#176b91", "o"),
                                     ("test", "#c54a3d", "s")):
            for seed in range(3):
                values = [next(r[metric] for r in rows if r["model"] == model
                               and r["split"] == split and r["seed"] == seed)
                          for model in MODELS]
                ax.plot(range(3), values, color=color, marker=marker, alpha=.7,
                        label=split if seed == 0 else None)
        ax.set_xticks(range(3), LABELS)
        ax.set(xlim=(-.2, 2.2), ylabel=f"SOH {title} (percentage points)",
               title=f"CALCE 16→20 {title}, 3 seeds")
        ax.grid(axis="y", alpha=.2)
        ax.legend(frameon=False)
    fig.savefig(FIGURES / "calce_offset_horizon_comparison.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    steps = np.arange(1, 21)
    for model, color in zip(MODELS, ("#777777", "#176b91", "#c54a3d")):
        values = np.array([curves[(model, seed, "test")] for seed in range(3)])
        ax.plot(steps, values.mean(axis=0), color=color, label=model)
        ax.fill_between(steps, values.min(axis=0), values.max(axis=0),
                        color=color, alpha=.12)
    ax.set(xlabel="Forecast step", ylabel="Test SOH RMSE (percentage points)",
           title="CALCE CS2_38, per-step error across 3 seeds", xlim=(1, 20))
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    fig.savefig(FIGURES / "calce_offset_horizon_per_step.png", dpi=180)
    plt.close(fig)
    print(json.dumps(means, indent=2))


if __name__ == "__main__":
    main()
