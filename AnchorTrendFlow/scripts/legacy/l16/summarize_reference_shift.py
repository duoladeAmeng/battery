"""Verify end-to-end forecasts against the archived-draw replay and export paired metrics."""
import csv
import json

from anchortrendflow.paths import RESULTS_L16
import numpy as np

RUNS = RESULTS_L16 / "runs"


def main():
    rows = []
    for split in ("val", "test"):
        for seed in range(3):
            replay = RUNS / f"reference_shift_seed{seed}"
            end = RUNS / f"reference_shift_e2e_seed{seed}"
            baseline = RUNS / f"calce_offset_only_L16_H20_seed{seed}_epoch500"
            record = json.loads((replay / f"{split}.json").read_text())
            with (np.load(end / f"{split}_predictions.npz") as final,
                  np.load(replay / f"{split}_predictions.npz") as cached,
                  np.load(baseline / f"{split}_predictions.npz") as source):
                for name in ("reference", "origin_cycle", "target_cycles", "battery_id"):
                    np.testing.assert_array_equal(final[name], cached[name])
                    np.testing.assert_array_equal(source[name], cached[name])
                observed = final["reference"]
                error = 100*(np.median(final["samples"],axis=0)-observed)
                rmse, mae = np.sqrt(np.mean(error**2)), np.abs(error).mean()
                expected = [record["metrics"][k] for k in ("soh_rmse_percentage_points","soh_mae_percentage_points")]
                np.testing.assert_allclose([rmse, mae], expected, atol=0.0001, rtol=0)
                lower, upper = np.quantile(cached["samples"], [.1,.9], axis=0)
                old_lower, old_upper = np.quantile(source["samples"], [.1,.9], axis=0)
                np.testing.assert_allclose(upper-lower,old_upper-old_lower,atol=3e-7,rtol=0)
                lo, hi = np.quantile(final["samples"], [.1,.9], axis=0)
                coverage = np.mean((observed >= lo) & (observed <= hi))
            fixed = record["fixed_reference_metrics"]
            const = record["constant_gain_metrics"]
            rows.append([split,seed,rmse,mae,fixed["soh_rmse_percentage_points"],
                         fixed["soh_mae_percentage_points"],const["soh_rmse_percentage_points"],
                         const["soh_mae_percentage_points"],record["mean_gain"],coverage])
    path = RESULTS_L16 / "tables/calce_reference_shift.csv"
    with path.open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split","seed","rmse_pp","mae_pp","reference_rmse_pp","reference_mae_pp",
                         "constant_rmse_pp","constant_mae_pp","mean_gain","coverage_10_90"])
        writer.writerows(rows)
    print(path)


if __name__ == "__main__":
    main()
