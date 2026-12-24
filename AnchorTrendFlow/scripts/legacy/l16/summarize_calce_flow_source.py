"""Verify equal CALCE windows and recompute three-seed metrics from saved samples."""
import csv

from anchortrendflow.paths import RESULTS_L16
import numpy as np

MODELS = {
    "offset": "calce_offset_only_L16_H20_seed{}_epoch500",
    "offset+horizon": "calce_offset_horizon_L16_H20_seed{}_epoch500",
    "trajectory": "trajectory_source_seed{}",
    "analog": "analog_source_seed{}",
    "local_transport": "local_transport_seed{}",
}


def main():
    rows = []
    for split in ("val", "test"):
        reference = None
        for name, pattern in MODELS.items():
            for seed in range(3):
                directory = RESULTS_L16 / "runs" / pattern.format(seed)
                with np.load(directory / f"{split}_predictions.npz") as data:
                    identity = tuple(data[key] for key in (
                        "battery_id", "origin_cycle", "target_cycles", "reference"))
                    if reference is None:
                        reference = identity
                    for current, expected in zip(identity, reference):
                        np.testing.assert_array_equal(current, expected)
                    samples = data["samples"]
                    assert samples.shape == (10, *reference[-1].shape)
                    error = 100 * (np.median(samples, axis=0) - reference[-1])
                    rows.append((name, split, seed, np.mean(error**2)**0.5, np.abs(error).mean()))
    output = RESULTS_L16 / "tables/calce_flow_source_comparison.csv"
    with output.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("model", "split", "seed", "rmse_pp", "mae_pp"))
        writer.writerows(rows)
    for name in MODELS:
        for split in ("val", "test"):
            scores = [row[-2:] for row in rows if row[:2] == (name, split)]
            print(name, split, np.round(scores, 4), "mean", np.mean(scores, axis=0))


if __name__ == "__main__":
    main()
