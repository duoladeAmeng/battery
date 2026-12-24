"""Plot the predetermined middle CALCE test window for non-gated runs."""


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from anchortrendflow.paths import DATA_L16, RESULTS_L16
import numpy as np


WORK = RESULTS_L16 / "runs"
FIGURES = RESULTS_L16 / "figures"
DATA_ROOT = DATA_L16


def main() -> None:
    from anchortrendflow.data.window_dataset import WindowDataset

    data = WindowDataset(DATA_ROOT, "test", 20)
    index = len(data) // 2  # Chosen by position, independent of prediction error.
    item = data[index]
    history = item["X"][:, 0] * data.scaler.scale_[0] + data.scaler.mean_[0]
    reference = item["Y_raw"][:, 0]
    cycles = item["target_cycles"]

    fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    ax.plot(item["history_cycles"], history * 100, "ko-", ms=3,
            label="Observed history")
    ax.plot(cycles, reference * 100, "k.-", label="Observed future")
    runs = (("SOH only", "soh", "#777777"),
            ("Multiscale, HF zeroed", "multiscale_trend_zero_hf", "#176b91"),
            ("Multiscale, SOH + HF", "multiscale_trend", "#c54a3d"))
    for label, model, color in runs:
        result = np.load(WORK / f"calce_rolling_{model}_L16_H20_epoch500" /
                         "test_predictions.npz")
        assert np.array_equal(result["target_cycles"][index], cycles)
        assert np.allclose(result["reference"][index], reference)
        samples = result["samples"][:, index, :]
        ax.plot(cycles, np.median(samples, axis=0) * 100, ".-",
                color=color, label=label)
        if model == "multiscale_trend":
            lower, upper = np.quantile(samples, [.1, .9], axis=0)
            ax.fill_between(cycles, lower * 100, upper * 100,
                            color=color, alpha=.13, label="10–90% draws (uncalibrated)")
    ax.axvline(item["history_cycles"][-1] + .5, color="black", ls="--", lw=.8)
    ax.set(xlabel="Cycle", ylabel="SOH (%)",
           title=f"CALCE CS2_38, middle test window, origin {item['history_cycles'][-1]}")
    ax.grid(alpha=.2)
    ax.legend(fontsize=8, ncol=2)
    path = FIGURES / "calce_multiscale_middle_test_trajectory.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()
