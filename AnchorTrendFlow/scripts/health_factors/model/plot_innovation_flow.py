"""Regenerate the L50 point forecast comparison from the verified summary."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import pandas as pd

from anchortrendflow.paths import HF_RESULTS

ROOT = HF_RESULTS / "innovation_flow"
SERIES = [
    ("new", "AnchorTrendFlow (new)", "#00766d", "o", "-"),
    ("previous", "AnchorTrendFlow (prior)", "#64748b", "D", "--"),
    ("PatchTST", "PatchTST", "#c8581b", "s", "-"),
    ("PatchTST-shared", "PatchTST (shared pool)", "#6354ac", "^", "--"),
]


def main():
    target = ROOT / "figures"
    target.mkdir(exist_ok=True)
    stats = pd.read_csv(ROOT / "tables/summary.csv").query("split == 'test'")
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "text.color": "#15293d", "axes.labelcolor": "#34475a",
                         "xtick.color": "#34475a", "ytick.color": "#34475a", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.55))
    fig.subplots_adjust(left=.079, right=.985, wspace=.20, bottom=.24, top=.769)
    for ax, metric, title in zip(axes, ("rmse", "mae"), ("a   RMSE", "b   MAE")):
        ax.set_title(title, loc="left", weight="bold", fontsize=13, pad=9)
        for key, label, color, marker, ls in SERIES:
            sub = stats.loc[stats.method == key].sort_values("H")
            ax.errorbar(sub.H, sub[metric], yerr=sub[metric + "_sd"], label=label,
                        color=color, marker=marker, markersize=5.7, markeredgewidth=.9,
                        markerfacecolor=color if key == "new" else "white", capsize=3.5,
                        linewidth=2.4 if key == "new" else 1.55, elinewidth=1.1, ls=ls,
                        zorder=6 if key == "new" else 4)
        ax.set_xlim(8, 42)
        ax.set_xticks([10, 20, 30, 40])
        ax.set_ylim((.29, 1.1) if metric == "rmse" else (.19, .9))
        ax.set_xlabel("Forecast horizon (cycles)", labelpad=7)
        ax.set_ylabel("SOH error (percentage points)", labelpad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce4e9", linewidth=.7)
        ax.tick_params(length=0, pad=6)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#adbcc7")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc="upper center",
               bbox_to_anchor=(.51, .995), frameon=False, fontsize=10.2, columnspacing=1.5)
    fig.text(.079, .04, "CALCE   /   CS2_38     •     50 observed cycles     •     Mean ± 1 SD across three seeds     •     Lower is better",
             color="#516579", fontsize=9.5)
    for ext in ("pdf", "png"):
        fig.savefig(target / ("comparison." + ext), dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
