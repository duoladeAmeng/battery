"""Audit matched windows and recompute CS2 validation and test scores from saved draws."""

import numpy as np

from anchortrendflow.data.capacity import GRID, NOMINAL_AH, REFERENCE
from anchortrendflow.data.capacity_windows import CapacityWindows
from anchortrendflow.experiments.capacity_runs import summarize
from anchortrendflow.paths import HF_RESULTS, LEGACY_RESULTS


ROOT = LEGACY_RESULTS / "capacity_flow"
RUNS = {"pyramid_local": HF_RESULTS / "innovation_flow/runs/pyramid_local",
        **{name: ROOT / name for name in ("selected", "full_grid", "matched")}}


def plot_example(data, table):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 10, "text.color": "#193149",
                         "axes.labelcolor": "#36516a", "axes.edgecolor": "#b9c6cc",
                         "xtick.color": "#36516a", "ytick.color": "#36516a",
                         "axes.spines.top": False, "axes.spines.right": False})
    w = data.windows("test", 40)
    i = 0  # first test origin, fixed independently of forecast error
    origin = w["origin_cycle"][i]
    q = w["curves_ah"][i]
    matrix = 1000 * (q - q[REFERENCE])
    history = w["capacity_ah"][i] * 100 / NOMINAL_AH
    truth = w["reference"][i] * 100
    future = w["target_cycles"][i]
    with np.load(RUNS["selected"] / "H40_seed0/test_iid.npz") as archive:
        lo, med, hi = np.percentile(archive["samples"][:, i] * 100, [10, 50, 90], axis=0)

    fig = plt.figure(figsize=(12, 7.2), facecolor="white")
    fig.suptitle("容量矩阵版 AnchorTrendFlow    /    CS2_38", x=.07, ha="left",
                 fontsize=17, fontweight="bold", y=.97)
    gs = fig.add_gridspec(2, 3, left=.07, right=.97, top=.86, bottom=.1,
                          hspace=.62, wspace=.42, height_ratios=[1.2, 1])
    ax = fig.add_subplot(gs[0, 0])
    bound = abs(matrix).max()
    im = ax.imshow(matrix, aspect="auto", cmap="RdBu_r", vmin=-bound, vmax=bound,
                   extent=(GRID[0], GRID[-1], origin+.5, origin-49.5))
    ax.set(title="输入 · 50 个循环 × 100 个电压点", xlabel="放电电压（V）", ylabel="历史循环")
    cb = fig.colorbar(im, ax=ax, pad=.03, fraction=.05)
    cb.set_label("相对容量变化（mAh）")
    ax = fig.add_subplot(gs[0, 1:])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e5eaef")
    ax.plot(np.arange(origin-49, origin+1), history, color="#62798e", label="历史 SOH")
    ax.axvline(origin, color="#93a0ac", ls="--", lw=1)
    ax.fill_between(future, lo, hi, color="#9adecf", alpha=.50, label="样本 P10–P90")
    ax.plot(future, truth, color="#172d4a", lw=1.7, label="实测")
    ax.plot(future, med, color="#008574", lw=1.8, label="预测中位数")
    ax.set(title=f"首个 40 步测试窗口 · 从循环 {origin} 向后预测（种子 0）", xlabel="循环编号", ylabel="SOH（%）")
    ax.legend(frameon=False, ncol=4, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.22))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
    bottom = gs[1, :].subgridspec(1, 2, wspace=.25)
    for col, name in enumerate(["rmse", "mae"]):
        ax = fig.add_subplot(bottom[0, col])
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e5eaef")
        for key, label, color, marker in (("pyramid_local", "原健康因子版", "#687b96", "s"),
                                           ("selected", "容量矩阵版", "#008574", "o")):
            t = table[(table.split == "test") & (table.variant == key)]
            ax.errorbar(t.H, t[name], yerr=t[name+"_sd"], color=color, marker=marker,
                        ms=5, capsize=3, lw=2, label=label)
        ax.set(xticks=[10, 20, 30, 40], xlabel="预测步长（循环）", ylabel="SOH 百分点",
               title=f"{name.upper()} · 三个种子均值及标准差")
        ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.savefig(ROOT / "comparison.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    dataset = CapacityWindows()
    plot_example(dataset, summarize(dataset, ROOT, RUNS))
