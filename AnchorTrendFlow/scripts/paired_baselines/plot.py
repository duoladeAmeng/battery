"""Draw the paired CALCE five-model comparison from the audited tables."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

from anchortrendflow.paths import PAIRED_BASELINES as OUT

STYLE = {
    "DLinear": ("#6B788B", "s", (0, (2, 2))),
    "iTransformer": ("#8751A2", "D", "-."),
    "TimeMixer": ("#246CBA", "^", "--"),
    "PatchTST": ("#C26618", "v", (0, (5, 2))),
    "AnchorTrendFlow": ("#007667", "o", "-")
}


def main():
    data = pd.read_csv(OUT / "tables/summary.csv")
    data = data[data.split == "test"].sort_values("H")
    ink = "#172D40"
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"],
                         "pdf.fonttype": 42, "font.size": 10, "text.color": ink,
                         "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink})
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.2), sharey="row", sharex=True)
    fig.subplots_adjust(left=.097, right=.964, bottom=.145, top=.768, wspace=.105, hspace=.165)
    fig.text(.052, .931, "统一充放电容量矩阵输入后的 SOH 预测误差",
             fontsize=19, weight="bold", color=ink)
    fig.text(.052, .887, "CALCE   /   CS2_38     ·     50 个历史循环     ·     3 个随机种子的均值     ·     单位为 SOH 百分点，越低越好",
             color="#445A70", fontsize=10.7)
    for col, (pool, title) in enumerate((("complete", "仅完整训练窗口"), ("shared", "共享训练库"))):
        for row, metric in enumerate(("rmse", "mae")):
            ax = axes[row, col]
            ax.set_axisbelow(True)
            ax.spines[:].set_visible(False)
            ax.grid(axis="y", color="#DCE3EA", linewidth=.8)
            ax.tick_params(length=0, pad=7)
            ax.set_xlim(7.5, 42.5)
            ax.set_xticks([10, 20, 30, 40])
            ax.set_yticks([.4, .6, .8, 1., 1.2] if not row else [.2, .4, .6, .8, 1.])
            ax.set_ylim((.22, 1.23) if not row else (.13, 1.025))
            if not row:
                ax.set_title(title, pad=13, fontsize=13, weight="bold", color=ink)
            else:
                ax.set_xlabel("预测长度（循环）", labelpad=8)
            if not col:
                ax.set_ylabel(metric.upper(), labelpad=10, weight="bold", fontsize=12)
            for name, (color, symbol, line) in STYLE.items():
                d = data[(data.pool == pool) & (data.model == name)]
                assert d.H.tolist() == [10, 20, 30, 40]
                main_model = name == "AnchorTrendFlow"
                ax.plot(d.H, d[metric], color=color, marker=symbol, ls=line, label=name,
                        mfc=color if main_model else "white", ms=6 if main_model else 5.5,
                        lw=2.7 if main_model else 1.6, mew=1.4)
                if main_model:
                    for h, value in zip(d.H, d[metric]):
                        ax.annotate(f"{value:.3f}", (h, value), xytext=(0,-16),
                                    textcoords="offset points", ha="center", color=color,
                                    fontsize=9.2, weight="bold")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(.968, .967),
               frameon=False, ncol=3, columnspacing=1.1, handletextpad=.55, fontsize=9.4)
    fig.add_artist(Line2D([.052, .962], [.857, .857], color="#CBD6DF", lw=1))
    fig.text(.052, .035, "各长度测试窗口数依次为 225、127、71、26。共享库下，主模型检索有效参考，对照模型按有效标签计算损失。",
             color="#495F73", fontsize=9.6)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"comparison.{ext}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
