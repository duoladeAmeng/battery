"""Check the paired experiment against the published HF and discharge-only samples."""
import json

import numpy as np
import pandas as pd

from anchortrendflow.data.capacity_windows import CapacityWindows
from anchortrendflow.experiments.capacity_runs import summarize
from anchortrendflow.paths import HF_RESULTS, LEGACY_RESULTS, PAIRED_CAPACITY

ROOT = PAIRED_CAPACITY
VARIANTS = ("selected", "matched", "input_only", "matched_input")
RUNS = {"pyramid_local": HF_RESULTS / "innovation_flow/runs/pyramid_local",
        "discharge": LEGACY_RESULTS / "capacity_flow/selected",
        **{name: ROOT / name for name in VARIANTS}}


def audit():
    selected = json.loads((ROOT / "selection.json").read_text())
    cols = list(selected)
    validation = pd.read_csv(ROOT / "validation_centers.csv")
    assert validation.groupby(cols).H.nunique().eq(4).all()
    ranked = validation.groupby(cols, as_index=False)[["rmse", "mae"]].mean().sort_values(["rmse", "mae"])
    assert ranked[cols].head(1).to_dict("records")[0] == selected
    df = pd.read_csv(ROOT / "by_seed.csv")
    new = df[df.variant.isin(VARIANTS)]
    assert len(new) == 2 * len(VARIANTS) * 4 * 3
    assert new.replay_max_abs.le(1e-6).all()
    for variant in VARIANTS:
        for h in (10, 20, 30, 40):
            for seed in range(3):
                folder = ROOT / variant / f"H{h}_seed{seed}"
                meta = json.loads((folder / "run.json").read_text())
                cfg = meta["config"]
                assert cfg["paired_curves"] and cfg["draws"] == 10
                if variant in ("selected", "matched"):
                    assert all(cfg[k] == v for k, v in selected.items())
                for field in ("epochs", "batch_size", "lr", "draws", "seed", "horizon"):
                    orig = RUNS["pyramid_local"] / folder.name / "run.json"
                    assert cfg[field] == json.loads(orig.read_text())["config"][field]
    pairs = df.set_index(["variant", "split", "H", "seed"])[["rmse", "mae"]]
    diff = pairs.loc["pyramid_local"] - pairs.loc["selected"]
    diff.rename(columns=lambda c: "reduction_"+c).to_csv(ROOT / "paired_differences.csv")
    record = dict(trained_runs=len(new)//2, replays=len(new), max_abs=float(new.replay_max_abs.max()),
                  validation_candidates=len(ranked), lower_error=(diff > 0).groupby(level=0).sum().to_dict("index"))
    (ROOT / "verification.json").write_text(json.dumps(record, indent=2))
    print(record)


def figure(table):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 10, "text.color": "#172F45",
                         "axes.labelcolor": "#45607B", "axes.edgecolor": "#BCCBD4",
                         "xtick.color": "#45607B", "ytick.color": "#45607B",
                         "axes.spines.top": False, "axes.spines.right": False})
    variants = [("discharge", "初版放电矩阵", "#BBCAD6"), ("pyramid_local", "健康因子", "#50678C"),
                ("selected", "优化后充放电矩阵", "#008374")]
    test = table[table.split == "test"].set_index(["variant", "H"])
    avg = test.groupby(level=0)[["rmse", "mae"]].mean()
    change = 100*(1-avg.loc["selected"]/avg.loc["pyramid_local"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), facecolor="white")
    fig.subplots_adjust(left=.055, right=.99, bottom=.15, top=.71, wspace=.16)
    fig.text(.05, .9, "CALCE    /    充放电容量矩阵与原输入对比", fontsize=17, fontweight="bold")
    fig.text(.05, .818, "CS2_38   ·   三个随机种子均值   ·   误差单位为 SOH 百分点，越低越好",
             color="#45607B", fontsize=10.5)
    fig.legend(handles=[Patch(color=c, label=n) for _, n, c in variants], ncol=3,
               loc="upper right", bbox_to_anchor=(.985, .965), frameon=False, handlelength=1.3)
    for ax, metric in zip(axes, ("rmse", "mae")):
        ax.set_title(f"{metric.upper()}    /    相对健康因子版平均下降 {change[metric]:.2f}%",
                     fontsize=12, loc="left", pad=10)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E1E9ED")
        ax.set_ylim(0, .90 if metric == "rmse" else .70)
        for j, (variant, _, color) in enumerate(variants):
            sub = test.loc[variant].sort_index()
            bars = ax.bar(np.arange(4)+(j-1)*.258, sub[metric], width=.237, color=color)
            if variant == "selected":
                ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8.5, color=color)
        ax.set_xticks(range(4), ["10 步", "20 步", "30 步", "40 步"])
        ax.tick_params(length=0, pad=6)
    fig.text(.05, .035, "测试窗口数分别为 225、127、71、26。先按种子平均，再对四种长度等权平均。", fontsize=9, color="#526A81")
    fig.savefig(ROOT / "comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    results = summarize(CapacityWindows(paired=True), ROOT, RUNS, extended=True)
    audit()
    figure(results)
