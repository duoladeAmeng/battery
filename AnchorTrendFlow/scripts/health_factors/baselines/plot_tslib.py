"""Plot like-for-like CALCE scores, using a shared vertical scale within each metric."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import pandas as pd
from anchortrendflow.paths import HF_RESULTS

ROOT = HF_RESULTS / "tslib"
STYLE = {"DLinear": ("#66768a","s",":"),
         "iTransformer": ("#88469e","D","--"),
         "TimeMixer": ("#1c6eb4","^","-."),
         "PatchTST": ("#c05d10","v","--"),
         "AnchorTrendFlow": ("#007c66","o","-")}


def main():
    df = pd.read_csv(ROOT / "tables/summary.csv")
    df = df.loc[df.split == "test"].sort_values("H")
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans", "pdf.fonttype":42, "font.size":10,
                         "text.color":"#1c3044", "axes.labelcolor":"#354d62",
                         "xtick.color":"#354d62", "ytick.color":"#354d62"})
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.1), sharey="row", sharex=True)
    fig.subplots_adjust(left=.084, right=.975, bottom=.145, top=.824, wspace=.125, hspace=.19)
    for j, (scope, title) in enumerate((("complete","Complete training windows"),
                                         ("shared","Shared training pool"))):
        for i, score in enumerate(("rmse", "mae")):
            ax = axes[i,j]
            if not i:
                ax.set_title(title, color="#1c3044", fontsize=12, pad=11, weight="bold")
            if not j:
                ax.set_ylabel(score.upper() + " (SOH pp)", labelpad=9)
            if i:
                ax.set_xlabel("Forecast horizon (cycles)", labelpad=7)
            for model, (color, marker, style) in STYLE.items():
                sub = df[(df.model==model) & (df.pool==scope)]
                assert len(sub)==4
                ours = model == "AnchorTrendFlow"
                ax.plot(sub.H, sub[score], marker=marker, markersize=6, color=color, ls=style,
                        label=model, markerfacecolor=color if ours else "white",
                        linewidth=2.7 if ours else 1.7)
            ax.set_xticks([10,20,30,40])
            ax.set_xlim(8,42)
            ax.margins(y=.12)
            ax.spines[["top","left","right"]].set_visible(False)
            ax.spines["bottom"].set_color("#c2ced7")
            ax.tick_params(length=0, pad=6)
            ax.set_axisbelow(True)
            ax.grid(axis="y",color="#e0e7eb",linewidth=.7)
    fig.legend(*axes[0,0].get_legend_handles_labels(), ncol=5, loc="upper center",
               bbox_to_anchor=(.52,.983), columnspacing=1.7, frameon=False)
    fig.text(.084,.037,"CALCE   /   CS2_38      •      50 observed cycles      •      Mean over three seeds      •      Lower is better",
             fontsize=9.5, color="#506479")
    for ext in ("png", "pdf"):
        fig.savefig(out / ("comparison."+ext), dpi=140, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
