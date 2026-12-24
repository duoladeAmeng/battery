"""Export the unified-pool benchmark and a diagnostic figure from verified scores."""
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

from anchortrendflow.paths import HF_RESULTS

OUT = HF_RESULTS / "masked_flow"
TABLE = OUT / "tables"


def shared_comparison(winner):
    # Replace the previous ATF row only in this report. Keep the old report frozen.
    df = pd.read_csv(HF_RESULTS / "tslib/tables/by_seed.csv")
    controls = df.query("split == 'test' and pool == 'shared' and model != 'AnchorTrendFlow'")
    new = pd.read_csv(TABLE / "by_seed.csv")
    new = new.loc[(new.method == winner) & (new.split == "test")].copy()
    new["model"] = "AnchorTrendFlow"
    new["profile"] = winner
    merged = pd.concat([controls, new], ignore_index=True)
    assert len(merged) == 60 and not merged.duplicated(["model","H","seed"]).any()
    assert merged.groupby("H").windows.nunique().eq(1).all()
    per = merged.groupby(["model","profile","H"])[["rmse","mae"]].mean().reset_index()
    avg = per.groupby(["model","profile"])[["rmse","mae"]].mean().reset_index()
    avg["H"] = "mean"
    result = pd.concat([per, avg], ignore_index=True)
    result.to_csv(TABLE / "shared_comparison.csv", index=False)
    print(avg.sort_values("rmse").round(6).to_string(index=False))


def plot(winner):
    data = pd.read_csv(TABLE / "support.csv").query("H == 40")
    metrics = pd.read_csv(TABLE / "comparison.csv", dtype={"H":str}).query("H != 'mean'")
    dest = OUT / "figures"
    dest.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans", "pdf.fonttype":42, "font.size":10,
                         "text.color":"#17344a", "axes.labelcolor":"#354e62",
                         "xtick.color":"#354e62", "ytick.color":"#354e62"})
    fig, (left,right) = plt.subplots(1, 2, figsize=(10.8, 4.1))
    fig.subplots_adjust(left=.08, right=.98, bottom=.25, top=.86, wspace=.28)
    for ax in (left, right):
        ax.grid(axis="y", color="#e1e7eb", linewidth=.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
        ax.spines[["left","top","right"]].set_visible(False)
        ax.spines["bottom"].set_color("#bccbd5")
    left.set_title("a   Available training targets at H = 40", loc="left",
                   weight="bold", fontsize=12, pad=13, color="#17344a")
    left.plot(data.lead, data.observed, color="#00796d", lw=2.5)
    left.fill_between(data.lead, data.complete, data.observed, color="#d9f1ec")
    left.plot(data.lead, data.complete, color="#596d83", ls="--", lw=1.7)
    left.text(2, 942, "916", color="#00796d", weight="bold")
    left.text(40, 220, "158", color="#00796d", ha="right", weight="bold")
    left.text(3, 112, "54 complete windows", color="#496079")
    left.set(xticks=[1,10,20,30,40], xlim=(1,40), ylim=(0,1050),
             xlabel="Forecast lead (cycles)", ylabel="Valid targets")
    right.set_title("b   Masked model vs. previous model", loc="left",
                    weight="bold", fontsize=12, pad=13, color="#17344a")
    pos = np.arange(4)
    for i,(key,label,color) in enumerate((("rmse","RMSE","#bc5423"),("mae","MAE","#5a57aa"),
                                          ("crps_pp","CRPS","#00796d"))):
        part = metrics[metrics.metric==key]
        assert np.allclose(100*(1-part[winner]/part.previous),part.gain_vs_previous_pct)
        right.bar(pos + (i-1)*.22, part.gain_vs_previous_pct, width=.20, color=color, label=label)
    right.axhline(0, color="#475969", lw=1)
    right.set(xticks=pos, xticklabels=["10","20","30","40"], xlabel="Forecast horizon (cycles)",
              ylabel="Error reduction (%)")
    right.legend(frameon=False, ncol=3, loc="upper left", columnspacing=1.1, handlelength=1.2)
    right.set_ylim(top=right.get_ylim()[1]*1.45)
    fig.text(.08,.045,"CALCE   /   CS2_38     •     50 observed cycles     •     Three seeds     •     Positive bars indicate lower error",
             color="#496079", fontsize=9.5)
    for ext in ("pdf","png"):
        fig.savefig(dest / ("masked_supervision."+ext), dpi=145, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    chosen = json.loads((OUT / "selection.json").read_text())["selected"]
    shared_comparison(chosen)
    plot(chosen)
