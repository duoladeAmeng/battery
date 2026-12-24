"""Plot paired point errors and component ablations from the verified tables."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from anchortrendflow.paths import LEGACY_RESULTS

ROOT = LEGACY_RESULTS / "lead_memory"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
selected = json.loads((ROOT / "verification.json").read_text())["selected"]
summary = pd.read_csv(ROOT / "tables/summary.csv")
delta = pd.read_csv(ROOT / "tables/comparison.csv")
summary = summary[summary.split == "test"].set_index(["method", "H"])
delta = delta[delta.split == "test"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False,
                     "text.color": "#1f3044", "axes.labelcolor": "#34465a",
                     "xtick.color": "#425269", "ytick.color": "#425269",
                     "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
fig, axes = plt.subplots(1, 2, figsize=(10, 4.35))
fig.subplots_adjust(top=.76, left=.075, right=.98, bottom=.19, wspace=.22)
fig.text(.075,.918,"SOH forecast errors on CALCE CS2_38",size=15,weight="bold")
fig.text(.075,.848,"50 observed cycles    /    3 seeds    /    10 independent samples per forecast", size=10)
for ax, metric in zip(axes, ("rmse", "mae")):
    sub = delta[delta.metric == metric].sort_values("H")
    old, new = sub.previous_best.to_numpy(), sub.proposed.to_numpy()
    sd = summary.loc[selected][metric+"_sd"].to_numpy()
    x = np.arange(4)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e2e8ee")
    ax.plot(x, old, "o--", color="#8b6371", lw=1.5, ms=5, label="Best prior value")
    ax.errorbar(x, new, yerr=sd, color="#007770", fmt="o-", lw=2, ms=5, capsize=4,
                label="Revised AnchorTrendFlow")
    for j in x:
        ax.annotate(f"{new[j]:.3f}", (j, new[j]-sd[j]), xytext=(0,-16),
                    textcoords="offset points", ha="center", color="#006961", weight="bold")
    ax.set_xticks(x, sub.H)
    ax.set_xlim(-.32,3.32)
    ax.set_ylim(0,old.max()*1.15)
    ax.tick_params(length=0, pad=7)
    ax.set_ylabel(metric.upper()+" (SOH percentage points)")
    ax.set_xlabel("Forecast horizon (cycles)")
axes[0].legend(loc="upper left",frameon=False,fontsize=9)
fig.text(.075,.025,"Whiskers show one sample standard deviation across seeds. Prior minima are computed separately for each metric.",size=8,color="#506479")
for ext in ("png","pdf"):
    fig.savefig(FIG / f"comparison.{ext}", dpi=220, bbox_inches="tight")
plt.close(fig)
