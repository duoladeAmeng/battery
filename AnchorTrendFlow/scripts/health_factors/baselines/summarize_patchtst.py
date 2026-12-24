"""Verify labels and compare PatchTST and AnchorTrendFlow on identical forecast origins."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from run_patchtst import OUT, HS, SEEDS, digest, errors, folder, windows, write
from anchortrendflow.paths import DATA_L50, LEGACY_RESULTS

ATF = LEGACY_RESULTS / "lead_memory"
TABLE = OUT / "tables"


def load(path, actual, ids, origins, targets, flow):
    with np.load(path) as item:
        for key, truth in zip(("reference", "battery_id", "origin_cycle", "target_cycles"),
                              (actual, ids, origins, targets)):
            np.testing.assert_array_equal(item[key], truth)
        if flow:
            assert item["samples"].shape == (10, *actual.shape)
            pred = np.median(item["samples"], axis=0)
        else:
            pred = item["prediction"]
    assert pred.shape == actual.shape and np.isfinite(pred).all()
    return pred


def main():
    manifest = json.loads((OUT / "selection.json").read_text())
    flow_lock = json.loads((ATF / "selection_field.json").read_text())
    assert flow_lock["selected"] == "relative@100" and manifest["data"] == flow_lock["data"]
    for name, value in manifest["data"].items():
        assert digest(DATA_L50 / name) == value
    for name, value in manifest["checkpoints"].items():
        assert digest(OUT / name) == value
    selected = manifest["selected"]
    methods = {"PatchTST": (selected, "MS"), "PatchTST-S": (selected, "S"),
               "AnchorTrendFlow": "relative_p0_e100", "AnchorTrendFlow-strict": "relative_strict_p0_e100"}
    if selected != "tslib":
        methods["PatchTST-default"] = ("tslib", "MS")
    rows, leads, tails = [], [], []
    for split in ("val", "test"):
        for h in HS:
            _, _, _, y, ids, origins, targets = windows(split, h)
            common = np.isin(origins, windows(split, 40)[5])
            assert int(common.sum()) == len(windows(split, 40)[5])
            for seed in SEEDS:
                for name, which in methods.items():
                    flow = isinstance(which, str)
                    run = (ATF / "runs" / which / f"H{h}_seed{seed}" if flow
                           else folder(which[0], h, seed, which[1]))
                    obj = json.loads((run / "run.json").read_text())
                    path = run / (f"{split}_iid.npz" if flow else f"{split}_predictions.npz")
                    pred = load(path, y, ids, origins, targets, flow)
                    if flow:
                        check = json.loads((run / "evaluation.json").read_text())
                        expected = obj["iid"] if split == "val" else check["iid"]
                        if split == "test":
                            assert digest(path) == check["predictions"][path.name]
                    else:
                        assert digest(run / "model.pth") == obj["model_sha256"]
                        expected = obj["validation"] if split == "val" else json.loads((run / "test.json").read_text())
                        if split == "test":
                            assert digest(path) == expected["prediction_sha256"]
                    meta = dict(method=name, H=h, seed=seed, split=split, windows=len(y))
                    value = errors(pred, y)
                    assert abs(value["rmse"] - expected["rmse"]) < 1e-6
                    subset = errors(pred[common], y[common])
                    rows.append(dict(**meta, parameters=obj["trainable"], **value,
                                     common_windows=int(common.sum()), common_rmse=subset["rmse"],
                                     common_mae=subset["mae"]))
                    absolute = np.abs(pred.astype(np.float64) - y) * 100
                    large = absolute > 2.
                    tails.append(dict(**meta, median=np.median(absolute), p90=np.percentile(absolute, 90),
                                      p95=np.percentile(absolute, 95), p99=np.percentile(absolute, 99),
                                      maximum=absolute.max(), over_2pp=large.mean(),
                                      sse_share_over_2pp=float((absolute[large]**2).sum() /
                                                               max((absolute**2).sum(), 1e-16))))
                    for j in range(h):
                        leads.append(dict(**meta, lead=j+1, **errors(pred[:, j], y[:, j])))
    frame = pd.DataFrame(rows)
    frame.to_csv(TABLE / "all_metrics.csv", index=False)
    pd.DataFrame(leads).to_csv(TABLE / "by_lead.csv", index=False)
    pd.DataFrame(tails).to_csv(TABLE / "absolute_errors.csv", index=False)
    groups = frame.groupby(["split", "method", "H"])
    assert groups.size().eq(len(SEEDS)).all()
    summary = groups.mean(numeric_only=True).drop(columns="seed")
    summary["rmse_sd"] = groups.rmse.std()
    summary["mae_sd"] = groups.mae.std()
    summary.to_csv(TABLE / "summary.csv")
    macro = summary.groupby(level=["split", "method"])[["rmse", "mae", "bias", "common_rmse", "common_mae"]].mean()
    macro.to_csv(TABLE / "macro.csv")
    pairs = []
    for split in ("val", "test"):
        for h in (*HS, "mean"):
            tab = macro.loc[split] if h == "mean" else summary.loc[split].xs(h, level="H")
            for m in ("rmse", "mae"):
                p, a, strict = tab.loc[["PatchTST", "AnchorTrendFlow", "AnchorTrendFlow-strict"], m]
                pairs.append(dict(split=split, H=h, metric=m, patchtst=p, anchortrendflow=a,
                                  atf_reduction_pct=100*(1-a/p), anchortrendflow_strict=strict,
                                  strict_reduction_pct=100*(1-strict/p)))
    delta = pd.DataFrame(pairs)
    delta.to_csv(TABLE / "comparison.csv", index=False)
    print(summary.loc["test"][["rmse","mae","rmse_sd","mae_sd"]].round(5).to_string())
    print(macro.round(6).to_string())
    print(delta[delta.split == "test"].round(5).to_string(index=False))
    write(OUT / "verification.json", dict(selected=selected, matched_data_hashes=True, seeds=list(SEEDS),
          windows="Battery ID, forecast origin, all target cycles and all raw labels checked",
          prediction_files=len(rows), profiles=list(methods), patchtst_training_runs=len(list((OUT / "runs").glob("*/*/run.json")))))
    plot(summary.loc["test"])


def plot(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dest = OUT / "figures"
    dest.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    fig.subplots_adjust(left=.09, top=.74, right=.98, bottom=.16, wspace=.25)
    fig.text(.09,.91,"CALCE CS2_38   /   50-cycle history", fontsize=15, weight="bold", color="#183244")
    colors = {"PatchTST":"#af581e", "AnchorTrendFlow":"#007975", "AnchorTrendFlow-strict":"#657890"}
    for ax, metric in zip(axes, ("rmse", "mae")):
        for model, color in colors.items():
            sub = summary.loc[model]
            ax.errorbar(sub.index, sub[metric], yerr=sub[metric+"_sd"], capsize=4, lw=2,
                        fmt="s--" if model.endswith("strict") else "o-", label=model.replace("-strict"," (strict bank)"),
                        color=color)
        ax.set_xticks(HS)
        ax.set_xlim(7,43)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Forecast horizon (cycles)")
        ax.set_ylabel(metric.upper()+" (SOH percentage points)")
        ax.spines[["left","right","top","bottom"]].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="y", color="#dee6eb")
        ax.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.075,.89),
               frameon=False, ncol=3)
    fig.text(.09,.01,"Mean and sample standard deviation across three seeds. All models use the same forecast origins.",fontsize=9)
    for ext in ("png", "pdf"):
        fig.savefig(dest / f"comparison.{ext}", dpi=190, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
