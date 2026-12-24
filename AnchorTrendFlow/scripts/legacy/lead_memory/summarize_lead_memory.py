"""Verify the locked checkpoints and compute paired comparisons from the saved draws."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from evaluate_lead_memory import directory, methods, record, select, sha, verify_bank
from anchortrendflow.experiments.lead_memory import (OUT, HORIZONS, SEEDS, windows, build_bank, make_model, memory, DEVICE,
                             write_json)
from anchortrendflow.paths import PAPER, BASELINE

TABLE = OUT / "tables"


def summarize(pred, real, common):
    median = np.median(pred, axis=0)
    err = (median - real) * 100
    lo, hi = np.quantile(pred, [.1, .9], axis=0)
    n = len(pred)
    rank = 2 * np.arange(1, n + 1) - n - 1
    spread = (rank[:, None, None] * np.sort(pred, axis=0)).sum(0) / n**2
    return dict(rmse=np.sqrt(np.mean(err**2)), mae=np.mean(abs(err)), bias=err.mean(),
                coverage=np.mean((real >= lo) & (real <= hi)), width_pp=100*(hi-lo).mean(),
                crps_pp=100*(np.abs(pred - real).mean(axis=0) - spread).mean(),
                common_rmse=np.sqrt(np.mean(err[common]**2)), common_mae=np.mean(abs(err[common])))


@torch.inference_mode()
def analytical(cfg, split, x, source):
    """Exact Gaussian bridge endpoints for frozen gates with identical noise and scales."""
    h = cfg["horizon"]
    model = make_model(cfg)
    refs = memory(cfg, split)
    drift, mismatch, relative = model.reference_attention(None, refs).unbind(-1)
    rng = torch.Generator(device=DEVICE).manual_seed(50000 + cfg["seed"])
    noise = torch.randn(10, len(x), 50+h, generator=rng, device=DEVICE)[:, :, 50:]
    # The scale is fixed from training offsets. Learned weights only enter the dynamic gate.
    perturbed = drift + relative * model.offset_velocity.rms * noise
    anchor = torch.as_tensor(x[:, -1:, 0], device=DEVICE)
    for g in (0., .5):
        label = "drift_with_noise" if not g else "half_gate"
        pred = ((anchor + perturbed + g * mismatch) * float(source.scaler.scale_[0])
                + float(source.scaler.mean_[0]))
        yield label, pred.cpu().numpy()
    center = ((anchor + drift) * float(source.scaler.scale_[0]) + float(source.scaler.mean_[0]))
    yield "reference_only", center.cpu().numpy()[None, :]


def verify_and_score(method, split, h, seed, selected, records, leads):
    folder = directory(method, h, seed)
    cfg = record(method, h, seed)["config"]
    if cfg["method"] != "none":
        verify_bank(h, cfg["bank"])
    manifest = json.loads((folder / "evaluation.json").read_text())
    assert sha(folder / "model.pth") == manifest["model_sha256"]
    source, x, _, real, ids, origins, targets = windows(split, h)
    common = np.isin(origins, windows(split, 40)[5])
    assert common.sum() == len(windows(split, 40)[5])
    def add(name, samples):
        row = dict(method=name, split=split, H=h, seed=seed, windows=len(x), common_windows=int(sum(common)))
        values = summarize(samples, real, common)
        if name == "reference_only":
            values.update(coverage=np.nan, width_pp=np.nan, crps_pp=np.nan)
        records.append({**row, **values})
        err = (np.median(samples, axis=0)-real)*100
        for lead in range(h):
            e = err[:, lead]
            leads.append({**row, "lead": lead + 1, "rmse": np.mean(e**2)**.5, "mae": abs(e).mean()})
        return values
    for paired in (False, True):
        filename = split + ("_predictions.npz" if paired else "_iid.npz")
        if split == "test":
            assert sha(folder / filename) == manifest["predictions"][filename]
        with np.load(folder / filename) as f:
            for key, truth in zip(("reference", "battery_id", "origin_cycle", "target_cycles"),
                                  (real, ids, origins, targets)):
                np.testing.assert_array_equal(f[key], truth)
            samples = f["samples"]
        assert samples.shape == (10, len(x), h) and np.isfinite(samples).all()
        stats = add(method + ("_pairs" if paired else ""), samples)
        src = manifest if split == "test" else record(method, h, seed)
        label = ("paired" if split == "test" else "validation") if paired else "iid"
        assert abs(stats["rmse"] - src[label]["rmse"]) < 1e-6
    if method == selected:
        for name, pred in analytical(cfg, split, x, source):
            add(name, pred)


def comparison(summary, selected):
    previous = pd.read_csv(PAPER / "tables/summary.csv")
    first = pd.read_csv(BASELINE / "tables/metrics_summary.csv", header=[0,1], index_col=[0,1])
    records = []
    for split in ("val", "test"):
        for h in HORIZONS:
            current = summary[(summary.split == split) & (summary.H == h)].set_index("method")
            prior = previous[(previous.split == split) & (previous.H == h)].set_index("method")
            for metric in ("rmse", "mae"):
                best = min(prior[metric].min(), first.loc[(split, h), (metric, "mean")])
                value = current.loc[selected, metric]
                records.append(dict(split=split, H=h, metric=metric, base=prior.loc["base", metric],
                                    support=prior.loc["support", metric], previous_best=best,
                                    previous_method=(prior[metric].idxmin() if best == prior[metric].min()
                                                     else "baseline"),
                                    proposed=value, delta_pct=100*(best-value)/best,
                                    better=bool(value < best)))
    return pd.DataFrame(records)



def source_comparison(selected):
    """Compare paired origins within each acquisition file, leaving overlapping windows together."""
    stats = []
    for h in HORIZONS:
        source, _, _, real, ids, origins, _ = windows("test", h)
        for seed in SEEDS:
            old = PAPER / "runs" / "velocity_anchor_adaptive" / f"H{h}_seed{seed}"
            errs = {}
            for method, filename in (("support", old / "test_predictions.npz"),
                                     (selected, directory(selected, h, seed) / "test_iid.npz")):
                with np.load(filename) as data:
                    np.testing.assert_array_equal(data["origin_cycle"], origins)
                    np.testing.assert_array_equal(data["battery_id"], ids)
                    np.testing.assert_array_equal(data["reference"], real)
                    errs[method] = 100 * (np.median(data["samples"], axis=0) - real)
            for file, group in source.index.groupby("source_file"):
                for method, values in errs.items():
                    err = values[group.index.to_numpy()]
                    stats.append(dict(H=h, seed=seed, source_file=file, windows=len(group), method=method,
                                      rmse=np.sqrt(np.mean(err**2)), mae=np.mean(abs(err)), bias=np.mean(err)))
    pd.DataFrame(stats).to_csv(TABLE / "by_recording.csv", index=False)


def main():
    first = select()
    second = select(2)
    selected = select(3)
    rows, leads = [], []
    roster = list(dict.fromkeys(methods(first) + methods(second) + methods(selected)))
    for method in roster:
        for h in HORIZONS:
            for seed in SEEDS:
                for split in ("val", "test"):
                    verify_and_score(method, split, h, seed, selected, rows, leads)
    frame = pd.DataFrame(rows)
    assert not frame.duplicated(["method", "split", "H", "seed"]).any()
    frame.to_csv(TABLE / "all_metrics.csv", index=False)
    pd.DataFrame(leads).to_csv(TABLE / "by_lead.csv", index=False)
    groups = frame.groupby(["split", "method", "H"])
    summary = groups.mean(numeric_only=True).drop(columns="seed")
    summary["rmse_sd"] = groups.rmse.std()
    summary["mae_sd"] = groups.mae.std()
    summary = summary.reset_index()
    summary.to_csv(TABLE / "summary.csv", index=False)
    summary.groupby(["split", "method"])[["rmse", "mae", "bias", "coverage", "width_pp", "crps_pp",
                                           "common_rmse", "common_mae"]].mean().to_csv(TABLE / "macro.csv")
    source_comparison(selected)
    delta = comparison(summary, selected)
    delta.to_csv(TABLE / "comparison.csv", index=False)
    print(delta.round(5).to_string(index=False))
    print(summary.loc[summary.split == "test"].groupby("method")[["rmse","mae","coverage","crps_pp"]]
          .mean().round(5))
    bank_info = []
    for scope in ("strict", "shared"):
        for h in HORIZONS:
            bank = build_bank(h, scope)
            for i, n in enumerate(bank["valid"].sum(0).tolist(), 1):
                bank_info.append(dict(scope=scope, H=h, lead=i, bank_origins=len(bank["ids"]), eligible=n))
    pd.DataFrame(bank_info).to_csv(TABLE / "bank_sizes.csv", index=False)
    write_json(OUT / "verification.json", dict(selected=selected, methods=roster, seeds=list(SEEDS),
               checkpoints=len(roster)*12, evaluated_splits=["val", "test"],
               checks=["selection hashes", "model and sample hashes", "bank tensors", "origin cycles",
                       "target cycles", "battery identity", "measured labels", "finite trajectories", "metrics"],
               wins_vs_prior={s: int(delta[delta.split == s].better.sum()) for s in ("val", "test")}))


if __name__ == "__main__":
    main()
