"""Verify paired-input checkpoints, align forecast origins and score in SOH points."""
import numpy as np
import pandas as pd
import torch

from anchortrendflow.data.capacity import PAIRED_DATA
from anchortrendflow.data.capacity_windows import CapacityWindows
from anchortrendflow.experiments import baselines as ref
from anchortrendflow.experiments import capacity as cap
from anchortrendflow.paths import DATA_L50, HF_RESULTS, PAIRED_BASELINES as OUT
from train_baselines import (PROFILES, EXTRA, POOLS, ATF, MASKED, batches, configuration,
                             directory, predict_history)

TABLE = OUT / "tables"
METRICS = ["rmse", "mae", "bias", "common_rmse", "common_mae"]


def support(source, pool, h, data):
    x, y, mask = data["train"]
    path = directory(pool, ATF, h, 0).parent / "bank.npz"
    with np.load(path, allow_pickle=False) as saved:
        bank, scale = cap.unpack_bank(saved, h, "cpu")
        if pool == "shared":
            for key, arr in source.bank().items():
                np.testing.assert_array_equal(saved[key], arr)
    np.testing.assert_array_equal(source.scale, scale)
    assert torch.equal(bank["x"], x.roll(1, 2))
    assert torch.equal(bank["valid"], torch.ones_like(y, dtype=torch.bool) if mask is None else mask)
    torch.testing.assert_close(y, bank["offset"]+x[:, -1:, -1], rtol=0, atol=1e-6)
    if pool == "shared":
        assert ref.digest(path) == ref.digest(directory(pool, MASKED, h, 0).parent / "bank.npz")
    return dict(pool=pool, H=h, origins=len(x), valid_pairs=int(bank["valid"].sum()),
                complete_windows=len(source.windows("train", h)["reference"]),
                val_windows=len(data["val"][0]), test_windows=len(data["test"][0]))


def audit(name, pool, h, seed, counts, inputs, source, signature, rows, leads, checks):
    path = directory(pool, name, h, seed)
    record = ref.read(path / "run.json")
    cfg = record["config"]
    flow = name in (ATF, MASKED)
    expected = counts["complete_windows"] if name == ATF else counts["origins"]
    assert record["train_windows"] == expected and record["valid_pairs"] == counts["valid_pairs"]
    sha = ref.digest(path / "model.pth")
    if flow:
        assert cfg["seed"] == seed and cfg["horizon"] == h and cfg["paired_curves"]
        assert record["verified"] and record["bank_origins"] == counts["origins"]
        assert cfg["bank"] == ("strict" if pool == "complete" else "shared")
        assert (cfg.get("supervision") == "masked") == (name == MASKED)
        if name == MASKED:
            assert cfg["support_prior"]
        for key, value in ref.read(cap.PAIRED_OUT / "selection.json").items():
            assert cfg[key] == value
    else:
        assert cfg == configuration(name, pool, h, seed)
        assert record["model_sha256"] == sha and signature == record["signature"]
        assert record["best_epoch"] == 1 + np.argmin([r["rmse"] for r in record["history"]])
    for split in ("val", "test"):
        x, meta = inputs[split]
        w = source.windows(split, h)
        truth = meta["reference"]
        file = path / (split + ("_iid.npz" if flow else "_predictions.npz"))
        with np.load(file, allow_pickle=False) as saved:
            for key, value in meta.items():
                np.testing.assert_array_equal(saved[key], value)
            if flow:
                replay = cap.predict_capacity(path, w["curves_ah"], w["capacity_ah"], "cuda")
                raw = saved["samples"]
                assert raw.shape == (10, len(x), h)
                pred = np.median(raw, axis=0)
            else:
                replay = predict_history(path, w["curves_ah"], w["capacity_ah"], "cuda")
                pred = raw = saved["prediction"]
        np.testing.assert_allclose(replay, raw, rtol=0, atol=1e-6)
        assert pred.shape == truth.shape and np.isfinite(pred).all()
        scores = ref.errors(pred, truth)
        for key, value in scores.items():
            assert abs(record[split][key]-value) < 1e-6
        if not flow and split == "val":
            assert abs(scores["rmse"]-min(r["rmse"] for r in record["history"])) < 1e-6
        common = np.isin(meta["origin_cycle"], source.windows(split, 40)["origin_cycle"])
        assert common.sum() == (21 if split == "val" else 26)
        shared = ref.errors(pred[common], truth[common])
        key = dict(split=split, pool=pool, model=name, H=h, seed=seed)
        rows.append(dict(**key, windows=len(pred), **scores, common_windows=int(common.sum()),
                         common_rmse=shared["rmse"], common_mae=shared["mae"],
                         trainable=record["trainable"], train_windows=expected,
                         best_epoch=record.get("best_epoch", cfg["epochs"]),
                         val_curve_effect_pp=record.get("val_curve_effect_pp")))
        for j in range(h):
            leads.append(dict(**key, lead=j+1, **ref.errors(pred[:, j], truth[:, j])))
        checks.append(dict(**key, model_sha256=sha, predictions_sha256=ref.digest(file),
                           replay_max_abs=float(abs(replay-raw).max())))


def previous():
    old = pd.read_csv(HF_RESULTS / "tslib/tables/by_seed.csv")
    masked = pd.read_csv(HF_RESULTS / "masked_flow/tables/by_seed.csv")
    more = masked[masked.method == "sparse_prior"].assign(pool="shared", model=MASKED)
    return pd.concat([old, more], ignore_index=True)


def summarize(frame):
    keys = ["split", "pool", "model", "H"]
    group = frame.groupby(keys)
    assert (group.size() == len(ref.SEEDS)).all()
    summary = group[METRICS].mean()
    summary["rmse_sd"], summary["mae_sd"] = group.rmse.std(), group.mae.std()
    macro = summary[METRICS].groupby(level=keys[:3]).mean()
    frame.to_csv(TABLE / "by_seed.csv", index=False)
    summary.to_csv(TABLE / "summary.csv")
    macro.to_csv(TABLE / "macro.csv")
    comparison = []
    for (pool, model), row in macro.loc["test"].iterrows():
        block = summary.loc[("test", pool, model)]
        pairs = {f"H{h}_{m}": block.loc[h, m] for h in ref.HS for m in ("rmse", "mae")}
        comparison.append(dict(pool=pool, model=model, **pairs, rmse=row.rmse, mae=row.mae))
    pd.DataFrame(comparison).to_csv(TABLE / "comparison.csv", index=False)
    old = previous()
    key = keys + ["seed"]
    cols = ["rmse", "mae"]
    change = frame[key + cols].merge(old[key + cols], on=key, validate="one_to_one",
                                     suffixes=("", "_hf"))
    assert len(change) == len(old)
    for metric in cols:
        change[metric+"_gain"] = change[metric+"_hf"] - change[metric]
    change.to_csv(TABLE / "changes_by_seed.csv", index=False)
    totals = change.drop(columns=["H", "seed"]).groupby(keys[:3]).mean()
    for metric in cols:
        totals[metric+"_gain_pct"] = 100 * totals[metric+"_gain"] / totals[metric+"_hf"]
    totals.to_csv(TABLE / "changes.csv")
    sensitivity = frame[frame.split == "val"].groupby(["pool", "model"]).val_curve_effect_pp
    sensitivity.agg(["count", "min", "mean", "max"]).query("count > 0").to_csv(TABLE / "sensitivity.csv")
    print(macro.loc["test"].round(6).to_string())


def main():
    source = CapacityWindows(paired=True)
    assert {**ref.read(HF_RESULTS / "tslib/selection.json")["selected"],
            "PatchTST": ref.read(HF_RESULTS / "patchtst/selection.json")["selected"]} == PROFILES
    signature = {p.name: ref.digest(p) for p in (PAIRED_DATA, DATA_L50 / "processed/window_index.csv")}
    rows, leads, checks, supports = [], [], [], []
    for pool in POOLS:
        names = [*PROFILES, ATF, *EXTRA] + ([MASKED] if pool == "shared" else [])
        for h in ref.HS:
            data = batches(source, h, pool, "cpu")
            counts = support(source, pool, h, data)
            supports.append(counts)
            for split in ("val", "test"):
                legacy = HF_RESULTS / f"innovation_flow/runs/pyramid_local/H{h}_seed0/{split}_iid.npz"
                with np.load(legacy, allow_pickle=False) as saved:
                    for key, arr in data[split][1].items():
                        if key == "reference":
                            np.testing.assert_allclose(arr, saved[key], rtol=0, atol=1e-7)
                        else:
                            np.testing.assert_array_equal(arr, saved[key])
            for name in names:
                for seed in ref.SEEDS:
                    audit(name, pool, h, seed, counts, data, source, signature, rows, leads, checks)
            print(f"Verified {pool} H{h}", flush=True)
    assert len(rows) == len(checks) == 360
    TABLE.mkdir(exist_ok=True)
    pd.DataFrame(supports).to_csv(TABLE / "support.csv", index=False)
    pd.DataFrame(leads).to_csv(TABLE / "by_lead.csv", index=False)
    pd.DataFrame(checks).to_csv(TABLE / "verification.csv", index=False)
    summarize(pd.DataFrame(rows))
    ref.write(OUT / "verification.json", dict(runs=len(rows)//2, replays=len(checks),
              replay_max_abs=max(r["replay_max_abs"] for r in checks), signature=signature,
              profiles=PROFILES, horizons=ref.HS, seeds=ref.SEEDS))


if __name__ == "__main__":
    main()
