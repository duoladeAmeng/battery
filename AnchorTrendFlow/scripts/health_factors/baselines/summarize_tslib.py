"""Pair held-out forecasts by battery, origin and target cycles, then score in SOH pp."""
import numpy as np
import pandas as pd
import torch

from anchortrendflow.data.lead_bank import build_bank
from run_tslib import (OUT, GRID, Forecast, check_inputs, config, folder, read,
                       ref, shared_bank)

ATF = ref.HF_RESULTS / "innovation_flow"
TABLE = OUT / "tables"
METHODS = ["DLinear", "iTransformer", "TimeMixer", "PatchTST", "AnchorTrendFlow"]
METRICS = ["rmse", "mae", "bias", "common_rmse", "common_mae"]


def verify_selection():
    saved = read(OUT / "selection.json")
    assert saved["grid"] == GRID
    for key, value in check_inputs().items():
        assert value == saved[key]
    assert len(saved["hashes"]) == 3 * 144
    for file, sha in saved["hashes"].items():
        assert ref.digest(OUT / file) == sha
    for name, profiles in GRID.items():
        scores = {}
        for profile in profiles:
            values = []
            for h in ref.HS:
                for seed in ref.SEEDS:
                    run = read(folder(name, profile, h, seed) / "run.json")
                    assert run["config"] == config(name, profile, h, seed)
                    assert run["best_epoch"] == 1 + np.argmin([r["rmse"] for r in run["history"]])
                    values.append([run["validation"][m] for m in ("rmse","mae")])
            scores[profile] = tuple(np.mean(values, axis=0))
        assert min(scores, key=scores.get) == saved["selected"][name]
    return saved["selected"]


@torch.no_grad()
def replay(dest, run, h, split, stored):
    net = Forecast(run["config"]).cuda().eval()
    net.load_state_dict(torch.load(dest / "model.pth", weights_only=True, map_location="cuda"))
    x, _ = ref.tensors(split, h, "MS")
    source = ref.windows(split, h)[0]
    result = torch.cat([net(part)[:, :, -1] for part in x.split(64)]).cpu().numpy()
    result = (result * source.scaler.scale_[0] + source.scaler.mean_[0]).astype("float32")
    np.testing.assert_allclose(result, stored, rtol=0., atol=1e-6)
    return float(np.max(np.abs(result-stored)))


def forecast(method, selected, shared, h, seed, split, meta, replay_errors):
    tag = f"H{h}_seed{seed}"
    is_atf = method == "AnchorTrendFlow"
    if is_atf:
        profile = "pyramid_local" if shared else "pyramid_local-strict"
        dest = ATF / "runs" / profile / tag
    elif method == "PatchTST":
        profile = "MS_medium"
        dest = ATF / "patchtst_shared" / tag if shared else ref.OUT / "runs" / profile / tag
    else:
        profile = selected[method]
        dest = folder(method, profile, h, seed, shared=shared)
    run = read(dest / "run.json")
    path = dest / (split + ("_iid.npz" if is_atf else "_predictions.npz"))
    test = read(dest / ("evaluation.json" if is_atf else "test.json"))
    if split == "test":
        sha = test["predictions"][path.name] if is_atf else test["prediction_sha256"]
        assert ref.digest(path) == sha
    weights = ref.digest(dest / "model.pth")
    assert weights == (test if is_atf else run)["model_sha256"]
    with np.load(path) as z:
        for key, truth in meta.items():
            np.testing.assert_array_equal(z[key], truth)
        pred = np.median(z["samples"], axis=0) if is_atf else z["prediction"]
    assert pred.shape == meta["reference"].shape and np.isfinite(pred).all()
    if shared and not is_atf:
        assert run["config"]["bank_sha256"] == ref.digest(shared_bank(h))
    if method in GRID:
        cfg = config(method, profile, h, seed)
        if shared:
            cfg.update(loss="masked_MSE", bank_sha256=ref.digest(shared_bank(h)))
        assert cfg == run["config"] and test["model_sha256"] == weights
        replay_errors.append(replay(dest, run, h, split, pred))
    truth = meta["reference"]
    scores = ref.errors(pred, truth)
    if is_atf:
        stored = test["iid"] if split == "test" else run["iid"]
    else:
        stored = test if split == "test" else run["validation"]
    for k, v in scores.items():
        assert abs(v - stored[k]) < 1e-6
    return pred, scores, profile


def main():
    selected = verify_selection()
    assert read(ATF / "selection.json")["selected"] == "pyramid_local"
    assert read(ref.OUT / "selection.json")["selected"] == "medium"
    for h in ref.HS:
        bank = torch.load(shared_bank(h), map_location="cpu", weights_only=True)
        for key, tensor in build_bank(h, "shared").items():
            assert torch.equal(tensor, bank[key])
        for name, profile in selected.items():
            for seed in ref.SEEDS:
                run = read(folder(name, profile, h, seed, shared=True) / "run.json")
                assert run["train_windows"] == len(bank["x"])
                assert run["valid_targets"] == int(bank["valid"].sum())
                assert run["best_epoch"] == 1 + np.argmin([r["rmse"] for r in run["history"]])
    rows, leads, checks = [], [], []
    anchors = pd.read_csv(ATF / "tables/by_seed.csv").set_index(["split","method","H","seed"])
    for split in ("val", "test"):
        for h in ref.HS:
            _, _, _, y, ids, origins, targets = ref.windows(split, h)
            meta = dict(reference=y, battery_id=ids, origin_cycle=origins, target_cycles=targets)
            mask = np.isin(origins, ref.windows(split, 40)[5])
            assert mask.sum() == len(ref.windows(split, 40)[5])
            for shared in (False, True):
                scope = "shared" if shared else "complete"
                for method in METHODS:
                    for seed in ref.SEEDS:
                        pred, values, profile = forecast(method, selected, shared, h, seed, split, meta, checks)
                        if method not in GRID:
                            label = (("new" if shared else "strict") if method == "AnchorTrendFlow"
                                     else ("PatchTST-shared" if shared else "PatchTST"))
                            old = anchors.loc[(split, label, h, seed)]
                            np.testing.assert_allclose([values["rmse"], values["mae"]],
                                                       [old.rmse, old.mae], atol=1e-6, rtol=0)
                        common = ref.errors(pred[mask], y[mask])
                        key = dict(split=split, pool=scope, model=method, profile=profile, H=h, seed=seed)
                        rows.append(dict(**key, windows=len(y), **values,
                                         common_windows=int(mask.sum()), common_rmse=common["rmse"],
                                         common_mae=common["mae"]))
                        for k in range(h):
                            leads.append(dict(**key, lead=k+1, **ref.errors(pred[:, k], y[:, k])))
    df = pd.DataFrame(rows)
    group = df.groupby(["split","pool","model","H"])
    assert len(df) == 240 and (group.size()==3).all()
    assert len(checks) == 144
    summary = group[METRICS].mean()
    summary["rmse_sd"] = group.rmse.std()
    summary["mae_sd"] = group.mae.std()
    macro = summary[METRICS].groupby(level=["split","pool","model"]).mean()
    df.to_csv(TABLE/"by_seed.csv", index=False)
    pd.DataFrame(leads).to_csv(TABLE/"by_lead.csv", index=False)
    summary.to_csv(TABLE/"summary.csv")
    macro.to_csv(TABLE/"macro.csv")
    comparison = []
    for pool in ("complete","shared"):
        tab = summary.loc[("test",pool)]
        mean = macro.loc[("test",pool)]
        for m in METHODS:
            rec = dict(pool=pool, model=m)
            for metric in ("rmse","mae"):
                for h in ref.HS:
                    rec[f"H{h}_{metric}"] = tab.loc[(m,h),metric]
                rec["mean_"+metric] = mean.loc[m,metric]
                rec["atf_gain_"+metric+"_pct"] = 100*(1-mean.loc["AnchorTrendFlow",metric]/mean.loc[m,metric])
            comparison.append(rec)
    result = pd.DataFrame(comparison)
    result.to_csv(TABLE/"comparison.csv", index=False)
    print(result.round(5).to_string(index=False))
    ref.write(OUT/"verification.json", dict(selected=selected, candidate_runs=144, shared_runs=36,
              tested_new_runs=72, arrays_matched=len(df), replay_count=len(checks),
              max_abs_replay_error=max(checks), atf_reference_match=True,
              data_and_checkpoint_hashes_match=True, shared_banks_match=True))


if __name__ == "__main__":
    main()
