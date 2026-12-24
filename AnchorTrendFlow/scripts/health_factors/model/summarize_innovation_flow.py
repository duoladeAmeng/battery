"""Recompute matched L50 scores from saved trajectories and verify the locked run."""
import numpy as np
import pandas as pd
import torch

from evaluate_innovation_flow import (OUT, HS, SEEDS, PREV, PATCH, base, check_bank,
                                      check_record, digest, directory, lock_selection, read,
                                      variants)

TABLE = OUT / "tables"


def matched(path, meta):
    with np.load(path) as item:
        for key, expected in meta.items():
            np.testing.assert_array_equal(item[key], expected)
        if "samples" in item:
            paths = item["samples"]
            assert paths.shape == (10, *meta["reference"].shape)
        else:
            paths = item["prediction"][None, :, :]
        assert np.isfinite(paths).all()
        return paths


def score(samples, y, mask):
    error = (np.median(samples, axis=0).astype(float) - y) * 100
    ae = np.abs(error)
    row = dict(rmse=np.sqrt((error**2).mean()), mae=ae.mean(), bias=error.mean(),
               common_rmse=np.sqrt((error[mask]**2).mean()), common_mae=ae[mask].mean(),
               median_abs=np.median(ae), p95=np.percentile(ae, 95), over_2pp=np.mean(ae > 2))
    if len(samples) > 1:
        low, high = np.quantile(samples, [.1, .9], axis=0)
        d = np.arange(1, len(samples)+1)
        dispersion = (((2*d - len(d) - 1)[:, None, None] * np.sort(samples, axis=0)).sum(0)
                      / len(d)**2)
        row.update(coverage=((low <= y) & (y <= high)).mean(), width_pp=100*(high-low).mean(),
                   crps_pp=100*(np.abs(samples-y).mean(0) - dispersion).mean())
    return row, error


@torch.inference_mode()
def frozen(cfg, split):
    """Analytic flow for the same starting noise when the DiT gate is fixed at 0.5."""
    h = cfg["horizon"]
    src, x, *_ = base.windows(split, h)
    model = base.make_model(cfg)
    cond = model.reference_attention(None, base.memory(cfg, split))
    offset, diff, scale, lag = cond.unbind(-1)
    rms = model.offset_velocity.rms
    factor = torch.rsqrt(1 + cfg["lag_precision"]*(rms/lag.clamp_min(1e-3)).square()).clamp_min(.25)
    center = offset + .5*diff
    generator = torch.Generator(device=base.DEVICE).manual_seed(50000 + cfg["seed"])
    noise = torch.randn(10, len(x), 50+h, generator=generator, device=base.DEVICE)[:, :, 50:]
    anchor = torch.as_tensor(x[:, -1:, 0], device=base.DEVICE)
    def invert(z):
        return ((z + anchor)*float(src.scaler.scale_[0]) + float(src.scaler.mean_[0])).cpu().numpy()
    return {"fixed_gate": invert(center + noise*rms*scale*factor),
            "center_only": invert(center[None])}


def predictions(winner, split, h, seed, meta):
    for name in variants(winner):
        folder = directory(name, h, seed)
        cfg = check_record(name, h, seed)["config"]
        check_bank(h, cfg["bank"])
        verify = read(folder / "evaluation.json")
        assert verify["model_sha256"] == digest(folder / "model.pth")
        path = folder / f"{split}_iid.npz"
        if split == "test":
            assert digest(path) == verify["predictions"][path.name]
        result = matched(path, meta)
        if name == winner:
            yield "new", result
            for label, samples in frozen(cfg, split).items():
                yield label, samples
        else:
            yield name.split("-")[-1], result
    folder = OUT / "patchtst_shared" / f"H{h}_seed{seed}"
    record = read(folder / "run.json")
    assert record["model_sha256"] == digest(folder / "model.pth")
    assert record["config"]["bank_sha256"] == digest(OUT / "banks" / f"shared_H{h}.pth")
    config = read(PATCH / "runs/MS_medium" / folder.name / "run.json")["config"]
    assert record["config"] == dict(config, loss="masked_MSE", bank_sha256=record["config"]["bank_sha256"])
    bank = base.build_bank(h, "shared")
    assert record["valid_targets"] == int(bank["valid"].sum()) and record["train_windows"] == len(bank["x"])
    path = folder / f"{split}_predictions.npz"
    result = matched(path, meta)
    stats = read(folder / "test.json") if split == "test" else record["validation"]
    if split == "test":
        assert digest(path) == stats["prediction_sha256"]
    err = 100*(result[0].astype(float) - meta["reference"])
    np.testing.assert_allclose([np.sqrt((err**2).mean()), np.abs(err).mean()],
                               [stats["rmse"], stats["mae"]], atol=1e-7, rtol=0)
    yield "PatchTST-shared", result
    prior = PREV / "runs/relative_p0_e100" / f"H{h}_seed{seed}"
    oldfile = prior / f"{split}_iid.npz"
    if split == "test":
        assert digest(oldfile) == read(prior / "evaluation.json")["predictions"][oldfile.name]
    yield "previous", matched(oldfile, meta)
    for label, profile in (("PatchTST", "MS_medium"), ("PatchTST-S", "S_medium"),
                           ("PatchTST-default", "MS_tslib")):
        folder = PATCH / "runs" / profile / f"H{h}_seed{seed}"
        path = folder / f"{split}_predictions.npz"
        if split == "test":
            assert digest(path) == read(folder / "test.json")["prediction_sha256"]
        yield label, matched(path, meta)


def audit_pool(h):
    """Check that all complete training examples survive the shared mask and labels are real."""
    source = base.windows("train", h)[0]
    bank = base.build_bank(h, "shared")
    strict = base.build_bank(h, "strict")
    def origins(pool):
        return list(zip(pool["ids"].tolist(), pool["origin"].tolist()))
    pos = {key: i for i, key in enumerate(origins(bank))}
    assert len(pos) == len(bank["x"])
    subset = [pos[key] for key in origins(strict)]
    assert bank["valid"][subset].all()
    torch.testing.assert_close(strict["x"], bank["x"][subset], rtol=0., atol=0.)
    torch.testing.assert_close(strict["offset"], bank["offset"][subset], rtol=0., atol=1e-6)
    for i, name in enumerate(base.TRAIN_IDS):
        use = bank["ids"] == i
        mask = bank["valid"][use].numpy()
        origin = bank["origin"][use].numpy()
        target = origin[:, None] + np.arange(1, h+1)
        actual = source.labels.loc[name].loc[target[mask]]
        assert actual.label_valid.all() and actual.split.eq("train").all()
        values = (bank["x"][use, -1, :1] + bank["offset"][use]).numpy()
        raw = values[mask] * source.scaler.scale_[0] + source.scaler.mean_[0]
        np.testing.assert_allclose(raw, actual.SOH_raw.to_numpy(), rtol=0., atol=1e-6)
    return dict(H=h, complete_windows=len(subset), shared_windows=len(pos),
                eligible_pairs=int(bank["valid"].sum()), val_windows=len(base.windows("val", h)[1]),
                test_windows=len(base.windows("test", h)[1]))


def main():
    winner = lock_selection()
    pools = pd.DataFrame(audit_pool(h) for h in HS)
    pools.to_csv(TABLE / "pool.csv", index=False)
    rows, leads, groups, checks = [], [], [], {}
    for split in ("val", "test"):
        for h in HS:
            source, x, _, actual, ids, origins, targets = base.windows(split, h)
            mask = np.isin(origins, base.windows(split, 40)[5])
            assert int(mask.sum()) == len(base.windows(split, 40)[5])
            meta = dict(reference=actual, battery_id=ids, origin_cycle=origins, target_cycles=targets)
            for seed in SEEDS:
                for label, samples in predictions(winner, split, h, seed, meta):
                    if label == "new":
                        root = directory(winner, h, seed)
                        features = source.clean.loc[ids[0]]
                        cols = ["SOH"] + [f"HF{i}" for i in range(1, 9)]
                        raw = np.stack([features.loc[o-49:o, cols].values for o in origins])
                        replay = base.predict_history(root, raw)
                        np.testing.assert_allclose(samples, replay, atol=1e-6, rtol=0)
                        checks[f"{split}_H{h}_s{seed}"] = float(np.max(np.abs(samples-replay)))
                    info = dict(method=label, split=split, H=h, seed=seed)
                    values, err = score(samples, actual, mask)
                    rows.append(dict(**info, windows=len(x), common_windows=int(mask.sum()), **values))
                    for k in range(h):
                        leads.append(dict(**info, lead=k+1, rmse=np.mean(err[:, k]**2)**.5,
                                          mae=np.abs(err[:, k]).mean()))
                    for file, sub in source.index.groupby("source_file"):
                        e = err[sub.index.to_numpy()]
                        groups.append(dict(**info, source_file=file, windows=len(sub),
                                           rmse=np.mean(e**2)**.5, mae=np.abs(e).mean()))
    frame = pd.DataFrame(rows)
    assert not frame.duplicated(["method", "split", "H", "seed"]).any()
    frame.to_csv(TABLE / "by_seed.csv", index=False)
    pd.DataFrame(leads).to_csv(TABLE / "by_lead.csv", index=False)
    pd.DataFrame(groups).to_csv(TABLE / "by_recording.csv", index=False)
    grouped = frame.groupby(["split", "method", "H"])
    summary = grouped.mean(numeric_only=True).drop(columns="seed")
    assert grouped.size().eq(3).all()
    summary["rmse_sd"] = grouped.rmse.std()
    summary["mae_sd"] = grouped.mae.std()
    summary.to_csv(TABLE / "summary.csv")
    macro = summary.drop(columns=["windows", "common_windows", "rmse_sd", "mae_sd"]).groupby(
        level=["split", "method"]).mean()
    macro.to_csv(TABLE / "macro.csv")
    prior = pd.read_csv(PATCH / "tables/summary.csv").set_index(["split", "method", "H"])
    for ref, old in [("PatchTST", "PatchTST"), ("previous", "AnchorTrendFlow")]:
        for metric in ["rmse", "mae"]:
            np.testing.assert_allclose(summary.xs(ref, level="method")[metric],
                                       prior.xs(old, level="method")[metric], atol=1e-6, rtol=0)
    delta = []
    for h in (*HS, "mean"):
        table = macro.loc["test"] if h == "mean" else summary.loc["test"].xs(h, level="H")
        for metric in ("rmse", "mae"):
            p, prev, new, strict = table.loc[["PatchTST", "previous", "new", "strict"], metric]
            shared = table.loc["PatchTST-shared", metric]
            delta.append(dict(H=h, metric=metric, PatchTST=p, previous=prev, new=new, strict=strict,
                              PatchTST_shared=shared, gain_vs_shared_pct=100*(1-new/shared),
                              gain_vs_patchtst_pct=100*(1-new/p), gain_vs_previous_pct=100*(1-new/prev)))
    compare = pd.DataFrame(delta)
    compare.to_csv(TABLE / "comparison.csv", index=False)
    test = frame[frame.split == "test"].set_index(["method", "H", "seed"])[["rmse", "mae"]]
    wins = (test.loc["new"] < test.loc["PatchTST"]).sum()
    vs_shared = (test.loc["new"] < test.loc["PatchTST-shared"]).sum()
    print(compare.round(5).to_string(index=False))
    print(macro.loc["test"].round(5).to_string())
    base.write_json(OUT / "verification.json", dict(selected=winner, data_hashes_match=True,
                    original_checks="origins, cells, target cycles, labels, prior metrics, predictions and bank hashes",
                    trained=len(list((OUT/"runs").glob("*/*/run.json"))),
                    tested=len(list((OUT/"runs").glob("*/*/evaluation.json"))),
                    patchtst_shared_runs=len(list((OUT/"patchtst_shared").glob("*/test.json"))),
                    wins_vs_patchtst_shared=vs_shared.to_dict(),
                    matches_per_seed=wins.to_dict(), max_replay_error=checks))


if __name__ == "__main__":
    main()
