"""Recompute paired CALCE scores and replay masked forecasts from raw histories."""
import numpy as np
import pandas as pd

from evaluate_masked_flow import (OUT, PREV, ORIGINAL, VARIANTS, HS, SEEDS, TABLE, base,
                                  directory, digest, read, lock_selection, metadata)
from summarize_innovation_flow import matched, score


def location(name, h, seed):
    if name == "previous":
        return PREV / "runs" / ORIGINAL / f"H{h}_seed{seed}"
    return directory(name, h, seed)


def main():
    chosen = lock_selection()
    original = pd.read_csv(PREV / "tables/by_seed.csv").query("method == 'new'").set_index(["split","H","seed"])
    methods = ["previous", *VARIANTS]
    rows, lead_rows, checks, counts = [], [], [], []
    for h in HS:
        bank = base.build_bank(h, "shared")
        valid = bank["valid"]
        per_lead = valid.sum(0).numpy()
        for k, count in enumerate(per_lead):
            counts.append(dict(H=h, lead=k+1, origins=len(valid), observed=count,
                               complete=int(valid.all(1).sum()), support_factor=per_lead.max()/count))
        for split in ("val","test"):
            meta = metadata(split, h)
            y = meta["reference"]
            source = base.windows(split, h)[0]
            origins = meta["origin_cycle"]
            common = np.isin(origins, base.windows(split, 40)[5])
            assert int(common.sum()) == len(base.windows(split, 40)[5])
            cols = ["SOH"] + [f"HF{i}" for i in range(1, 9)]
            cell = source.clean.loc[meta["battery_id"][0]]
            raw = np.stack([cell.loc[o-49:o, cols].values for o in origins])
            for name in methods:
                for seed in SEEDS:
                    folder = location(name, h, seed)
                    path = folder / f"{split}_iid.npz"
                    item = read(folder / "evaluation.json")
                    assert item["model_sha256"] == digest(folder / "model.pth")
                    if split == "test":
                        assert item["predictions"][path.name] == digest(path)
                    elif name == "previous":
                        assert read(PREV/"selection.json")["hashes"][path.relative_to(PREV).as_posix()] == digest(path)
                    samples = matched(path, meta)
                    keys = dict(split=split, method=name, H=h, seed=seed)
                    replay = base.predict_history(folder, raw)
                    np.testing.assert_allclose(replay, samples, atol=1e-6, rtol=0.)
                    checks.append(dict(**keys, max_error=float(np.abs(replay-samples).max())))
                    values, error = score(samples, y, common)
                    if name == "previous":
                        old = original.loc[(split,h,seed)]
                        for key in values:
                            assert abs(old[key]-values[key]) < 1e-6
                    rows.append(dict(**keys, windows=len(y), **values))
                    for k in range(h):
                        err = error[:, k]
                        lead_rows.append(dict(**keys, lead=k+1, observed=int(per_lead[k]),
                                              rmse=np.mean(err**2)**.5, mae=np.abs(err).mean()))
            print(f"Checked {split} H{h}", flush=True)
    frame = pd.DataFrame(rows)
    assert len(frame)==120 and not frame.duplicated(["method","split","H","seed"]).any()
    frame.to_csv(TABLE/"by_seed.csv", index=False)
    pd.DataFrame(counts).to_csv(TABLE/"support.csv", index=False)
    pd.DataFrame(checks).to_csv(TABLE/"replay.csv", index=False)
    pd.DataFrame(lead_rows).to_csv(TABLE/"by_lead.csv", index=False)
    groups = frame.groupby(["split","method","H"])
    agg = groups.mean(numeric_only=True).drop(columns="seed")
    macro = agg.drop(columns="windows").groupby(level=["split","method"]).mean()
    agg["rmse_sd"] = groups.rmse.std()
    agg["mae_sd"] = groups.mae.std()
    agg.to_csv(TABLE/"summary.csv")
    macro.to_csv(TABLE/"macro.csv")
    comparison = []
    for h in (*HS,"mean"):
        tab = macro.loc["test"] if h=="mean" else agg.loc["test"].xs(h,level="H")
        for metric in ("rmse","mae","coverage","width_pp","crps_pp"):
            row = dict(H=h,metric=metric,**tab[metric].to_dict())
            if metric in ("rmse","mae","crps_pp"):
                row["gain_vs_previous_pct"] = 100*(1-row[chosen]/row["previous"])
                row["gain_vs_steps_control_pct"] = 100*(1-row[chosen]/row["steps_control"])
            comparison.append(row)
    pd.DataFrame(comparison).to_csv(TABLE/"comparison.csv", index=False)
    results = frame.query("split == 'test'").set_index(["method","H","seed"])[["rmse","mae"]]
    others = pd.read_csv(PREV.parent / "tslib/tables/by_seed.csv")
    others = others.query("pool == 'shared' and split == 'test'").set_index(["model","H","seed"])[["rmse","mae"]]
    comparison = {}
    for source, names in [(results, [n for n in methods if n!=chosen]),
                          (others, ["DLinear","iTransformer","TimeMixer","PatchTST"])]:
        for name in names:
            scores = source.loc[name].sort_index()
            current = results.loc[chosen].sort_index()
            assert scores.index.equals(current.index)
            wins = (current < scores).sum()
            means = scores.groupby(level="H").mean()
            h_wins = (current.groupby(level="H").mean() < means).sum()
            comparison[name] = dict(seed_wins=wins.to_dict(), horizon_wins=h_wins.to_dict(),
                                    macro=means.mean().to_dict())
    base.write_json(OUT / "verification.json", dict(selected=chosen, training_runs=48,
                      checked_arrays=len(checks), max_replay_error=max(x["max_error"] for x in checks),
                      matched_training_masks=True, prior_metrics_match=True, comparisons=comparison))
    print(macro[["rmse","mae","coverage","width_pp","crps_pp"]].round(6).to_string())


if __name__ == "__main__":
    main()
