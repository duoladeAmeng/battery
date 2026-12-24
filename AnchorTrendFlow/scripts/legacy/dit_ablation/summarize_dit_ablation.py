"""Validate the matched AnchorTrendFlow experiment and select a single configuration."""
import argparse
from functools import lru_cache
import json

import numpy as np
import pandas as pd
import torch

from run_dit_ablation import VARIANTS, run_folder, support_weight
from anchortrendflow.paths import DATA_L50, PAPER
from anchortrendflow.training import load_windows
from anchortrendflow.models.dit import AnchorTrendFlowModel
from anchortrendflow.reference_transport import ReferenceTransport
from anchortrendflow.sampling import encode_condition, forward_with_encoded_condition

METHODS = [*VARIANTS, "history_attention"]
HORIZONS = [10, 20, 30, 40]
SEEDS = range(3)
TABLES = PAPER / "tables"


@lru_cache(maxsize=12)
def inputs(h, split):
    return load_windows(DATA_L50, split, h)


@lru_cache(maxsize=2)
def shared_origins(split):
    keys = []
    for horizon in HORIZONS:
        _, _, _, _, ids, origins, _ = inputs(horizon, split)
        keys.append(set(zip(ids, origins)))
    return set.intersection(*keys)


def load_model(root):
    """Restore architecture and scale statistics directly from the saved run."""
    record = json.loads((root / "run.json").read_text(encoding="utf-8"))
    rms = record.get("offset_rms")
    model = AnchorTrendFlowModel(
        input_dim=50 + record["future_length"], input_shape=(1, 50, 9),
        num_channels=16, num_blocks=4, mask_size=50, encoder=record["encoder"],
        history_attention=record.get("history_attention", False),
        offset_rms=torch.tensor(rms) if rms is not None else None,
    )
    model.load_state_dict(torch.load(root / "model.pth", map_location="cpu", weights_only=True))
    return model.eval()


@torch.inference_mode()
def verify_run(method, h, seed, record):
    root = run_folder(method, h, seed)
    expected = dict(history_length=50, future_length=h, seed=seed, draws=10, epochs=500,
                    model="AnchorTrendFlow", encoder="multiscale_trend", target_mode="delta",
                    flow_source="reference_transport", zero_hf=False, horizon_conditioning=False,
                    train_batteries=["CS2_35", "CS2_36"], val_batteries=["CS2_37"],
                    test_batteries=["CS2_38"], history_attention=method == "history_attention")
    for key, value in expected.items():
        if record[key] != value:
            raise ValueError(f"Unexpected {key} in {root}")
    penalty = support_weight(h) if method in ("support", "support_loss") else float(method in ("anchor", "both"))
    assert record.get("anchor_penalty", 0) == penalty
    assert (record.get("offset_rms") is not None) == (method in ("scale", "both", "support"))
    assert len(record["train_loss"]) == 500 and np.isfinite(record["train_loss"]).all()
    model = load_model(root)
    data, x, y, *_ = inputs(h, "train")
    assert len(x) == record["train_windows"]
    offsets = torch.from_numpy(y - x[:, -1:, 0])
    if model.offset_velocity is not None:
        torch.testing.assert_close(model.offset_velocity.rms, offsets.square().mean(0).sqrt())
    bank = torch.load(root / "reference.pth", map_location="cpu", weights_only=True)
    keys = torch.from_numpy(x)[:, :, [0, 1, 3, 4]]
    torch.testing.assert_close(bank["keys"], keys - keys.mean(1, keepdim=True))
    torch.testing.assert_close(bank["offsets"], offsets)
    np.testing.assert_allclose(float(bank["soh_scale"]), data.scaler.scale_[0], rtol=1e-6)
    condition = torch.from_numpy(x[:5])
    state = torch.cat((condition[:, :, 0], offsets[:5]), 1)
    t = torch.linspace(0, 1, 5)
    velocity = model(state, t, condition)
    cached = forward_with_encoded_condition(model, state, t, encode_condition(model, condition))
    torch.testing.assert_close(velocity, cached)
    assert torch.isfinite(velocity).all() and torch.count_nonzero(velocity[:, :50]) == 0
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@lru_cache(maxsize=4)
def reference_module(h):
    data, x, y, *_ = inputs(h, "train")
    return ReferenceTransport(torch.from_numpy(x), torch.from_numpy(y - x[:, -1:, 0]),
                              data.scaler.scale_[0])


def before_reference(samples, x, h, scaler):
    """Invert the archived median translation using the invariant draw variance."""
    scale, mean = float(scaler.scale_[0]), float(scaler.mean_[0])
    adjusted = torch.from_numpy((samples - mean) / scale - x[None, :, -1:, 0])
    module = reference_module(h)
    history = torch.from_numpy(x)
    _, reference, gain = module(history, adjusted)
    center = torch.quantile(adjusted, 0.5, dim=0)
    assert torch.all(gain > 0)
    original = reference + (center - reference) / gain
    restored, _, _ = module(history, adjusted + (original - center))
    torch.testing.assert_close(restored, adjusted, atol=2e-5, rtol=1e-5)
    return (original.numpy() + x[:, -1:, 0]) * scale + mean, float(gain.min())


def measure(method, h, seed, split, record):
    root = run_folder(method, h, seed)
    ds, x, _, actual, ids, origins, cycles = inputs(h, split)
    with np.load(root / f"{split}_predictions.npz") as bundle:
        for key, expected in (("reference", actual), ("origin_cycle", origins),
                              ("target_cycles", cycles), ("battery_id", ids)):
            np.testing.assert_array_equal(bundle[key], expected)
        samples = bundle["samples"]
    assert samples.shape == (10, len(x), h) and np.isfinite(samples).all()
    anchor = x[:, -1:, 0] * ds.scaler.scale_[0] + ds.scaler.mean_[0]
    error = 100 * (np.median(samples, axis=0) - actual)
    raw, min_gain = before_reference(samples, x, h, ds.scaler)
    raw_error = (raw - actual) * 100
    shared = shared_origins(split)
    matched = np.array([key in shared for key in zip(ids, origins)])
    assert matched.sum() == len(shared) > 0
    low, high = np.quantile(samples, [.1, .9], axis=0)
    # CRPS for the empirical distribution. The order statistic identity avoids
    # forming a draw-by-draw distance tensor for every window and lead.
    draws = len(samples)
    rank_weight = 2 * np.arange(1, draws + 1) - draws - 1
    dispersion = (rank_weight[:, None, None] * np.sort(samples, axis=0)).sum(0) / draws**2
    crps = np.abs(samples - actual).mean(0) - dispersion
    row = dict(method=method, split=split, H=h, seed=seed, windows=len(x),
               rmse=float(np.mean(error**2)**.5), mae=float(np.abs(error).mean()),
               bias=float(error.mean()), coverage=float(((low <= actual) & (actual <= high)).mean()),
               width_pp=float((high-low).mean()*100),
               crps_pp=float(crps.mean()*100),
               raw_rmse=float(np.mean(raw_error**2)**.5), raw_mae=float(np.abs(raw_error).mean()),
               min_gain=min_gain,
               common_windows=len(shared), common_rmse=float(np.mean(error[matched]**2)**.5),
               common_mae=float(np.abs(error[matched]).mean()),
               persistence_rmse=float(np.mean((100*(anchor-actual))**2)**.5))
    for key in ("rmse", "mae"):
        np.testing.assert_allclose(row[key], record["metrics"][split][f"soh_{key}_percentage_points"], atol=2e-6)
    by_lead = pd.DataFrame(dict(method=method, split=split, H=h, seed=seed,
                                lead=np.arange(1, h+1), rmse=np.mean(error**2, axis=0)**.5,
                                mae=np.abs(error).mean(0), bias=error.mean(0)))
    return row, by_lead


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    completed = [h for h in HORIZONS if all((run_folder(m, h, s) / "run.json").exists()
                                             for m in METHODS for s in SEEDS)]
    if not completed:
        raise RuntimeError("Awaiting the first complete set of paired runs")
    if not args.validation_only and completed != HORIZONS:
        raise RuntimeError(f"Incomplete matched experiment, finished horizons {completed}")
    rows, leads, params = [], [], {}
    for split in (["val"] if args.validation_only else ["val", "test"]):
        for h in completed:
            for m in METHODS:
                for s in SEEDS:
                    info = json.loads((run_folder(m, h, s) / "run.json").read_text(encoding="utf-8"))
                    if split == "val":
                        params[m] = verify_run(m, h, s, info)
                    row, by_lead = measure(m, h, s, split, info)
                    rows.append(row)
                    leads.append(by_lead)
        if split == "val":
            validation = pd.DataFrame(rows)
            # Added after the initial comparison, for attribution only.
            candidates = validation[validation.method != "support_loss"]
            scores = candidates.groupby("method").rmse.mean().sort_values()
            print(validation.groupby(["method","H"]).rmse.mean().unstack().round(5))
            if args.validation_only:
                return
            decision = {"criterion": "mean validation RMSE over 4 horizons and 3 seeds",
                        "chosen": scores.index[0], "validation_rmse": scores.to_dict(),
                        "trainable_parameters": params}
            (PAPER/"selection.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    frame = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TABLES/"all_metrics.csv", index=False)
    pd.concat(leads, ignore_index=True).to_csv(TABLES/"by_lead.csv", index=False)
    summary = frame.groupby(["split", "method", "H"]).agg(
        windows=("windows", "first"), rmse=("rmse", "mean"), rmse_sd=("rmse", "std"),
        mae=("mae", "mean"), mae_sd=("mae", "std"), bias=("bias","mean"),
        coverage=("coverage", "mean"), width_pp=("width_pp","mean"), crps_pp=("crps_pp","mean"),
        common_windows=("common_windows","first"), common_rmse=("common_rmse","mean"),
        common_mae=("common_mae","mean"),
        raw_rmse=("raw_rmse","mean"), raw_mae=("raw_mae","mean"), min_gain=("min_gain","min"),
        persistence_rmse=("persistence_rmse", "mean")).reset_index()
    summary.to_csv(TABLES/"summary.csv", index=False)
    print(decision)
    print(summary[summary.split=="test"].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
