"""Train and evaluate AnchorTrendFlow on causal CALCE SOH+HF history windows.

The bundled data and frozen battery split come from audited CALCE preprocessing
project. Forecast origin is after the final observed cycle in each window.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from diffusers.optimization import get_cosine_schedule_with_warmup
from flow_matching.path import AffineProbPath
from flow_matching.path.scheduler import CondOTScheduler
from flow_matching.solver import ODESolver

from anchortrendflow.flow_matching import AnalogTrajectoryInitializer, TrajectoryInitializer, train_step
from anchortrendflow.models.dit import AnchorTrendFlowModel, InitializerNet
from anchortrendflow.paths import DATA_L16, ROOT
from anchortrendflow.reference_transport import ReferenceTransport
from anchortrendflow.sampling import CachedConditionFlowModel, encode_condition


DEFAULT_DATA_ROOT = DATA_L16


def load_windows(data_root: Path, split: str, horizon: int):
    from anchortrendflow.data.window_dataset import WindowDataset

    source = WindowDataset(data_root, split, horizon)
    rows = [source[i] for i in range(len(source))]
    x = np.stack([r["X"] for r in rows]).astype("float32")
    y = np.stack([r["Y"][:, 0] for r in rows]).astype("float32")
    raw = np.stack([r["Y_raw"][:, 0] for r in rows]).astype("float32")
    origins = np.array([r["history_cycles"][-1] for r in rows])
    targets = np.stack([r["target_cycles"] for r in rows])
    batteries = np.array([r["battery_id"] for r in rows])
    assert x.shape[2] == 9 and x.shape[1] == int(source.index.L.iloc[0]) and y.shape[1:] == (horizon,)
    assert np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(raw).all()
    assert np.all(targets[:, 0] == origins + 1)
    assert np.all(np.diff(targets, axis=1) == 1)
    return source, x, y, raw, batteries, origins, targets


@torch.inference_mode()
def predict(model: AnchorTrendFlowModel, initializer: InitializerNet, x: np.ndarray,
            draws: int, batch_size: int, device: torch.device) -> np.ndarray:
    model.eval()
    solver = ODESolver(CachedConditionFlowModel(model).to(device))
    time_grid = torch.linspace(0, 1, 10, device=device)
    predictions = []
    for draw in range(draws):
        chunks = []
        for start in range(0, len(x), batch_size):
            history = torch.from_numpy(x[start:start + batch_size]).to(device)
            context = encode_condition(model, history)
            initial = initializer(torch.randn(len(history), model.mask.shape[-1], device=device),
                                  history[:, :, 0], history)
            final = solver.sample(time_grid=time_grid, x_init=initial, method="dopri5",
                                  step_size=None, return_intermediates=True,
                                  model_extras=context)[-1]
            future = final[:, history.shape[1]:]
            if isinstance(initializer, AnalogTrajectoryInitializer):
                future = future + initializer.center(history[:, :, 0])
            chunks.append(future.cpu().numpy())
        predictions.append(np.concatenate(chunks))
    return np.stack(predictions)


def metrics(predictions: np.ndarray, actual: np.ndarray, persistence: np.ndarray) -> dict:
    median = np.median(predictions, axis=0)
    error = (median - actual) * 100
    persistence_error = (persistence[:, None] - actual) * 100
    return {
        "windows": int(len(actual)),
        "soh_rmse_percentage_points": float(np.sqrt(np.mean(error ** 2))),
        "soh_mae_percentage_points": float(np.mean(np.abs(error))),
        "persistence_rmse_percentage_points": float(np.sqrt(np.mean(persistence_error ** 2))),
        "per_horizon_rmse_percentage_points":
            np.sqrt(np.mean(error ** 2, axis=0)).tolist(),
    }


def main(argv=None, window_loader=load_windows) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--horizon", type=int, choices=(10, 20, 30, 40), default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--draws", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cuda-graph", action="store_true",
                        help="Replay forward/backward for repeated CUDA batch shapes")
    parser.add_argument("--feature-set", choices=("all", "soh"), default="all")
    parser.add_argument("--zero-hf", action="store_true",
                        help="Zero HF channels in all splits for a parameter-matched ablation")
    parser.add_argument("--encoder", choices=("history", "history_gated", "history_gated_current", "history_fixed_current", "history_fixed_delta", "multiscale_trend", "multiscale_level"), default="multiscale_trend")
    parser.add_argument("--target-mode", choices=("absolute", "delta", "increments"), default="delta")
    parser.add_argument("--history-attention", action="store_true", help="Use gated cross-attention from forecast positions to observed cycles")
    parser.add_argument("--offset-velocity", action="store_true",
                        help="Train a residual velocity on the per-lead offset scale")
    parser.add_argument("--anchor-penalty", type=float, default=0.0,
                        help="Weight on the predicted squared displacement at lead 10, growing quadratically")
    parser.add_argument("--horizon-conditioning", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output", type=Path, default=ROOT / "results/manual/anchortrendflow_default")
    parser.add_argument("--flow-source", choices=("standard", "trajectory", "analog", "local_transport", "reference_transport"), default=None,
                        help="Select the flow source and residual transport training objective")
    args = parser.parse_args(argv)
    if args.history_attention and args.horizon_conditioning:
        parser.error("Select only one future-token conditioner")
    if not np.isfinite(args.anchor_penalty) or args.anchor_penalty < 0:
        parser.error("--anchor-penalty must be finite and nonnegative")
    if args.flow_source is None:
        args.flow_source = "standard" if args.horizon_conditioning or args.target_mode != "delta" or args.feature_set != "all" else "reference_transport"
    if args.flow_source != "standard" and (args.horizon_conditioning or args.target_mode != "delta"):
        parser.error("trajectory-based sources require delta targets and no horizon conditioner")
    if args.epochs < 1 or args.draws < 1 or args.batch_size < 1:
        parser.error("epochs, draws, and batch-size must be positive")
    if args.encoder in ("history_gated", "history_gated_current", "history_fixed_current", "history_fixed_delta", "multiscale_trend", "multiscale_level") and args.feature_set != "all":
        parser.error("The SOH-anchored encoder requires SOH and all eight health factors")
    if args.zero_hf and args.feature_set != "all":
        parser.error("--zero-hf requires --feature-set all")
    if args.horizon_conditioning and args.feature_set != "all":
        parser.error("--horizon-conditioning requires SOH and all eight HFs")
    output = args.output.resolve()
    if (output / "model.pth").exists():
        raise FileExistsError(f"Refusing to overwrite {output / 'model.pth'}")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("This run requires a CUDA GPU")
    device = torch.device("cuda")
    train_source, x_train, y_train, _, train_ids, _, _ = window_loader(args.data_root, "train", args.horizon)
    _, x_val, y_val, raw_val, val_ids, val_origins, val_targets = window_loader(args.data_root, "val", args.horizon)
    _, x_test, y_test, raw_test, test_ids, test_origins, test_targets = window_loader(args.data_root, "test", args.horizon)
    if args.feature_set == "soh":
        x_train = x_train[:, :, :1].copy()
        x_val = x_val[:, :, :1].copy()
        x_test = x_test[:, :, :1].copy()
    elif args.zero_hf:
        x_train = x_train.copy()
        x_val = x_val.copy()
        x_test = x_test.copy()
        x_train[:, :, 1:] = 0
        x_val[:, :, 1:] = 0
        x_test[:, :, 1:] = 0
    assert set(train_ids).isdisjoint(val_ids) and set(train_ids).isdisjoint(test_ids)
    assert set(val_ids).isdisjoint(test_ids)
    length = x_train.shape[1]
    offset_rms = None
    if args.offset_velocity:
        if args.target_mode != "delta" or args.flow_source not in ("standard", "reference_transport"):
            parser.error("--offset-velocity requires Gaussian noise and delta targets")
        offsets = torch.from_numpy(y_train - x_train[:, -1:, 0])
        offset_rms = offsets.square().mean(0).sqrt()
    model = AnchorTrendFlowModel(input_dim=length + args.horizon, input_shape=(1, length, x_train.shape[2]),
                mask_size=length, encoder=args.encoder, num_channels=16, num_blocks=4,
                horizon_conditioning=args.horizon_conditioning, history_attention=args.history_attention,
                offset_rms=offset_rms).to(device)
    initializer = InitializerNet(length + args.horizon, length).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    increment_scale = None
    if args.target_mode == "increments":
        increments = np.diff(np.concatenate((x_train[:, -1:, 0], y_train), axis=1), axis=1)
        increment_scale = float(np.std(increments))
        if not np.isfinite(increment_scale) or increment_scale <= 0:
            raise ValueError("Invalid train-only increment scale")
        targets_train = increments / increment_scale
    elif args.target_mode == "delta":
        targets_train = y_train - x_train[:, -1, 0, None]
    else:
        targets_train = y_train
    if args.flow_source == "trajectory":
        initializer = TrajectoryInitializer(length + args.horizon, length).to(device)
        initializer.fit(torch.from_numpy(targets_train).to(device))
    elif args.flow_source in ("analog", "local_transport"):
        initializer = AnalogTrajectoryInitializer(length + args.horizon, length, len(x_train)).to(device)
        battery = torch.from_numpy(np.unique(train_ids, return_inverse=True)[1]).to(device)
        center = initializer.fit_bank(torch.from_numpy(x_train[:, :, 0]).to(device),
                                      torch.from_numpy(targets_train).to(device), battery)
        targets_train = targets_train - center.cpu().numpy()
        if args.flow_source == "local_transport":
            # Start at the three-neighbor estimate with reduced uncertainty.
            initializer.mean.zero_()
            initializer.factor.div_(np.sqrt(3.0))
    reference_readout = None
    if args.flow_source == "reference_transport":
        if args.feature_set != "all":
            parser.error("reference transport requires all history channels")
        reference_readout = ReferenceTransport(torch.from_numpy(x_train), torch.from_numpy(targets_train),
                                              train_source.scaler.scale_[0])
    labels = np.concatenate((x_train[:, :, 0], targets_train), axis=1).astype("float32")
    training = torch.utils.data.TensorDataset(torch.from_numpy(x_train), torch.from_numpy(labels))
    generator = torch.Generator().manual_seed(args.seed)
    loader = torch.utils.data.DataLoader(training, batch_size=args.batch_size,
                                         shuffle=True, generator=generator)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=100,
                                                num_training_steps=len(loader) * args.epochs)
    path = AffineProbPath(scheduler=CondOTScheduler())
    kinetic_penalty = 2.0 if args.flow_source == "local_transport" else 0.0
    anchor_penalty = None
    if args.anchor_penalty:
        if args.target_mode != "delta" or args.flow_source not in ("standard", "reference_transport"):
            parser.error("Anchor regularization requires a flow to the observed SOH offsets")
        leads = torch.arange(1, args.horizon + 1, device=device)
        anchor_penalty = args.anchor_penalty * (leads / 10).square()
    history = []
    graph_cache = {} if args.cuda_graph else None
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for context, label in loader:
            loss = train_step(model, initializer, {"feature": context, "label": label},
                              path, optimizer, scheduler, device, kinetic_penalty, anchor_penalty,
                              graph_cache)
            if not np.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch + 1}")
            losses.append(loss)
        history.append(float(np.mean(losses)))
        if epoch == 0 or (epoch + 1) % 100 == 0 or epoch + 1 == args.epochs:
            print(f"epoch {epoch + 1}/{args.epochs} | loss {history[-1]:.6f}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(model.cpu().state_dict(), output / "model.pth")
    if reference_readout is not None:
        torch.save(reference_readout.state_dict(), output / "reference.pth")
    elif args.flow_source != "standard":
        torch.save(initializer.state_dict(), output / "source.pth")
    model.to(device)
    # Train-only fitted StandardScaler, loaded through the audited window dataset.
    soh_mean = float(train_source.scaler.mean_[0])
    soh_scale = float(train_source.scaler.scale_[0])
    results = {}
    for split, x, actual, ids, origins, targets in (
        ("val", x_val, raw_val, val_ids, val_origins, val_targets),
        ("test", x_test, raw_test, test_ids, test_origins, test_targets),
    ):
        normalized = predict(model, initializer, x, args.draws, args.batch_size, device)
        if reference_readout is not None:
            adjusted, _, _ = reference_readout(torch.from_numpy(x), torch.from_numpy(normalized))
            normalized = adjusted.numpy()
        if args.target_mode == "delta":
            normalized = normalized + x[None, :, -1, 0, None]
        elif args.target_mode == "increments":
            normalized = x[None, :, -1, 0, None] + np.cumsum(normalized * increment_scale, axis=-1)
        predictions = normalized * soh_scale + soh_mean
        persistence = x[:, -1, 0] * soh_scale + soh_mean
        results[split] = metrics(predictions, actual, persistence)
        np.savez_compressed(output / f"{split}_predictions.npz", samples=predictions,
                            reference=actual, battery_id=ids, origin_cycle=origins,
                            target_cycles=targets)
        print(f"{split} SOH RMSE {results[split]['soh_rmse_percentage_points']:.4f} pp "
              f"(persistence {results[split]['persistence_rmse_percentage_points']:.4f} pp)")
    record = {"model": "AnchorTrendFlow", "dataset": "CALCE CS2", "data_root": str(args.data_root.resolve()),
              "features": (["SOH"] + [f"HF{i}" for i in range(1, 9)])
                          if args.feature_set == "all" else ["SOH"],
              "history_length": length, "future_length": args.horizon,
              "encoder": args.encoder,
              "zero_hf": args.zero_hf,
              "target_mode": args.target_mode,
              "horizon_conditioning": args.horizon_conditioning,
              "history_attention": args.history_attention,
              "offset_rms": offset_rms.tolist() if offset_rms is not None else None,
              "reference_readout": "median_translation" if reference_readout is not None else None,
              "kinetic_penalty": kinetic_penalty,
              "anchor_penalty": args.anchor_penalty,
              "batch_size": args.batch_size, "cuda_graph": args.cuda_graph,
              "flow_source": args.flow_source,
              "increment_scale": increment_scale,
              "train_batteries": sorted(set(train_ids)), "val_batteries": sorted(set(val_ids)),
              "test_batteries": sorted(set(test_ids)), "train_windows": len(x_train),
              "epochs": args.epochs, "seed": args.seed, "draws": args.draws,
              "torch": torch.__version__, "device": torch.cuda.get_device_name(0),
              "train_loss": history, "metrics": results}
    (output / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

