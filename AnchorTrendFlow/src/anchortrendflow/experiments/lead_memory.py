"""Shared training, sampling and inference for both L50 reference models."""
from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path

import joblib

import numpy as np
import torch
from diffusers.optimization import get_cosine_schedule_with_warmup
from flow_matching.path import AffineProbPath
from flow_matching.path.scheduler import CondOTScheduler
from flow_matching.solver import ODESolver

from anchortrendflow.data.lead_bank import TRAIN_IDS, build_bank, encode_ids, windows
from anchortrendflow.flow_matching import train_step
from anchortrendflow.models.dit import AnchorTrendFlowModel, InitializerNet
from anchortrendflow.models.lead_memory import LeadMemory, InnovationMemory, lookup
from anchortrendflow.paths import DATA_L50, LEGACY_RESULTS
from anchortrendflow.sampling import CachedConditionFlowModel, encode_condition, forward_with_encoded_condition

OUT = LEGACY_RESULTS / "lead_memory"
DEVICE = "cuda"
SCALES = (50, 20, 8)
HORIZONS = (10, 20, 30, 40)
SEEDS = (0, 1, 2)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def config(method, penalty, epochs, h, seed):
    enhanced = method.startswith(("health", "trend", "spread", "regular", "robust", "relative"))
    scaled = method.startswith("scaled") or enhanced
    power = 1. if enhanced or method.startswith("scaled1") else .5 if scaled else 0.
    return dict(method=method, horizon=h, seed=seed, epochs=epochs, batch_size=32, lr=.001,
                penalty=penalty, bank="strict" if method in ("strict", "gate_strict") or method.endswith("_strict") else "shared",
                adaptive=method in ("adaptive", "single", "strict", "gate_adaptive"),
                power=power, local=(3 if scaled else int(method[4:]) if method[4:].isdigit() and method.startswith("gate")
                       else 5 if method.startswith("gate") else 0),
                scales=[50] if method in ("single", "gate_single") or method.endswith("_single") else list(SCALES),
                temperature=24., anchor=.65, k=8, draws=10, battery_order=list(TRAIN_IDS))


@lru_cache(None)
def neighbors(split, h, scope, scales, k, local, style, channels=None):
    _, x, _, _, ids, _, _ = windows(split, h)
    data = build_bank(h, scope)
    bank = {name: value.to(DEVICE) for name, value in data.items()}
    query = encode_ids(ids).to(DEVICE) if split == "train" else None
    return lookup(torch.from_numpy(x).to(DEVICE), bank, scales, query, k, local, style, channels)


def matching_style(cfg):
    if cfg["method"].endswith("_legacy"):
        return "legacy"
    style = cfg["method"].split("_")[0]
    if style in ("spread", "regular", "robust", "relative"):
        style = "health"
    return style if style in ("health", "trend") else "shape"


def memory(cfg, split):
    if cfg["method"] == "none":
        return None
    style = matching_style(cfg)
    channels = tuple(cfg["innovation_channels"]) if "innovation_channels" in cfg else None
    return neighbors(split, cfg["horizon"], cfg["bank"], tuple(cfg["scales"]), cfg["k"], cfg["local"],
                     style, channels)


def masked_rms(offset, valid):
    """Fit each scale using only measured offsets at the corresponding lead."""
    if offset.shape != valid.shape or valid.dtype != torch.bool or not valid.any(0).all():
        raise ValueError("Every lead needs at least one training target")
    measured = offset.masked_fill(~valid, 0.)
    if not torch.isfinite(measured).all():
        raise ValueError("Non-finite observed SOH offset")
    return (measured.square().sum(0) / valid.sum(0)).sqrt()


@lru_cache(None)
def shared_neighbors(h, scales, k, local, style, channels):
    bank = {key: value.to(DEVICE) for key, value in build_bank(h, "shared").items()}
    # Exclude every window of the query cell, including the query itself.
    return lookup(bank["x"], bank, scales, bank["ids"], k, local, style, channels)


def make_model(cfg, rms=None, device=None):
    h = cfg["horizon"]
    capacity = cfg.get("encoder") == "capacity"
    if capacity and rms is None:
        raise ValueError("Capacity models require scales from discharge training windows")
    if rms is None and cfg.get("supervision") in ("masked", "balanced"):
        bank = build_bank(h, "shared")
        rms = masked_rms(bank["offset"], bank["valid"])
    if rms is None:
        _, x, y, *_ = windows("train", h)
        rms = torch.from_numpy(y - x[:, -1:, 0]).square().mean(0).sqrt()
    channels = 2 if cfg.get("paired_curves") else 1
    model = AnchorTrendFlowModel(input_dim=50+h, input_shape=(channels, 50, 101 if capacity else 9), mask_size=50,
                                 encoder="capacity" if capacity else "multiscale_trend",
                                 num_channels=16, num_blocks=4, offset_rms=rms)
    if capacity or "innovation_channels" in cfg:
        model.reference_attention = InnovationMemory(len(cfg["scales"]), cfg["temperature"],
                                                     cfg["anchor"], cfg["transfer"])
        model.match_embedder = torch.nn.Linear(4, 16)
        model.lag_precision = cfg["lag_precision"]
        model.dispersion_gate = True
    elif cfg["method"] != "none":
        model.reference_attention = LeadMemory(16, len(cfg["scales"]), cfg["adaptive"],
                                               cfg["temperature"], cfg["anchor"], cfg["local"], cfg.get("power", 0.))
        if cfg.get("power"):
            model.match_embedder = torch.nn.Linear(3, 16)
            model.dispersion_gate = cfg["method"].split("_")[0] in ("spread", "regular", "robust", "relative")
    return model.to(DEVICE if device is None else device)


def relative_penalty(cfg, rms, mask=None):
    penalty = rms.square().reciprocal()
    if cfg.get("support_prior", False):
        # For sparse leads, keep the observed endpoints closer to the reference.
        # Missing targets receive no penalty.
        if mask is None:
            if cfg.get("encoder") == "capacity":
                raise ValueError("Capacity support prior requires the active training mask")
            mask = build_bank(cfg["horizon"], "shared")["valid"]
        counts = mask.sum(0).float().to(rms.device)
        if (counts == 0).any():
            raise ValueError("Empty training support for a forecast lead")
        penalty = penalty * (counts.max() / counts)
    return penalty


def train(cfg):
    h, seed = cfg["horizon"], cfg["seed"]
    torch.manual_seed(seed)
    model = make_model(cfg)
    supervision = cfg.get("supervision", "complete")
    mask = lead_weight = None
    if supervision == "complete":
        _, x, y, *_ = windows("train", h)
        labels = torch.as_tensor(np.concatenate([x[:, :, 0], y - x[:, -1:, 0]], 1), device=DEVICE)
        features = torch.as_tensor(x, device=DEVICE)
        refs = memory(cfg, "train")
    elif supervision in ("masked", "balanced") and cfg["bank"] == "shared":
        bank = build_bank(h, "shared")
        features = bank["x"].to(DEVICE)
        labels = torch.cat((bank["x"][:, :, 0], bank["offset"]), 1).to(DEVICE)
        mask = bank["valid"].to(DEVICE)
        if supervision == "balanced":
            counts = mask.sum(0).float()
            lead_weight = counts.mean() / counts
        refs = shared_neighbors(h, tuple(cfg["scales"]), cfg["k"], cfg["local"],
                                matching_style(cfg), tuple(cfg["innovation_channels"]))
    else:
        raise ValueError("Unsupported supervision or reference pool")
    return fit_flow(cfg, model, features, labels, refs, mask, lead_weight)


def fit_flow(cfg, model, features, labels, refs, mask=None, lead_weight=None):
    """Fit a prepared set of histories with the same objective and optimizer."""
    h, seed, device = cfg["horizon"], cfg["seed"], features.device
    supervision = cfg.get("supervision", "complete")
    initializer = InitializerNet(50+h, 50).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], fused=device.type == "cuda")
    batch_size = cfg["batch_size"]
    draws = cfg.get("samples_per_epoch", len(features))
    if draws < len(features) or (supervision != "complete" and draws != len(features)):
        raise ValueError("Only the complete-window budget control may repeat training samples")
    batches = (draws + batch_size - 1) // batch_size
    schedule = get_cosine_schedule_with_warmup(opt, num_warmup_steps=min(100, batches * cfg["epochs"] // 5),
                                                num_training_steps=batches * cfg["epochs"])
    path = AffineProbPath(scheduler=CondOTScheduler())
    penalty = torch.tensor([cfg["penalty"]], device=device)
    variant = cfg["method"].split("_")[0]
    if variant in ("regular", "robust"):
        lead = torch.arange(1, h + 1, device=device) / 10.
        penalty = (1. if variant == "regular" else 4.) * lead.square()
    if variant == "relative":
        penalty = relative_penalty(cfg, model.offset_velocity.rms, mask)
    rng = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed + 3000)
    cache, losses = {} if device.type == "cuda" else None, []
    for epoch in range(cfg["epochs"]):
        values = []
        order = torch.randperm(len(features), generator=rng)
        if draws > len(features):
            # Equalize optimizer steps and final batch sizes without adding targets.
            repeats = (draws - 1) // len(features)
            order = torch.cat([order] + [torch.randperm(len(features), generator=rng)
                                         for _ in range(repeats)])[:draws]
        for idx in order.to(device).split(batch_size):
            batch = dict(feature=features[idx], label=labels[idx], residual_penalty=penalty)
            if mask is not None:
                batch["target_mask"] = mask[idx]
            if lead_weight is not None:
                batch["lead_weight"] = lead_weight
            if refs is not None:
                batch["neighbors"] = refs[idx]
            values.append(train_step(model, initializer, batch, path, opt, schedule, device, graph_cache=cache))
        losses.append(float(np.mean(values)))
        if not np.isfinite(losses[-1]):
            raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
    return model, losses


def metrics(raw, actual):
    error = (raw - actual) * 100
    return dict(rmse=float(np.sqrt((error**2).mean())), mae=float(np.abs(error).mean()),
                bias=float(error.mean()))


@torch.inference_mode()
def sample_paths(model, cfg, x, refs, scaler, paired=False):
    model.eval()
    h = cfg["horizon"]
    device = next(model.parameters()).device
    history = torch.as_tensor(x, device=device)
    solver = ODESolver(CachedConditionFlowModel(model))
    init = InitializerNet(50+h, 50).to(device)
    n = cfg["draws"]
    generator = torch.Generator(device=device).manual_seed(50000 + cfg["seed"])
    z = torch.randn(n//2 if paired else n, len(x), 50+h, device=device, generator=generator)
    if paired:
        z = torch.cat([z, -z])
    ctx = encode_condition(model, history, refs)
    times = torch.linspace(0, 1, len(history), device=device)
    direct = model(z[0], times, history, neighbors=refs)
    cached = forward_with_encoded_condition(model, z[0], times, ctx)
    torch.testing.assert_close(cached, direct)
    assert not direct[:, :50].count_nonzero()
    offset = ctx["drift"].cpu().numpy() if refs is not None else np.zeros((len(x), h))
    if offset.ndim == 3:
        offset = offset[..., 0]
    anchor = x[:, -1:, 0]
    scale, mean = scaler.scale_[0], scaler.mean_[0]
    reference = (offset + anchor) * scale + mean
    def repeat(t):
        return t.repeat(n, *([1] * (t.ndim-1)))
    context = {k: repeat(v) for k, v in ctx.items()} if isinstance(ctx, dict) else repeat(ctx)
    initial = init(z.flatten(0, 1), repeat(history[:, :, 0]), history)
    samples = solver.sample(time_grid=torch.tensor([0., 1.], device=device), x_init=initial,
                            method="dopri5", step_size=None, model_extras=context)
    sampled = samples[:, 50:].reshape(n, len(x), h).cpu().numpy()
    pred = ((sampled + anchor[None, ...]) * scale + mean).astype("float32")
    assert np.isfinite(pred).all()
    return pred, reference


@torch.inference_mode()
def predict_history(folder, history, data_root=DATA_L50):
    """Use a saved run and its reference bank for new, unscaled B x 50 x 9 histories.

    Each row contains SOH in fractional units and HF1..HF8 in training units.
    Intended for previously unseen batteries. Returns ten paths in SOH units.
    """
    folder = Path(folder)
    history = np.asarray(history)
    if history.ndim != 3 or history.shape[1:] != (50, 9) or not np.isfinite(history).all():
        raise ValueError("Expected finite B x 50 x 9 history without any future measurements")
    cfg = json.loads((folder / "run.json").read_text())["config"]
    weights = torch.load(folder / "model.pth", map_location="cpu", weights_only=True)
    model = make_model(cfg, rms=weights["offset_velocity.rms"])
    model.load_state_dict(weights)
    scaler = joblib.load(Path(data_root) / "preprocessing/normalizer.joblib")
    x = scaler.transform(history.reshape(-1, 9)).reshape(history.shape).astype("float32")
    refs = None
    if cfg["method"] != "none":
        bank_path = folder.parents[2] / "banks" / f"{cfg['bank']}_H{cfg['horizon']}.pth"
        bank = torch.load(bank_path, map_location=DEVICE, weights_only=True)
        refs = lookup(torch.as_tensor(x, device=DEVICE), bank, tuple(cfg["scales"]),
                      k=cfg["k"], local=cfg.get("local", 0), style=matching_style(cfg),
                      innovation_channels=cfg.get("innovation_channels"))
    return sample_paths(model, cfg, x, refs, scaler)[0]


@torch.inference_mode()
def evaluate(model, cfg, split, folder, paired=True):
    source, x, _, actual, ids, origins, targets = windows(split, cfg["horizon"])
    pred, reference = sample_paths(model, cfg, x, memory(cfg, split), source.scaler, paired)
    stats = metrics(np.median(pred, 0), actual)
    stats["drift_only"] = metrics(reference, actual)
    stats["windows"] = len(x)
    if folder:
        filename = split + ("_predictions.npz" if paired else "_iid.npz")
        np.savez_compressed(folder / filename, samples=pred, reference=actual, battery_id=ids,
                            origin_cycle=origins, target_cycles=targets, drift_only=reference)
    return stats


def run(cfg, output_root=OUT, run_name=None):
    name = run_name or f"{cfg['method']}_p{cfg['penalty']:g}_e{cfg['epochs']}"
    h = cfg["horizon"]
    folder = output_root / "runs" / name / f"H{h}_seed{cfg['seed']}"
    folder.mkdir(parents=True, exist_ok=True)
    record = folder / "run.json"
    if record.exists():
        result = json.loads(record.read_text())
        saved = dict(result["config"])
        saved.setdefault("local", 0)
        saved.setdefault("power", 0.)
        if saved != cfg:
            raise ValueError(f"Different configuration already stored in {folder}")
        return result
    start = time.perf_counter()
    model, loss = train(cfg)
    val = evaluate(model, cfg, "val", folder)
    iid = evaluate(model, cfg, "val", folder, paired=False)
    torch.save(model.state_dict(), folder / "model.pth")
    if cfg["method"] != "none":
        dest = output_root / "banks" / f"{cfg['bank']}_H{h}.pth"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            torch.save(build_bank(h, cfg["bank"]), dest)
    result = dict(config=cfg, loss=loss, validation=val, iid=iid,
                  trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
    if "supervision" in cfg:
        scope = "strict" if cfg["supervision"] == "complete" else "shared"
        valid = build_bank(h, scope)["valid"]
        result.update(train_windows=len(valid), valid_targets=int(valid.sum()),
                      valid_by_lead=valid.sum(0).tolist(), complete_windows=int(valid.all(1).sum()))
    variant = cfg["method"].split("_")[0]
    if variant in ("spread", "regular", "robust", "relative"):
        result["reference_penalty_at_lead_10"] = {"spread": 0., "regular": 1., "robust": 4.,
                                                   "relative": float(relative_penalty(cfg, model.offset_velocity.rms)[9])}[variant]
    write_json(record, result)
    print(f"{name} H{h} s{cfg['seed']} val {val['rmse']:.4f}/{val['mae']:.4f} "
          f"iid {iid['rmse']:.4f}/{iid['mae']:.4f} time {time.perf_counter()-start:.1f}s", flush=True)
    return result
