"""Train and reload AnchorTrendFlow conditioned on CALCE discharge matrices."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from anchortrendflow.data.capacity import CC_GRID, CV_GRID, GRID, NOMINAL_AH, REFERENCE
from anchortrendflow.data.capacity_windows import Scale, encode_history
from anchortrendflow.data.lead_bank import encode_ids
from anchortrendflow.experiments import lead_memory as base
from anchortrendflow.models.lead_memory import lookup
from anchortrendflow.paths import LEGACY_RESULTS, PAIRED_CAPACITY

OUT = LEGACY_RESULTS / "capacity_flow"
PAIRED_OUT = PAIRED_CAPACITY


def config(h, seed, epochs, start=0, stop=100, temperature=24., anchor=.65):
    cfg = base.config("relative", 0., epochs, h, seed)
    cfg.update(encoder="capacity", scales=[50, 30, 15, 7], transfer=True, lag_precision=3.,
               voltage_slice=[start, stop], temperature=temperature, anchor=anchor,
               reference_cycle=REFERENCE + 1, nominal_ah=NOMINAL_AH)
    return cfg


def unpack_bank(packed, h, device):
    """Filter the shared bank to the requested leads before searching."""
    np.testing.assert_array_equal(packed["grid"], GRID)
    if packed["curves"].shape[-1] == 200:
        np.testing.assert_array_equal(packed["cc_grid"], CC_GRID)
        np.testing.assert_array_equal(packed["cv_grid"], CV_GRID)
    scale = Scale(packed["mean"], packed["std"])
    ok = packed["valid"][:, :h]
    keep = ok.any(1)
    rows = packed["rows"][keep]
    x = encode_history(packed["curves"][rows], packed["totals"][rows], scale)
    bank = dict(x=torch.as_tensor(x, device=device), ids=encode_ids(packed["battery"][keep]).to(device),
                valid=torch.as_tensor(ok[keep], device=device),
                offset=torch.as_tensor(packed["offset"][keep, :h], device=device))
    return bank, scale


def phase_keys(x, profile):
    """Equal-size sets of curve samples for temporal correlation, plus the SOH prefix.

    The last part of CV is sampled more densely. The CC-CV contrast compares
    normalized progress along the two grids, not equal voltages or times.
    """
    if x.shape[-1] != 201:
        raise ValueError("Paired model requires discharge, CC and CV curves")
    soh, discharge, cc, cv = x.split([1, 100, 50, 50], dim=-1)
    change = discharge[..., 5:15] - discharge[..., :10]
    views = {
        "voltage": (discharge[..., 20:40],),
        "increment": (change,),
        "charge": (cc[..., ::5], cv[..., 30:]),
        "both": (cc[..., ::5], cv[..., 30:], change),
        "contrast": (cc[..., ::5], cv[..., 30:], change, (cc-cv)[..., ::5]),
    }
    return torch.cat((soh, *views[profile]), dim=-1)


def references(cfg, x, bank, train_ids=None):
    """The CNN sees all columns. The reference search also supports multiple phases."""
    start, stop = cfg["voltage_slice"]
    if not 0 <= start < stop <= len(GRID):
        raise ValueError("Invalid voltage slice")
    device = bank["x"].device
    ids = None if train_ids is None else encode_ids(train_ids).to(device)
    x = torch.as_tensor(x, device=device)
    if cfg.get("paired_curves"):
        profile = cfg["profile"]
        x = phase_keys(x, profile)
        bank = dict(bank, x=phase_keys(bank["x"], profile))
        start, stop = 0, x.size(-1)-1
    refs = lookup(x, bank, tuple(cfg["scales"]), query_ids=ids, k=cfg["k"],
                  local=cfg["local"], style="health",
                  innovation_channels=tuple(range(1 + start, 1 + stop)))
    if cfg.get("gain_power", .5) != .5:
        # lookup provides the square root of the clipped history amplitude ratio.
        refs[..., -2] = refs[..., -2].pow(2 * cfg["gain_power"])
    return refs


def train(cfg, windows, bank, scale):
    device = bank["x"].device
    torch.manual_seed(cfg["seed"])
    if cfg.get("supervision") == "masked":
        mask = bank["valid"]
        rms = base.masked_rms(bank["offset"], mask)
        model = base.make_model(cfg, rms.cpu(), device)
        labels = torch.cat((bank["x"][:, :, 0], bank["offset"]), dim=1)
        train_ids = np.asarray(base.TRAIN_IDS)[bank["ids"].cpu().numpy()]
        refs = references(cfg, bank["x"], bank, train_ids)
        return base.fit_flow(cfg, model, bank["x"], labels, refs, mask=mask)
    x = encode_history(windows["curves_ah"], windows["capacity_ah"], scale)
    y = (windows["reference"] - scale.mean_[0]) / scale.scale_[0]
    offsets = y.astype(np.float32) - x[:, -1:, 0]
    rms = torch.from_numpy(offsets).square().mean(0).sqrt()
    model = base.make_model(cfg, rms, device)
    labels = np.concatenate([x[:, :, 0], offsets], axis=1)
    refs = references(cfg, x, bank, windows["battery_id"])
    return base.fit_flow(cfg, model, torch.as_tensor(x, device=device),
                         torch.as_tensor(labels, device=device), refs)


def predict(model, cfg, bank, scale, curves_ah, capacity_ah):
    x = encode_history(curves_ah, capacity_ah, scale)
    refs = references(cfg, x, bank)
    return base.sample_paths(model, cfg, x, refs, scale)[0]


def predict_capacity(folder, curves_ah, capacity_ah, device=None):
    """Predict unseen cells from discharge or paired curves and total capacities in Ah.

    Returns independent SOH draws [10, B, H]. The run directory and its parent
    bank are sufficient. No test index, historical feature CSV or scaler is read.
    """
    folder = Path(folder)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = json.loads((folder / "run.json").read_text(encoding="utf-8"))["config"]
    if (cfg.get("encoder") != "capacity" or cfg["reference_cycle"] != REFERENCE+1
            or cfg["nominal_ah"] != NOMINAL_AH):
        raise ValueError("Incompatible capacity model")
    width = 200 if cfg.get("paired_curves") else 100
    if np.shape(curves_ah)[1:] != (50, width):
        raise ValueError(f"This checkpoint expects [B,50,{width}] capacity measurements")
    with np.load(folder.parent / "bank.npz", allow_pickle=False) as packed:
        bank, scale = unpack_bank(packed, cfg["horizon"], device)
    weights = torch.load(folder / "model.pth", map_location="cpu", weights_only=True)
    model = base.make_model(cfg, weights["offset_velocity.rms"], device)
    model.load_state_dict(weights)
    return predict(model, cfg, bank, scale, curves_ah, capacity_ah)
