"""CALCE CS2 discharge curves. No health-factor table or HF scaler is required."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd

from anchortrendflow.paths import DATA_L50

GRID = np.linspace(3.95, 2.72, 100)
CC_GRID = np.linspace(4.065, 4.199, 50)
CV_GRID = np.linspace(.5, .051, 50)
NOMINAL_AH = 1.1
LENGTH = 50
REFERENCE = 9  # zero-based position in each observed window
DATA = DATA_L50 / "capacity" / "curves.npz"
PAIRED_DATA = DATA.with_name("paired_curves.npz")
COLUMNS = ["Cycle_Index", "Step_Index", "Current(A)", "Voltage(V)", "Discharge_Capacity(Ah)"]


def read_channel(path, sheet=None, *, with_dates=False, charge=False):
    """Read only the CALCE columns needed to identify and resample discharges."""
    from python_calamine import CalamineWorkbook

    book = CalamineWorkbook.from_path(str(path))
    try:
        channels = [s for s in book.sheet_names if s.startswith("Channel_")]
        if sheet is None:
            if len(channels) != 1:
                raise ValueError(f"Expected a single Channel_ sheet in {path}")
            sheet = channels[0]
        rows = book.get_sheet_by_name(sheet).to_python()
        names = COLUMNS + ["Charge_Capacity(Ah)"] if charge else COLUMNS
        cols = [rows[0].index(name) for name in names]
        data = np.asarray([[row[j] for j in cols] for row in rows[1:]], dtype=float)
        if with_dates:
            col = rows[0].index("Date_Time")
            return data, rows[1][col], rows[-1][col]
        return data
    finally:
        book.close()


def discharge_curve(block):
    """Return 100 Q(V) values and full discharge capacity in Ah for one CS2 cycle."""
    idx = np.flatnonzero(block[:, 1] == 7)
    if len(idx) < 2 or not idx[0] or np.any(np.diff(idx) != 1):
        raise ValueError("Need a contiguous discharge with a preceding counter reading")
    current, v, counter = block[idx, 2:5].T
    q = counter - block[idx[0] - 1, 4]
    if (not np.isfinite([current, v, q]).all() or np.any(current >= 0)
            or abs(np.median(current) + 1.1) > .02 or q[0] < 0 or np.any(np.diff(q) < -1e-9)):
        raise ValueError("Invalid CS2 discharge current or capacity counter")
    if v[0] < GRID[0] or v[-1] > GRID[-1]:
        raise ValueError("Discharge must cover the voltage grid without extrapolation")
    # A transient voltage recovery can cause repeated crossings. Locate the first
    # downward crossing, then interpolate between the two original observations.
    right = np.searchsorted(-np.minimum.accumulate(v), -GRID)
    left = np.maximum(0, right - 1)
    weight = np.divide(v[left] - GRID, v[left] - v[right],
                       out=np.zeros_like(GRID), where=right > 0)
    return q[left] + weight * (q[right] - q[left]), q[-1]


def charge_curve(block):
    """CC capacity vs rising voltage and CV capacity vs falling current, both in Ah."""
    parts = []
    for stage, axis, grid, sign in ((2, 3, CC_GRID, 1), (4, 2, CV_GRID, -1)):
        idx = np.flatnonzero(block[:, 1] == stage)
        if len(idx) < 2 or idx[0] == 0 or np.any(np.diff(idx) != 1):
            raise ValueError(f"Invalid charge stage {stage}")
        u = sign * block[idx, axis]
        q = block[idx, 5] - block[idx[0]-1, 5]
        if (not np.isfinite([u, q]).all() or np.any(np.diff(q) < -1e-9)
                or u[0] > sign * grid[0] or u[-1] < sign * grid[-1]):
            raise ValueError(f"Invalid capacity counter or incomplete grid in charge stage {stage}")
        # Use the first crossing in time, including for traces with small reversals.
        right = np.searchsorted(np.maximum.accumulate(u), sign * grid)
        left = np.maximum(0, right-1)
        f = np.divide(sign*grid-u[left], u[right]-u[left], out=np.zeros_like(grid), where=right > 0)
        parts.append(q[left] + f*(q[right]-q[left]))
    return np.concatenate(parts)


def history_sources(valid):
    """Indices of observed rows to use for history. -1 means no recent reading."""
    i = np.arange(len(valid))
    last = np.maximum.accumulate(np.where(valid, i, -1))
    return np.where(i - last <= 3, last, -1)


def measured_cycle(block):
    """Screen CS2 charge protocol and discharge coverage using only measured values."""
    cc = block[block[:, 1] == 2]
    cv = block[block[:, 1] == 4]
    if (len(cc) < 2 or len(cv) < 2 or abs(np.median(cc[:, 2]) - .55) > .01
            or cc[-1, 3] < 4.18 or (abs(cv[:, 3] - 4.2) <= .02).mean() < .9
            or cv[-1, 2] > .055 or not np.isfinite(block).all()):
        return None
    try:
        return discharge_curve(block)
    except ValueError:
        return None


def read_history(paths, *, paired=False):
    """Last 50 cycles from a new CS2 cell's chronologically ordered CALCE workbooks.

    Skip the uncertain first observation of each recording. Do not silently drop
    incomplete discharges, compact cycle gaps or substitute the forecast anchor.
    """
    readings = []
    previous_end = None
    known_cells = set()
    for path in paths:
        match = re.match(r"^(CS2_\d+)_", Path(path).name, re.IGNORECASE)
        if match:
            known_cells.add(match.group(1).upper())
        if len(known_cells) > 1:
            raise ValueError("Workbooks belong to different CS2 cells")
        rows, start, end = read_channel(path, with_dates=True, charge=paired)
        if previous_end is not None and start <= previous_end:
            raise ValueError("Use nonoverlapping workbooks of one cell in chronological order")
        previous_end = end
        blocks = np.split(rows, np.flatnonzero(np.diff(rows[:, 0])) + 1)
        for i, block in enumerate(blocks):
            if i and block[0, 0] != blocks[i - 1][0, 0] + 1:
                raise ValueError(f"Nonconsecutive cycle indices in {path}")
            measurement = measured_cycle(block) if i else None
            if paired and measurement is not None:
                measurement = (np.r_[measurement[0], charge_curve(block)], measurement[1])
            readings.append(measurement)
    src = history_sources(np.array([r is not None for r in readings], dtype=bool))[-LENGTH:]
    if len(src) != LENGTH or src.min() < 0 or src[-1] != len(readings) - 1:
        raise ValueError("Supply enough consecutive CS2 records for 50 usable cycles and a measured anchor")
    held = int(np.sum(src != np.arange(len(readings)-LENGTH, len(readings))))
    if held:
        warnings.warn(f"Used previous measured discharge for {held} of 50 history rows", stacklevel=2)
    q, total = zip(*(readings[i] for i in src))
    return np.array(q)[None], np.array(total)[None]


def prepare(raw_root: Path, output: Path | None = None, *, paired=False):
    """Recover discharge histories from raw Excel rows, using audited identities and validity."""
    labels = pd.read_csv(DATA_L50 / "processed/evaluation_labels.csv")
    output = output or (PAIRED_DATA if paired else DATA)
    q = np.full((len(labels), len(GRID) * (2 if paired else 1)), np.nan)
    total = np.full(len(labels), np.nan)
    source = np.full(len(labels), -1)
    for battery, cell in labels.groupby("battery_id", sort=False):
        if not np.all(np.diff(cell.cycle) == 1):
            raise ValueError(f"Nonconsecutive cycles for {battery}")
        local = history_sources(cell.label_valid.to_numpy())
        known = local >= 0
        source[cell.index[known]] = cell.index.to_numpy()[local[known]]
        for file, group in cell.groupby("source_file", sort=False):
            path = raw_root / battery / Path(file).name
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if not group.source_sha256.eq(digest).all():
                raise ValueError(f"Source mismatch: {path}")
            rows = read_channel(path, group.source_sheet.unique().item(), charge=paired)
            for i, r in enumerate(group.itertuples()):
                # Excel row 2 is at array index 0.
                block = rows[r.row_first - 2:r.row_last - 1]
                if len(block) != r.row_last - r.row_first + 1 or not np.all(block[:, 0] == r.raw_cycle):
                    raise ValueError(f"Cycle identity mismatch: {battery} {r.cycle}")
                measurement = measured_cycle(block) if i else None
                if (measurement is not None) != r.label_valid:
                    raise ValueError(f"Raw quality flags differ at {battery} cycle {r.cycle}")
                if measurement is not None:
                    q[r.Index, :len(GRID)], total[r.Index] = measurement
                    if paired:
                        try:
                            q[r.Index, len(GRID):] = charge_curve(block)
                        except ValueError as exc:
                            raise ValueError(f"{battery} cycle {r.cycle}: {exc}") from exc
        print(f"{battery}: {cell.label_valid.sum()} measured / {len(cell)} cycles", flush=True)
    valid = labels.label_valid.to_numpy()
    np.testing.assert_allclose(total[valid] / NOMINAL_AH, labels.SOH_raw[valid], rtol=0, atol=1e-9)
    segment = (labels.source_file.ne(labels.source_file.shift()) | labels.raw_cycle.diff().ne(1)).cumsum()
    output.parent.mkdir(parents=True, exist_ok=True)
    extra = dict(cc_grid=CC_GRID, cv_grid=CV_GRID) if paired else {}
    np.savez_compressed(output, grid=GRID, curves_ah=q, capacity_ah=total, valid=valid, **extra,
                        source=source, segment=segment.to_numpy(), cycle=labels.cycle.to_numpy(),
                        battery=labels.battery_id.to_numpy(dtype=str), split=labels.split.to_numpy(dtype=str))
    print(f"Verified {labels.source_file.nunique()} workbooks, saved {output}", flush=True)
