"""Verify archived cycle features against CALCE workbooks and audit same-session length limits."""
from pathlib import Path
import argparse
import hashlib
import pandas as pd

from anchortrendflow.paths import DATA_L16, DATA_L50

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("raw_root", type=Path)
args = parser.parse_args()
out = DATA_L50 / "audit"
out.mkdir(parents=True, exist_ok=True)
cycles = pd.read_csv(DATA_L16 / "processed/cleaned_cycle_features.csv")
sources = cycles[["battery_id", "source_file", "source_sha256"]].drop_duplicates().copy()
for i, row in sources.iterrows():
    path = args.raw_root / row.battery_id / Path(row.source_file).name
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != row.source_sha256:
        raise ValueError(f"Checksum mismatch: {path}")
    sources.loc[i, "verified_path"] = str(path.resolve())
sources.to_csv(out / "verified_workbooks.csv", index=False)
segments = cycles.groupby(["battery_id", "split", "segment"]).size().rename("cycles").reset_index()
segments.to_csv(out / "segments.csv", index=False)
rows = []
for (battery, split), group in segments.groupby(["battery_id", "split"]):
    for horizon in (10, 20, 30, 40):
        possible = (group.cycles - 50 - horizon + 1).clip(lower=0).sum()
        rows.append(dict(battery=battery, split=split, L=50, H=horizon,
                         max_segment=group.cycles.max(), candidate_windows=possible))
pd.DataFrame(rows).to_csv(out / "strict_window_counts.csv", index=False)
print(f"Verified {len(sources)} workbooks. Audit saved to {out}")
