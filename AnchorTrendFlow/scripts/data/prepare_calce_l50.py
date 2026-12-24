"""Build the CALCE L50 dataset from verified cycle features."""
import argparse
import json
from pathlib import Path
import shutil

import joblib
import numpy as np
import pandas as pd

from anchortrendflow.data.preprocess import FEATURES, fit_normalizer, sha
from anchortrendflow.data.window_dataset import build_index
from anchortrendflow.paths import DATA_L16, DATA_L50


def prepare(output):
    processed = output / "processed"
    assets = output / "preprocessing"
    processed.mkdir(parents=True, exist_ok=True)
    assets.mkdir(parents=True, exist_ok=True)
    source = DATA_L16 / "processed"
    clean = pd.read_csv(source / "cleaned_cycle_features.csv")
    labels = pd.read_csv(source / "evaluation_labels.csv")
    # Reuse verified feature extraction and its existing causal repairs.
    # Fill remaining history gaps from preceding observations within each battery.
    repair = []
    for battery, group in clean.groupby("battery_id", sort=False):
        for feature in FEATURES:
            last_index = None
            for i in group.index:
                value = clean.at[i, feature]
                if np.isfinite(value):
                    last_index = i
                elif last_index is not None and clean.at[i, "cycle"] - clean.at[last_index, "cycle"] <= 3:
                    clean.at[i, feature] = clean.at[last_index, feature]
                    repair.append(dict(battery_id=battery, cycle=int(clean.at[i,"cycle"]),
                                       feature=feature, value=float(clean.at[i,feature]),
                                       source_cycle=int(clean.at[last_index,"cycle"]),
                                       source_segment=int(clean.at[last_index,"segment"]),
                                       target_segment=int(clean.at[i,"segment"])))
    cfg = {"windows": {"L": 50, "horizons": [10,20,30,40], "stride": 1,
                       "allow_cross_segment": True}}
    index, rejected = build_index(clean, labels, cfg)
    # Require a measured valid anchor. Future labels remain untouched and valid.
    valid_anchors = set(zip(labels.loc[labels.label_valid,"battery_id"],
                            labels.loc[labels.label_valid,"cycle"]))
    keep = [ (r.battery_id,r.origin_cycle) in valid_anchors for r in index.itertuples()]
    discarded = index.loc[~np.asarray(keep), ["battery_id","split","L","H","origin_cycle"]].copy()
    discarded["reasons"] = "invalid_measured_anchor"
    rejected = pd.concat([rejected, discarded], ignore_index=True)
    index = index.loc[keep].reset_index(drop=True)
    if index.groupby(["split","H"]).ngroups != 12:
        raise ValueError("Missing split/horizon windows")
    scaler, fitted = fit_normalizer(clean, index)
    clean.to_csv(processed / "cleaned_cycle_features.csv", index=False)
    labels.to_csv(processed / "evaluation_labels.csv", index=False)
    index.to_csv(processed / "window_index.csv", index=False)
    rejected.to_csv(processed / "rejected_windows.csv", index=False)
    pd.DataFrame(repair).to_csv(processed / "additional_history_repairs.csv", index=False)
    fitted.to_csv(assets / "normalizer_fit_rows.csv", index=False)
    joblib.dump(scaler, assets / "normalizer.joblib")
    shutil.copy2(source / "splits.json", processed / "splits.json")
    counts = index.groupby(["split","H"]).size().unstack()
    counts.to_csv(processed / "window_counts.csv")
    provenance = index[["sample_id","battery_id","origin_cycle","H"]].copy()
    keyed = clean.set_index(["battery_id","cycle"])
    provenance["source_files"] = [json.dumps(keyed.loc[(r.battery_id,slice(r.history_start,r.target_end)), "source_file"].unique().tolist()) for r in index.itertuples()]
    provenance.to_csv(processed / "window_sources.csv", index=False)
    cfg.update(raw_root="E:/CodeDir/BatteryDir/dataset/CALCE",
               source_feature_sha256=sha(source/"cleaned_cycle_features.csv"),
               source_labels_sha256=sha(source/"evaluation_labels.csv"),
               history_repair="reuse archived causal features; additional forward hold at most 3 cycles within battery",
               labels="unchanged valid observed SOH; valid measured anchor",
               normalizer="unique training history rows across all horizons",
               split={"train":["CS2_35","CS2_36"],"val":["CS2_37"],"test":["CS2_38"]})
    (processed / "protocol.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    print(counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA_L50)
    args = parser.parse_args()
    if (args.output / "processed/protocol.json").exists():
        print(f"Using existing dataset at {args.output}")
    else:
        prepare(args.output)
