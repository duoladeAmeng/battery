"""Supplementary PatchTST control using every valid training pair in ATF's shared bank."""
import json
from pathlib import Path

import run_patchtst as baseline

OUT = baseline.HF_RESULTS / "innovation_flow"

if __name__ == "__main__":
    source = json.loads((baseline.OUT / "source.json").read_text())
    if baseline.digest(Path(baseline.patchtst.__file__)) != source["vendored_sha256"]:
        raise ValueError("PatchTST source differs from the recorded snapshot")
    profile = json.loads((baseline.OUT / "selection.json").read_text())["selected"]
    if profile != "medium":
        raise ValueError("Changed baseline profile")
    for h in baseline.HS:
        for seed in baseline.SEEDS:
            baseline.train(profile, h, seed, shared=OUT)
    baseline.test(profile, "MS", shared=OUT)
