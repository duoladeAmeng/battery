"""Shared paths for experiments run from this repository."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if not (ROOT / "pyproject.toml").is_file():
    # A wheel installation runs the scripts from a separate checkout.
    ROOT = Path.cwd()

DATA_L16 = ROOT / "data/calce_L16"
DATA_L50 = ROOT / "data/calce_L50"
RESULTS_L16 = ROOT / "results/calce_L16"
RESULTS_L50 = ROOT / "results/calce_L50"
PAIRED_CAPACITY = RESULTS_L50 / "paired_capacity"
PAIRED_BASELINES = RESULTS_L50 / "paired_baselines"
HF_RESULTS = RESULTS_L50 / "health_factors"
LEGACY_RESULTS = RESULTS_L50 / "legacy"
BASELINE = LEGACY_RESULTS / "baseline"
PAPER = LEGACY_RESULTS / "dit_ablation"


def dataset_paths(root: Path) -> tuple[Path, Path]:
    """Resolve both current data folders and roots recorded by older runs."""
    root = Path(root).resolve()
    if root == ROOT:
        root = DATA_L16
    elif root == RESULTS_L50 / "dataset" and not root.exists():
        root = DATA_L50
    if (root / "data/processed/window_index.csv").is_file():
        return root / "data/processed", root / "artifacts/preprocessing"
    return root / "processed", root / "preprocessing"
