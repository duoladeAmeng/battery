"""Command-line entry point for a single AnchorTrendFlow training run."""
from anchortrendflow.training import ROOT, load_windows, main, metrics, predict

__all__ = ["ROOT", "load_windows", "main", "metrics", "predict"]


if __name__ == "__main__":
    main()
