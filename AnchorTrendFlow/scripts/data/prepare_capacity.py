"""Extract CALCE CS2 discharge curves from the original workbooks."""
import argparse
from pathlib import Path

from anchortrendflow.data.capacity import prepare


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_root", type=Path)
    parser.add_argument("--paired", action="store_true", help="Also extract charge curves")
    args = parser.parse_args()
    prepare(args.raw_root, paired=args.paired)
