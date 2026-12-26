"""Run the synthetic classification demonstration."""

import argparse
import json
from .model import run_demo


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train and evaluate on invented transaction data.")
    parser.add_argument("--samples", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args(argv)
    if not 100 <= args.samples <= 10000:
        parser.error("--samples must be between 100 and 10000")
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    print(json.dumps(run_demo(args.samples, args.seed, args.threshold), indent=2, allow_nan=False))
    return 0
