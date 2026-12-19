"""CLI runner for Duplicate Listing Finder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.pipeline import run_pipeline, save_outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run hybrid Duplicate Listing Finder pipeline.")
    parser.add_argument("--input", type=str, default="data/listings.csv", help="Path to input listings CSV.")
    parser.add_argument("--groups-output", type=str, default="groups.csv", help="Path to mandatory groups.csv output.")
    parser.add_argument("--output-dir", type=str, default="output", help="Directory for detailed results CSVs.")
    parser.add_argument("--match-threshold", type=float, default=0.72, help="Minimum pairwise confidence to merge.")
    parser.add_argument("--review-threshold", type=float, default=0.88, help="Confidence below which groups are flagged for review.")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input dataset not found: {input_path}")

    df = pd.read_csv(input_path)
    result = run_pipeline(
        df=df,
        match_threshold=args.match_threshold,
        review_threshold=args.review_threshold,
    )
    paths = save_outputs(result, groups_path=args.groups_output, output_dir=args.output_dir)

    print("=== Duplicate Listing Finder Summary ===")
    for k, v in result.summary.items():
        print(f"  {k}: {v}")
    print("\n=== Written Outputs ===")
    for label, p in paths.items():
        print(f"  {label}: {p}")

    # Save summary JSON for quick reference
    summary_json = Path(args.output_dir) / "run_summary.json"
    summary_json.write_text(json.dumps(result.summary, indent=2))
    print(f"  summary_json: {summary_json}")


if __name__ == "__main__":
    main()
