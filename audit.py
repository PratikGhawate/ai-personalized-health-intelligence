"""Read-only structural audit for the checked-in synthetic CareGraph dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"

SOURCE_FILES = (
    "patients.csv",
    "encounters.csv",
    "labs.csv",
    "medications.csv",
    "symptoms.csv",
    "vitals.csv",
    "lifestyle.csv",
    "family_history.csv",
    "medical_history.csv",
    "wearables.csv",
    "ground_truth_trends.csv",
    "ground_truth_missing_data.csv",
    "ground_truth_safety_flags.csv",
    "ground_truth_visit_questions.csv",
)

GROUND_TRUTH_FILES = (
    "ground_truth_trends.csv",
    "ground_truth_missing_data.csv",
    "ground_truth_safety_flags.csv",
    "ground_truth_visit_questions.csv",
)


def audit_dataset(data_dir: Path, preview_rows: int = 0) -> None:
    frames: dict[str, pd.DataFrame] = {}
    missing_files: list[str] = []

    for filename in SOURCE_FILES:
        path = data_dir / filename
        if not path.is_file():
            missing_files.append(filename)
            continue
        frame = pd.read_csv(path)
        frames[filename] = frame
        print(f"{filename}")
        print(f"  rows: {len(frame)}")
        print(f"  columns: {len(frame.columns)}")
        print(f"  missing values: {int(frame.isna().sum().sum())}")

    if missing_files:
        raise FileNotFoundError(
            "Missing required synthetic dataset files: " + ", ".join(missing_files)
        )

    if preview_rows > 0:
        print("\nGround-truth previews")
        for filename in GROUND_TRUTH_FILES:
            print(f"\n{filename}")
            print(frames[filename].head(preview_rows).to_string(index=False))


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit CareGraph synthetic CSV structure without modifying data."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--preview-rows",
        type=int,
        default=0,
        help="Print this many rows from each ground-truth table (default: 0).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_arguments()
    if arguments.preview_rows < 0:
        raise ValueError("--preview-rows must be non-negative")
    audit_dataset(arguments.data_dir.resolve(), arguments.preview_rows)
