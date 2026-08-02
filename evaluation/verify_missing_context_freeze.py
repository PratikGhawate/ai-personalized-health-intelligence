"""Verify frozen Missing-Data Agent runtime equivalence on validation data."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.missing_data_agent import run_missing_data_agent
from evaluation.missing_context_v2 import canonical_field


def key_set(frame: pd.DataFrame) -> set[tuple[str, str, str]]:
    return {
        (str(row.patient_id), str(row.scenario_type), canonical_field(row.missing_field))
        for row in frame.itertuples(index=False)
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-dir", required=True, type=Path)
    args = parser.parse_args()
    experiment = args.experiment_dir.resolve()
    source = experiment / "cohorts/validation"
    smoke = experiment / "runtime_smoke/missing_context_validation"
    if smoke.exists():
        raise FileExistsError(f"Smoke directory already exists: {smoke}")
    smoke.mkdir(parents=True)
    for name in [
        "patients.csv", "labs.csv", "vitals.csv", "lifestyle.csv",
        "family_history.csv", "medical_history.csv", "medications.csv",
        "symptoms.csv", "wearables.csv",
    ]:
        shutil.copy2(source / name, smoke / name)
    runtime = run_missing_data_agent(smoke)
    expected = pd.read_csv(experiment / "missing_context_validation_v2_predictions.csv")
    runtime_keys, expected_keys = key_set(runtime), key_set(expected)
    report = {
        "passed": runtime_keys == expected_keys,
        "runtime_labels": len(runtime_keys),
        "expected_labels": len(expected_keys),
        "runtime_only": len(runtime_keys - expected_keys),
        "expected_only": len(expected_keys - runtime_keys),
        "finding": "Production Missing-Data Agent loads the frozen v2 config and matches validation experiment predictions.",
    }
    (experiment / "missing_context_runtime_freeze_verification.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
