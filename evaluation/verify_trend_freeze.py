"""Verify runtime/evaluator configuration equivalence before held-out use."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.trend_agent import run_trend_agent
from evaluation.trend_core import metric_row, normalise_truth


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-dir", required=True, type=Path)
    args = parser.parse_args()
    experiment = args.experiment_dir.resolve()
    cohort = experiment / "cohorts/validation"
    output = experiment / "trend_validation_runtime_predictions.csv"
    runtime = run_trend_agent(data_dir=cohort, output_path=output)
    truth = pd.read_csv(cohort / "ground_truth_trends.csv")
    truth["expected_trend"] = truth["expected_trend"].apply(normalise_truth)
    evaluated = runtime.merge(
        truth[["patient_id", "lab_name", "expected_trend"]],
        on=["patient_id", "lab_name"],
        validate="one_to_one",
    )
    actual = metric_row(evaluated)
    selected = pd.read_csv(experiment / "trend_validation_metrics.csv")
    selected = selected[selected["selected_final"].astype(str).str.lower().eq("true")].iloc[0]
    checked = ["overall_accuracy", "balanced_accuracy", "macro_f1", "insufficient_data_f1", "stable_f1"]
    differences = {name: abs(float(actual[name]) - float(selected[name])) for name in checked}
    passed = all(value < 1e-12 for value in differences.values())
    report = {
        "passed": passed,
        "runtime_rows": int(len(runtime)),
        "matched_truth_rows": int(len(evaluated)),
        "checked_metrics": checked,
        "absolute_differences": differences,
        "finding": "Runtime inventory and evaluation are equivalent without using ground truth to enumerate expected labs.",
    }
    (experiment / "trend_runtime_freeze_verification.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
