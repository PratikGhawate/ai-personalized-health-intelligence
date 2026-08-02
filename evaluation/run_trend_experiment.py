"""Staged trend development, validation selection, and one-shot test evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.trend_core import (
    CLASSES,
    METHODS,
    class_metrics,
    confusion,
    metric_row,
    predict_truth_inventory,
)


DEFAULT_EXPERIMENT = ROOT / "paper_revision_experiments/20260731_174444"
FROZEN_CONFIG = ROOT / "evaluation/trend_config.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_protocol(experiment_dir: Path) -> dict[str, Any]:
    return json.loads((experiment_dir / "experiment_config.json").read_text(encoding="utf-8"))


def gate_config(protocol: dict[str, Any]) -> dict[str, Any]:
    trend = protocol["trend"]
    return {
        "minimum_valid_measurements": int(trend["minimum_valid_measurements"]),
        "minimum_temporal_span_days": int(trend["minimum_temporal_span_days"]),
        "maximum_missing_proportion": float(trend["maximum_missing_proportion"]),
    }


def threshold_grid(protocol: dict[str, Any]) -> list[float]:
    grid = protocol["trend"]["threshold_grid"]
    return [round(float(value), 2) for value in np.arange(grid["start"], grid["stop"] + 0.0001, grid["step"])]


def relabel_scores(base: pd.DataFrame, threshold: float) -> pd.DataFrame:
    output = base.copy()
    sufficient = output["sufficiency_status"].eq("sufficient")
    scores = pd.to_numeric(output["direction_score"], errors="coerce")
    output.loc[sufficient & (scores > threshold), "predicted_trend"] = "increasing"
    output.loc[sufficient & (scores < -threshold), "predicted_trend"] = "decreasing"
    output.loc[sufficient & scores.between(-threshold, threshold, inclusive="both"), "predicted_trend"] = "stable"
    output.loc[~sufficient, "predicted_trend"] = "insufficient_data"
    output["threshold"] = threshold
    return output


def select_threshold(group: pd.DataFrame, tie: float) -> pd.Series:
    candidates = group[group["macro_f1"] >= group["macro_f1"].max() - tie].copy()
    return candidates.sort_values(
        ["balanced_accuracy", "overall_accuracy", "minimum_class_f1", "threshold"],
        ascending=[False, False, False, False],
    ).iloc[0]


def develop(experiment_dir: Path, protocol: dict[str, Any]) -> None:
    output_path = experiment_dir / "trend_threshold_sweep.csv"
    if output_path.exists():
        raise FileExistsError(f"Development output already exists: {output_path}")
    cohort = experiment_dir / "cohorts/development"
    gate = gate_config(protocol)
    rows = []
    base_predictions: dict[str, pd.DataFrame] = {}
    for method in METHODS:
        if method != "ensemble":
            base_predictions[method] = predict_truth_inventory(cohort, method, 0.0, gate)
        for threshold in threshold_grid(protocol):
            if method == "ensemble":
                predictions = predict_truth_inventory(cohort, method, threshold, gate)
            else:
                predictions = relabel_scores(base_predictions[method], threshold)
            rows.append({"cohort": "development", "method": method, "threshold": threshold, **metric_row(predictions)})
    sweep = pd.DataFrame(rows)
    sweep.to_csv(output_path, index=False)
    tie = float(protocol["trend"]["effective_tie_macro_f1"])
    selected = pd.DataFrame(
        [select_threshold(group, tie) for _, group in sweep.groupby("method", sort=False)]
    ).reset_index(drop=True)
    selected["selection_status"] = "development_selected_threshold"
    selected.to_csv(experiment_dir / "trend_development_metrics.csv", index=False)
    print(selected[["method", "threshold", "macro_f1", "balanced_accuracy", "overall_accuracy", "minimum_class_f1"]].to_string(index=False))


def validate(experiment_dir: Path, protocol: dict[str, Any]) -> None:
    output_path = experiment_dir / "trend_validation_metrics.csv"
    if output_path.exists() or FROZEN_CONFIG.exists():
        raise FileExistsError("Validation selection or frozen trend config already exists")
    development = pd.read_csv(experiment_dir / "trend_development_metrics.csv")
    cohort = experiment_dir / "cohorts/validation"
    gate = gate_config(protocol)
    validation_rows = []
    for row in development.itertuples(index=False):
        predictions = predict_truth_inventory(cohort, row.method, float(row.threshold), gate)
        validation_rows.append(
            {
                "cohort": "validation",
                "method": row.method,
                "threshold": float(row.threshold),
                **metric_row(predictions),
            }
        )
    validation = pd.DataFrame(validation_rows)
    best_macro = validation["macro_f1"].max()
    candidates = validation[
        validation["macro_f1"] >= best_macro - float(protocol["trend"]["method_tie_macro_f1"])
    ].copy()
    rank = {name: index for index, name in enumerate(["endpoint", "theil_sen", "ols", "median_window", "ensemble"])}
    candidates["interpretability_rank"] = candidates["method"].map(rank)
    final = candidates.sort_values(
        ["insufficient_data_f1", "stable_f1", "interpretability_rank"],
        ascending=[False, False, True],
    ).iloc[0]
    validation["selected_final"] = validation["method"].eq(final["method"])
    validation.to_csv(output_path, index=False)

    frozen = {
        "config_version": "trend-runtime-v2.0",
        "frozen_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "method": str(final["method"]),
        "threshold": float(final["threshold"]),
        "gate": gate,
        "selection": {
            "development_primary_metric": "macro_f1",
            "validation_macro_f1": float(final["macro_f1"]),
            "validation_insufficient_data_f1": float(final["insufficient_data_f1"]),
            "validation_stable_f1": float(final["stable_f1"]),
            "development_metrics_sha256": sha256_file(experiment_dir / "trend_development_metrics.csv"),
            "validation_metrics_sha256": sha256_file(output_path),
        },
        "dataset": {
            "development_seed": protocol["cohorts"]["development"]["seed"],
            "validation_seed": protocol["cohorts"]["validation"]["seed"],
            "held_out_seed": protocol["cohorts"]["held_out_test"]["seed"],
            "version": protocol["dataset_version"],
        },
    }
    FROZEN_CONFIG.write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    print(validation.to_string(index=False))
    print(f"Frozen: method={frozen['method']} threshold={frozen['threshold']}")


def grouped_metrics(predictions: pd.DataFrame, column: str) -> pd.DataFrame:
    rows = []
    for value, group in predictions.groupby(column, dropna=False):
        rows.append({column: value, **metric_row(group)})
    return pd.DataFrame(rows)


def bootstrap_intervals(
    predictions: pd.DataFrame, resamples: int, seed: int
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    patient_ids = predictions["patient_id"].drop_duplicates().to_numpy()
    metric_names = [
        "overall_accuracy",
        "balanced_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "minimum_class_f1",
        "insufficient_data_f1",
        "stable_f1",
    ]
    values = {name: [] for name in metric_names}
    grouped = {pid: group for pid, group in predictions.groupby("patient_id")}
    for _ in range(resamples):
        sampled = rng.choice(patient_ids, size=len(patient_ids), replace=True)
        sample = pd.concat([grouped[pid] for pid in sampled], ignore_index=True)
        metrics = metric_row(sample)
        for name in metric_names:
            values[name].append(metrics[name])
    point = metric_row(predictions)
    return pd.DataFrame(
        [
            {
                "metric": name,
                "estimate": point[name],
                "ci_lower_95": float(np.quantile(series, 0.025)),
                "ci_upper_95": float(np.quantile(series, 0.975)),
                "resamples": resamples,
                "cluster_unit": "patient_id",
                "seed": seed,
            }
            for name, series in values.items()
        ]
    )


def test(experiment_dir: Path, protocol: dict[str, Any]) -> None:
    output_path = experiment_dir / "trend_held_out_metrics.csv"
    if output_path.exists():
        raise FileExistsError("Held-out output already exists; one-shot evaluation enforced")
    frozen = json.loads(FROZEN_CONFIG.read_text(encoding="utf-8"))
    frozen_hash = sha256_file(FROZEN_CONFIG)
    cohort = experiment_dir / "cohorts/held_out_test"
    predictions = predict_truth_inventory(
        cohort, frozen["method"], float(frozen["threshold"]), frozen["gate"]
    )
    metrics = {
        "cohort": "held_out_test",
        "dataset_seed": protocol["cohorts"]["held_out_test"]["seed"],
        "dataset_version": protocol["dataset_version"],
        "method": frozen["method"],
        "threshold": frozen["threshold"],
        "trend_config_sha256": frozen_hash,
        "evaluated_at": datetime.now(timezone.utc).astimezone().isoformat(),
        **metric_row(predictions),
    }
    pd.DataFrame([metrics]).to_csv(output_path, index=False)
    predictions.to_csv(experiment_dir / "trend_held_out_predictions.csv", index=False)
    class_metrics(predictions).assign(cohort="held_out_test").to_csv(
        experiment_dir / "trend_per_class_metrics.csv", index=False
    )
    grouped_metrics(predictions, "scenario_type").to_csv(
        experiment_dir / "trend_per_scenario_metrics.csv", index=False
    )
    grouped_metrics(predictions, "lab_name").to_csv(
        experiment_dir / "trend_per_biomarker_metrics.csv", index=False
    )
    confusion(predictions).assign(cohort="held_out_test").to_csv(
        experiment_dir / "trend_confusion_matrix.csv", index=False
    )
    bootstrap_intervals(
        predictions,
        int(protocol["trend"]["bootstrap_resamples"]),
        int(protocol["trend"]["bootstrap_seed"]),
    ).to_csv(experiment_dir / "trend_bootstrap_intervals.csv", index=False)
    errors = predictions[predictions["expected_trend"] != predictions["predicted_trend"]].copy()
    errors["error_type"] = errors["expected_trend"] + "_as_" + errors["predicted_trend"]
    errors.to_csv(experiment_dir / "trend_error_analysis.csv", index=False)

    development = pd.read_csv(experiment_dir / "trend_development_metrics.csv")
    validation = pd.read_csv(experiment_dir / "trend_validation_metrics.csv")
    comparison = development.merge(
        validation,
        on=["method", "threshold"],
        suffixes=("_development", "_validation"),
    )
    comparison["held_out_macro_f1"] = np.where(
        comparison["method"].eq(frozen["method"]), metrics["macro_f1"], np.nan
    )
    comparison["held_out_overall_accuracy"] = np.where(
        comparison["method"].eq(frozen["method"]), metrics["overall_accuracy"], np.nan
    )
    comparison["held_out_status"] = np.where(
        comparison["method"].eq(frozen["method"]), "evaluated_selected_method", "not_evaluated_on_test"
    )
    comparison.to_csv(experiment_dir / "trend_method_comparison.csv", index=False)
    print(pd.DataFrame([metrics]).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["develop", "validate", "test"])
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT)
    args = parser.parse_args()
    experiment_dir = args.experiment_dir.resolve()
    protocol = load_protocol(experiment_dir)
    {"develop": develop, "validate": validate, "test": test}[args.stage](experiment_dir, protocol)


if __name__ == "__main__":
    main()
