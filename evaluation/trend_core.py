"""Transparent longitudinal trend methods and sufficiency evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


CLASSES = ["decreasing", "increasing", "insufficient_data", "stable"]
METHODS = ["endpoint", "ols", "theil_sen", "median_window", "ensemble"]
EPSILON = 1e-9
EXPECTED_LABS_BY_SCENARIO = {
    "Metabolic risk": ["A1c", "Fasting glucose"],
    "Cardiovascular risk": ["LDL", "HDL", "Total cholesterol", "Triglycerides", "ApoB", "Lp(a)"],
    "Kidney safety": ["Creatinine", "eGFR", "BUN", "Urine albumin"],
    "Liver enzyme trend": ["ALT", "AST", "ALP", "Bilirubin"],
    "Anemia / fatigue": ["Hemoglobin", "Hematocrit", "MCV", "Ferritin", "Iron", "B12", "Folate"],
    "Thyroid / endocrine pattern": ["TSH", "Free T4", "Free T3"],
    "Medication safety / side-effect context": ["Creatinine", "eGFR", "ALT", "AST"],
    "Inflammation / autoimmune signal": ["CRP", "ESR", "WBC", "ANA"],
}


def normalise_truth(value: Any) -> str:
    text = str(value).strip().lower().replace(" ", "_")
    return "insufficient_data" if text in {"insufficient", "insufficient_data"} else text


@dataclass(frozen=True)
class SufficiencyResult:
    status: str
    rows: pd.DataFrame
    valid_measurements: int
    total_measurements: int
    temporal_span_days: float | None
    missing_proportion: float
    units: tuple[str, ...]
    duplicate_rows_resolved: int

    @property
    def sufficient(self) -> bool:
        return self.status == "sufficient"


def assess_sufficiency(
    rows: pd.DataFrame,
    minimum_valid_measurements: int = 3,
    minimum_temporal_span_days: int = 365,
    maximum_missing_proportion: float = 0.0,
) -> SufficiencyResult:
    required = {"lab_date", "lab_value", "unit"}
    if rows.empty or not required.issubset(rows.columns):
        return SufficiencyResult(
            "insufficient_measurements", rows.copy(), 0, int(len(rows)), None, 1.0, (), 0
        )

    work = rows.copy()
    work["_date"] = pd.to_datetime(work["lab_date"], errors="coerce")
    work["_value"] = pd.to_numeric(work["lab_value"], errors="coerce")
    total = int(len(work))
    valid = int((work["_date"].notna() & work["_value"].notna()).sum())
    missing_proportion = (total - valid) / total if total else 1.0
    units = tuple(
        sorted(
            {
                str(value).strip()
                for value in work.loc[work["_value"].notna(), "unit"]
                if pd.notna(value) and str(value).strip()
            }
        )
    )

    if len(units) != 1 and valid:
        return SufficiencyResult(
            "unit_conflict", work, valid, total, None, missing_proportion, units, 0
        )
    if valid < minimum_valid_measurements:
        return SufficiencyResult(
            "insufficient_measurements", work, valid, total, None, missing_proportion, units, 0
        )
    if missing_proportion > maximum_missing_proportion:
        return SufficiencyResult(
            "invalid_values", work, valid, total, None, missing_proportion, units, 0
        )

    usable = work.loc[work["_date"].notna() & work["_value"].notna()].copy()
    conflicts = usable.groupby("_date")["_value"].nunique()
    if (conflicts > 1).any():
        return SufficiencyResult(
            "unresolved_duplicates", usable, valid, total, None, missing_proportion, units, 0
        )
    before = len(usable)
    usable = usable.sort_values("_date").drop_duplicates("_date", keep="first")
    duplicates_resolved = int(before - len(usable))
    if len(usable) < minimum_valid_measurements:
        return SufficiencyResult(
            "insufficient_measurements",
            usable,
            len(usable),
            total,
            None,
            missing_proportion,
            units,
            duplicates_resolved,
        )
    span = float((usable["_date"].iloc[-1] - usable["_date"].iloc[0]).days)
    if span < minimum_temporal_span_days:
        return SufficiencyResult(
            "insufficient_time_span",
            usable,
            len(usable),
            total,
            span,
            missing_proportion,
            units,
            duplicates_resolved,
        )
    if float(np.max(np.abs(usable["_value"].to_numpy(dtype=float)))) <= EPSILON:
        return SufficiencyResult(
            "invalid_zero_denominator",
            usable,
            len(usable),
            total,
            span,
            missing_proportion,
            units,
            duplicates_resolved,
        )
    return SufficiencyResult(
        "sufficient",
        usable,
        len(usable),
        total,
        span,
        missing_proportion,
        units,
        duplicates_resolved,
    )


def _series(sufficiency: SufficiencyResult) -> tuple[np.ndarray, np.ndarray, float]:
    rows = sufficiency.rows.sort_values("_date")
    values = rows["_value"].to_numpy(dtype=float)
    days = (rows["_date"] - rows["_date"].iloc[0]).dt.total_seconds().to_numpy() / 86400.0
    scale = max(abs(float(values[0])), EPSILON)
    return days, values, scale


def endpoint_score(sufficiency: SufficiencyResult) -> float:
    _, values, scale = _series(sufficiency)
    return float((values[-1] - values[0]) / scale)


def ols_score(sufficiency: SufficiencyResult) -> float:
    days, values, scale = _series(sufficiency)
    slope = float(np.polyfit(days, values, 1)[0])
    return slope * float(days[-1] - days[0]) / scale


def theil_sen_score(sufficiency: SufficiencyResult) -> float:
    days, values, scale = _series(sufficiency)
    slopes = [
        (values[j] - values[i]) / (days[j] - days[i])
        for i, j in combinations(range(len(values)), 2)
        if days[j] != days[i]
    ]
    slope = float(np.median(slopes))
    return slope * float(days[-1] - days[0]) / scale


def median_window_score(sufficiency: SufficiencyResult) -> float:
    _, values, _ = _series(sufficiency)
    width = max(1, len(values) // 2)
    early = float(np.median(values[: width + (len(values) % 2)]))
    late = float(np.median(values[-(width + (len(values) % 2)) :]))
    return (late - early) / max(abs(early), EPSILON)


def monotonicity(sufficiency: SufficiencyResult, direction: str) -> float:
    _, values, _ = _series(sufficiency)
    changes = np.diff(values)
    if direction == "increasing":
        return float(np.mean(changes > 0))
    if direction == "decreasing":
        return float(np.mean(changes < 0))
    return float(np.mean(np.isclose(changes, 0)))


def label_score(score: float, threshold: float) -> str:
    if score > threshold:
        return "increasing"
    if score < -threshold:
        return "decreasing"
    return "stable"


def classify(
    rows: pd.DataFrame,
    method: str,
    threshold: float,
    gate_config: dict[str, Any],
) -> dict[str, Any]:
    sufficiency = assess_sufficiency(rows, **gate_config)
    base = {
        "sufficiency_status": sufficiency.status,
        "valid_measurements": sufficiency.valid_measurements,
        "total_measurements": sufficiency.total_measurements,
        "temporal_span_days": sufficiency.temporal_span_days,
        "missing_proportion": sufficiency.missing_proportion,
        "units": "|".join(sufficiency.units),
        "duplicate_rows_resolved": sufficiency.duplicate_rows_resolved,
        "method": method,
        "threshold": threshold,
    }
    if not sufficiency.sufficient:
        return {**base, "predicted_trend": "insufficient_data", "direction_score": None, "monotonicity": None}

    score_functions = {
        "endpoint": endpoint_score,
        "ols": ols_score,
        "theil_sen": theil_sen_score,
        "median_window": median_window_score,
    }
    if method in score_functions:
        score = score_functions[method](sufficiency)
        direction = label_score(score, threshold)
        return {
            **base,
            "predicted_trend": direction,
            "direction_score": score,
            "monotonicity": monotonicity(sufficiency, direction),
        }
    if method != "ensemble":
        raise ValueError(f"Unknown trend method: {method}")

    endpoint = endpoint_score(sufficiency)
    robust = theil_sen_score(sufficiency)
    endpoint_label = label_score(endpoint, threshold)
    robust_label = label_score(robust, threshold)
    if endpoint_label == robust_label and endpoint_label != "stable":
        agreement = monotonicity(sufficiency, endpoint_label)
        direction = endpoint_label if agreement >= 0.5 else "stable"
    else:
        agreement = max(
            monotonicity(sufficiency, "increasing"),
            monotonicity(sufficiency, "decreasing"),
        )
        direction = "stable"
    return {
        **base,
        "predicted_trend": direction,
        "direction_score": float(np.median([endpoint, robust])),
        "monotonicity": agreement,
    }


def predict_inventory(
    data_dir: Any,
    method: str,
    threshold: float,
    gate_config: dict[str, Any],
) -> pd.DataFrame:
    data_dir = pd.io.common.stringify_path(data_dir)
    patients = pd.read_csv(f"{data_dir}/patients.csv")[["patient_id", "scenario_type"]]
    labs = pd.read_csv(f"{data_dir}/labs.csv")
    rows = []
    grouped = {
        (str(pid), str(lab)): group.copy()
        for (pid, lab), group in labs.groupby(["patient_id", "canonical_lab_name"], dropna=False)
    }
    for patient in patients.itertuples(index=False):
        pid = str(patient.patient_id)
        scenario = str(patient.scenario_type)
        if scenario not in EXPECTED_LABS_BY_SCENARIO:
            raise ValueError(f"No expected-lab inventory for scenario: {scenario}")
        for lab in EXPECTED_LABS_BY_SCENARIO[scenario]:
            result = classify(
                grouped.get((pid, lab), pd.DataFrame()), method, threshold, gate_config
            )
            rows.append(
                {
                    "patient_id": pid,
                    "scenario_type": scenario,
                    "lab_name": lab,
                    **result,
                }
            )
    return pd.DataFrame(rows)


def predict_truth_inventory(
    data_dir: Any,
    method: str,
    threshold: float,
    gate_config: dict[str, Any],
) -> pd.DataFrame:
    """Evaluate runtime-style predictions against truth without using truth as input inventory."""
    data_dir = pd.io.common.stringify_path(data_dir)
    predictions = predict_inventory(data_dir, method, threshold, gate_config)
    truth = pd.read_csv(f"{data_dir}/ground_truth_trends.csv")
    truth["patient_id"] = truth["patient_id"].astype(str)
    truth["expected_trend"] = truth["expected_trend"].apply(normalise_truth)
    truth = truth[["patient_id", "lab_name", "expected_trend", "expected_reason"]]
    output = predictions.merge(
        truth,
        on=["patient_id", "lab_name"],
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not output["_merge"].eq("both").all():
        mismatch = output[output["_merge"] != "both"][["patient_id", "lab_name", "_merge"]]
        raise ValueError(f"Declared runtime inventory differs from benchmark inventory:\n{mismatch}")
    return output.drop(columns="_merge")


def metric_row(predictions: pd.DataFrame) -> dict[str, float | int]:
    y_true = predictions["expected_trend"]
    y_pred = predictions["predicted_trend"]
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASSES, zero_division=0
    )
    weights = support / support.sum()
    return {
        "n": int(len(predictions)),
        "overall_accuracy": float(np.mean(y_true.to_numpy() == y_pred.to_numpy())),
        "balanced_accuracy": float(np.mean(recall)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "weighted_f1": float(np.sum(f1 * weights)),
        "minimum_class_f1": float(np.min(f1)),
        **{f"{label}_f1": float(value) for label, value in zip(CLASSES, f1)},
    }


def class_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    precision, recall, f1, support = precision_recall_fscore_support(
        predictions["expected_trend"],
        predictions["predicted_trend"],
        labels=CLASSES,
        zero_division=0,
    )
    return pd.DataFrame(
        {
            "class": CLASSES,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support.astype(int),
        }
    )


def confusion(predictions: pd.DataFrame) -> pd.DataFrame:
    matrix = confusion_matrix(
        predictions["expected_trend"], predictions["predicted_trend"], labels=CLASSES
    )
    rows = []
    for i, true_label in enumerate(CLASSES):
        for j, predicted_label in enumerate(CLASSES):
            rows.append(
                {"true_class": true_label, "predicted_class": predicted_label, "count": int(matrix[i, j])}
            )
    return pd.DataFrame(rows)
