"""Staged legacy and stateful missing-context evaluation."""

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

from agents.missing_data_agent import run_missing_data_agent_legacy
from evaluation.missing_context_v2 import (
    CANONICAL_MAP,
    CANONICAL_MAPPING_VERSION,
    SCENARIO_RULES,
    VERSION,
    canonical_field,
    load_tables,
    patient_tables,
    predict,
    slug,
)


DEFAULT_EXPERIMENT = ROOT / "paper_revision_experiments/20260731_174444"
FROZEN_CONFIG = ROOT / "evaluation/missing_context_config.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def keys(frame: pd.DataFrame) -> set[tuple[str, str, str]]:
    if frame.empty:
        return set()
    return {
        (str(row.patient_id), slug(row.scenario_type), canonical_field(row.missing_field))
        for row in frame.itertuples(index=False)
    }


def set_metrics(truth: pd.DataFrame, predicted: pd.DataFrame) -> dict[str, Any]:
    truth_keys, pred_keys = keys(truth), keys(predicted)
    tp, fp, fn = len(truth_keys & pred_keys), len(pred_keys - truth_keys), len(truth_keys - pred_keys)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "truth_labels": len(truth_keys),
        "predicted_labels": len(pred_keys),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "micro_precision": precision,
        "micro_recall": recall,
        "micro_f1": f1,
    }


def field_metrics(truth: pd.DataFrame, predicted: pd.DataFrame) -> pd.DataFrame:
    truth_keys, pred_keys = keys(truth), keys(predicted)
    fields = sorted({key[2] for key in truth_keys | pred_keys})
    rows = []
    for field in fields:
        truth_field = {(pid, scenario) for pid, scenario, item in truth_keys if item == field}
        pred_field = {(pid, scenario) for pid, scenario, item in pred_keys if item == field}
        tp, fp, fn = len(truth_field & pred_field), len(pred_field - truth_field), len(truth_field - pred_field)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        rows.append({"missing_field": field, "support": len(truth_field), "true_positives": tp, "false_positives": fp, "false_negatives": fn, "precision": p, "recall": r, "f1": f1})
    return pd.DataFrame(rows)


def full_metrics(truth: pd.DataFrame, predicted: pd.DataFrame) -> dict[str, Any]:
    micro = set_metrics(truth, predicted)
    per_field = field_metrics(truth, predicted)
    return {
        **micro,
        "macro_precision": float(per_field["precision"].mean()) if not per_field.empty else 0.0,
        "macro_recall": float(per_field["recall"].mean()) if not per_field.empty else 0.0,
        "macro_f1": float(per_field["f1"].mean()) if not per_field.empty else 0.0,
        "field_count": int(len(per_field)),
    }


def evaluate_cohort(experiment: Path, cohort_name: str, run_legacy: bool = True) -> dict[str, Any]:
    cohort = experiment / "cohorts" / cohort_name
    truth = pd.read_csv(cohort / "ground_truth_missing_data.csv")
    truth["patient_id"] = truth["patient_id"].astype(str)
    if run_legacy:
        legacy = run_missing_data_agent_legacy(cohort)
    else:
        legacy = pd.read_csv(cohort / "predicted_missing_data.csv")
    revised, states = predict(cohort)
    legacy.to_csv(experiment / f"missing_context_{cohort_name}_legacy_predictions.csv", index=False)
    revised.to_csv(experiment / f"missing_context_{cohort_name}_v2_predictions.csv", index=False)
    states.to_csv(experiment / f"missing_context_{cohort_name}_states.csv", index=False)
    return {
        "truth": truth,
        "legacy": legacy,
        "revised": revised,
        "states": states,
        "legacy_metrics": full_metrics(truth, legacy),
        "revised_metrics": full_metrics(truth, revised),
    }


def write_ground_truth_audit(experiment: Path, result: dict[str, Any]) -> None:
    truth = result["truth"]
    label_counts = truth["missing_field"].value_counts().sort_values(ascending=False)
    multi = truth.groupby("patient_id").size()
    lines = [
        "# Missing-Context Ground-Truth Audit",
        "",
        "Status: generator mechanics verified; clinical completeness and requirement status are not expert-adjudicated.",
        "",
        "## Generation mechanism",
        "",
        "- Labels are sampled from scenario-specific `MISSING_RULES` in `generate_caregraph_synthetic.py:497-539` and supplemented by absent optional labs and incomplete longitudinal lab series at lines 1265-1317.",
        "- The patient scenario is provided directly to the legacy detector and selects its rule list. This is explicit task leakage and limits generalisation claims.",
        "- The generator represents missing-like values using null, blank, `missing`, `unknown`, and `None`; the label file does not distinguish absent from unknown.",
        "- Contradictory information is not a distinct ground-truth state. `required`, `recommended`, `optional`, `present`, `unknown`, `contradictory`, and `not_applicable` are therefore not independently labelled.",
        "- Multiple labels per patient are allowed. In the development cohort the maximum is " + str(int(multi.max())) + " and the median is " + f"{float(multi.median()):.1f}.",
        "- Incidental generator missingness outside each sampled missing plan is not comprehensively labelled, so exact matching can count defensible detections as false positives.",
        "- `medication_history` and `medication_supplement_context` plans do not directly mutate a corresponding source field; some labels are not observable from the normalised record.",
        "- Composite `B12_or_folate` and `ApoB_or_Lp(a)` labels can be sampled even when stochastic omission does not remove either component, creating further observable-label mismatches.",
        "",
        "## Development label inventory",
        "",
        f"Development rows: {len(truth)}; unique patients with labels: {truth['patient_id'].nunique()}.",
        "",
        "| Field | Count |",
        "|---|---:|",
    ]
    lines.extend(f"| `{field}` | {int(count)} |" for field, count in label_counts.items())
    lines.extend(
        [
            "",
            "## Evaluation interpretation",
            "",
            "The legacy score remains a benchmark exact-set result, not a complete measure of clinically reasonable missing context. Revised strict metrics use schema-aligned exact canonical fields. Semantic metrics use only the frozen exact alias map and are not human-adjudicated. The annotation template must be completed by reviewers before any adjudicated semantic claim.",
        ]
    )
    (experiment / "missing_context_ground_truth_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def metric_record(cohort: str, detector: str, status: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {"cohort": cohort, "detector": detector, "status": status, **metrics}


def develop(experiment: Path) -> None:
    if (experiment / "missing_context_development_v2_predictions.csv").exists():
        raise FileExistsError("Missing-context development already run")
    result = evaluate_cohort(experiment, "development")
    historical = pd.read_csv(ROOT / "data/missing_data_agent_metrics.csv").iloc[0].to_dict()
    legacy_rows = [
        {
            "cohort": "historical_seed_20260705",
            "detector": "legacy",
            "status": "development_history",
            "truth_labels": 533,
            "predicted_labels": 519,
            "true_positives": int(historical["true_positives"]),
            "false_positives": int(historical["false_positives"]),
            "false_negatives": int(historical["false_negatives"]),
            "micro_precision": float(historical["precision"]),
            "micro_recall": float(historical["recall"]),
            "micro_f1": float(historical["f1_score"]),
            "macro_precision": None,
            "macro_recall": None,
            "macro_f1": None,
            "field_count": None,
        },
        metric_record("development", "legacy", "development", result["legacy_metrics"]),
    ]
    pd.DataFrame(legacy_rows).to_csv(experiment / "missing_context_legacy_metrics.csv", index=False)
    pd.DataFrame([metric_record("development", VERSION, "development", result["revised_metrics"])]).to_csv(experiment / "missing_context_strict_metrics.csv", index=False)
    write_ground_truth_audit(experiment, result)
    print(pd.DataFrame(legacy_rows + [metric_record("development", VERSION, "development", result["revised_metrics"])]).to_string(index=False))


def validate(experiment: Path) -> None:
    if FROZEN_CONFIG.exists():
        raise FileExistsError("Frozen missing-context config already exists")
    result = evaluate_cohort(experiment, "validation")
    strict_path = experiment / "missing_context_strict_metrics.csv"
    strict = pd.read_csv(strict_path)
    strict = pd.concat([strict, pd.DataFrame([metric_record("validation", VERSION, "validation", result["revised_metrics"])])], ignore_index=True)
    strict.to_csv(strict_path, index=False)
    config = {
        "config_version": VERSION,
        "frozen_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "canonical_mapping_version": CANONICAL_MAPPING_VERSION,
        "canonical_map": CANONICAL_MAP,
        "scenario_rules": SCENARIO_RULES,
        "fuzzy_matching": False,
        "scenario_conditioned": True,
        "validation_metrics": result["revised_metrics"],
        "development_metrics_sha256": sha256_file(strict_path),
        "held_out_evaluated": False,
    }
    FROZEN_CONFIG.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame([metric_record("validation", VERSION, "validation", result["revised_metrics"])]).to_string(index=False))


def bootstrap(truth: pd.DataFrame, predicted: pd.DataFrame, resamples: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    patient_ids = sorted(set(truth["patient_id"].astype(str)) | set(predicted["patient_id"].astype(str)))
    truth_groups = {pid: group for pid, group in truth.groupby(truth["patient_id"].astype(str))}
    pred_groups = {pid: group for pid, group in predicted.groupby(predicted["patient_id"].astype(str))}
    values = {name: [] for name in ("micro_precision", "micro_recall", "micro_f1", "macro_f1")}
    empty_truth = truth.iloc[0:0]
    empty_pred = predicted.iloc[0:0]
    for _ in range(resamples):
        sampled = rng.choice(patient_ids, size=len(patient_ids), replace=True)
        t = pd.concat([truth_groups.get(pid, empty_truth) for pid in sampled], ignore_index=True)
        p = pd.concat([pred_groups.get(pid, empty_pred) for pid in sampled], ignore_index=True)
        # Relabel sampled patients by draw position so duplicate clusters remain duplicated.
        offsets_t, offsets_p = [], []
        for draw, pid in enumerate(sampled):
            tg = truth_groups.get(pid, empty_truth).copy(); pg = pred_groups.get(pid, empty_pred).copy()
            if not tg.empty: tg["patient_id"] = f"draw_{draw}"
            if not pg.empty: pg["patient_id"] = f"draw_{draw}"
            offsets_t.append(tg); offsets_p.append(pg)
        metrics = full_metrics(pd.concat(offsets_t, ignore_index=True), pd.concat(offsets_p, ignore_index=True))
        for name in values: values[name].append(metrics[name])
    point = full_metrics(truth, predicted)
    return pd.DataFrame([{"metric": name, "estimate": point[name], "ci_lower_95": float(np.quantile(series, 0.025)), "ci_upper_95": float(np.quantile(series, 0.975)), "resamples": resamples, "cluster_unit": "patient_id", "seed": seed} for name, series in values.items()])


def categorise_error(key: tuple[str, str, str], kind: str, state_lookup: dict[tuple[str, str, str], dict[str, Any]]) -> tuple[str, str]:
    field = key[2]
    state = state_lookup.get(key, {}).get("context_state")
    if kind == "false_positive":
        if state in {"unknown", "contradictory"}:
            return "ground_truth_incomplete", "Source data are missing/contradictory but the sampled missing plan has no equivalent label."
        return "true_agent_error", "The detector emitted a label not supported by benchmark truth."
    if field in {"medication_history", "medication_supplement_context"}:
        return "scenario_rule_error", "Generator plan label is not directly manifested in a corresponding source field."
    if state == "present":
        return "scenario_rule_error", "Truth label is present although the schema-aligned source appears complete."
    if field.startswith("longitudinal_"):
        return "required_context_missed", "Incomplete longitudinal context was not emitted."
    return "true_agent_error", "Benchmark truth label was missed by the revised detector."


def build_error_analysis(truth: pd.DataFrame, predicted: pd.DataFrame, states: pd.DataFrame) -> pd.DataFrame:
    truth_keys, pred_keys = keys(truth), keys(predicted)
    state_lookup = {
        (str(row.patient_id), slug(row.scenario_type), canonical_field(row.missing_field)): row._asdict()
        for row in states.itertuples(index=False)
    }
    rows = []
    for kind, error_keys in (("false_positive", pred_keys - truth_keys), ("false_negative", truth_keys - pred_keys)):
        for key in sorted(error_keys):
            category, rationale = categorise_error(key, kind, state_lookup)
            state = state_lookup.get(key, {})
            rows.append({
                "patient_id": key[0], "scenario": key[1],
                "predicted_field": key[2] if kind == "false_positive" else "",
                "truth_field": key[2] if kind == "false_negative" else "",
                "relevant_source_rows": state.get("source_evidence_json", "{}"),
                "rule_triggered": state.get("rule_triggered", "not_triggered"),
                "error_category": category, "proposed_fix": rationale,
                "error_type": kind,
            })
    return pd.DataFrame(rows)


def annotation_template(experiment: Path, states: pd.DataFrame) -> pd.DataFrame:
    patients = pd.read_csv(experiment / "cohorts/held_out_test/patients.csv")
    sample = patients.sort_values("patient_id").groupby("scenario_type", group_keys=False).head(10)
    sample_ids = set(sample["patient_id"].astype(str))
    rows = states[states["patient_id"].isin(sample_ids)].copy()
    rows = rows[["patient_id", "scenario_type", "missing_field", "obligation", "context_state", "source_evidence_json"]]
    rows = rows.rename(columns={"context_state": "proposed_context_state", "source_evidence_json": "relevant_patient_context"})
    rows["reason"] = ""
    rows["reviewer_decision"] = ""
    rows["reviewer_confidence"] = ""
    rows["second_reviewer_decision"] = ""
    rows["second_reviewer_confidence"] = ""
    rows["adjudicated_decision"] = ""
    rows["blinding_note"] = "Detector identity withheld; human fields intentionally blank"
    return rows


def test(experiment: Path) -> None:
    if (experiment / "missing_context_semantic_metrics.csv").exists():
        raise FileExistsError("Held-out missing-context evaluation already exists")
    config = json.loads(FROZEN_CONFIG.read_text(encoding="utf-8"))
    if config["canonical_mapping_version"] != CANONICAL_MAPPING_VERSION:
        raise ValueError("Runtime canonical mapping differs from frozen config")
    result = evaluate_cohort(experiment, "held_out_test")
    test_record = metric_record("held_out_test", VERSION, "held_out_test", result["revised_metrics"])
    strict_path = experiment / "missing_context_strict_metrics.csv"
    strict = pd.read_csv(strict_path)
    strict = pd.concat([strict, pd.DataFrame([test_record])], ignore_index=True)
    strict.to_csv(strict_path, index=False)
    semantic = pd.DataFrame([{**test_record, "status": "preapproved_exact_mapping_not_human_adjudicated", "mapping_version": CANONICAL_MAPPING_VERSION, "human_adjudication_complete": False}])
    semantic.to_csv(experiment / "missing_context_semantic_metrics.csv", index=False)

    legacy_path = experiment / "missing_context_legacy_metrics.csv"
    legacy = pd.read_csv(legacy_path)
    legacy = pd.concat([legacy, pd.DataFrame([metric_record("held_out_test", "legacy", "held_out_baseline", result["legacy_metrics"])])], ignore_index=True)
    legacy.to_csv(legacy_path, index=False)

    fields = field_metrics(result["truth"], result["revised"]); fields["cohort"] = "held_out_test"
    fields.to_csv(experiment / "missing_context_per_field_metrics.csv", index=False)
    scenario_rows = []
    for scenario in sorted(result["truth"]["scenario_type"].unique()):
        truth_group = result["truth"][result["truth"]["scenario_type"].eq(scenario)]
        pred_group = result["revised"][result["revised"]["scenario_type"].eq(scenario)]
        scenario_rows.append({"scenario_type": scenario, **full_metrics(truth_group, pred_group)})
    pd.DataFrame(scenario_rows).to_csv(experiment / "missing_context_per_scenario_metrics.csv", index=False)
    pd.DataFrame([{"truth_state": "not_available", "predicted_state": "not_evaluated", "count": None, "status": "pending_independent_context_state_labels", "reason": "ground_truth_missing_data.csv labels fields but not required/recommended/optional/present/unknown/contradictory/not_applicable states"}]).to_csv(experiment / "missing_context_confusion_matrix.csv", index=False)
    errors = build_error_analysis(result["truth"], result["revised"], result["states"])
    errors.to_csv(experiment / "missing_context_error_analysis.csv", index=False)
    annotation_template(experiment, result["states"]).to_csv(experiment / "missing_context_annotation_template.csv", index=False)
    bootstrap(result["truth"], result["revised"], 2000, 20260902).to_csv(experiment / "missing_context_bootstrap_intervals.csv", index=False)
    print(pd.DataFrame([test_record]).to_string(index=False))
    print(errors["error_category"].value_counts().to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["develop", "validate", "test"])
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT)
    args = parser.parse_args()
    experiment = args.experiment_dir.resolve()
    {"develop": develop, "validate": validate, "test": test}[args.stage](experiment)


if __name__ == "__main__":
    main()
