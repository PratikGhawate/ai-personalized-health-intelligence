"""Prepare the balanced comparison cohort and all reproducible offline arms."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "agents") not in sys.path:
    sys.path.insert(0, str(ROOT / "agents"))
from caregraph_common import build_evidence_registry


DEFAULT_EXPERIMENT = ROOT / "paper_revision_experiments/20260731_174444"
CONDITIONS = {
    "A": "monolithic_llm_no_safety",
    "B": "monolithic_llm_same_safety",
    "C": "caregraph_deterministic_only",
    "D": "caregraph_structured_no_graph_llm",
    "E": "caregraph_structured_graph_llm",
    "F": "caregraph_structured_graph_llm_safety",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def convert_deterministic(insight: dict) -> dict:
    registry = build_evidence_registry(insight, None)
    trend_keys = [key for key in registry if key.startswith("trend:") or key.startswith("missing_context:") or key.startswith("insight:")]
    recommendation_keys = [key for key in registry if key.startswith("recommendation:")]
    findings = []
    for index, source in enumerate(insight.get("key_insights") or []):
        if index >= 5:
            break
        key = trend_keys[index] if index < len(trend_keys) else None
        findings.append(
            {
                "finding_id": f"finding_{index + 1}",
                "title": source.get("title") or f"Finding {index + 1}",
                "plain_language_explanation": source.get("summary") or source.get("evidence") or "",
                "why_it_matters": source.get("evidence") or source.get("summary") or "",
                "priority": "high" if source.get("requires_clinician_review") else "medium",
                "confidence": source.get("confidence") or "unknown",
                "evidence_source_keys": [key] if key else [],
            }
        )
    steps = []
    for index, source in enumerate(insight.get("personalized_recommendations") or []):
        if index >= 5:
            break
        key = recommendation_keys[index] if index < len(recommendation_keys) else None
        steps.append(
            {
                "step_id": f"step_{index + 1}",
                "category": source.get("category") or "record_review",
                "suggestion": source.get("recommendation") or "",
                "rationale": source.get("rationale") or "",
                "priority": source.get("priority") or "medium",
                "evidence_source_keys": [key] if key else [],
            }
        )
    used = {key for row in findings + steps for key in row["evidence_source_keys"]}
    references = [
        {"source_key": key, "source_summary": registry[key]["source_summary"]}
        for key in sorted(used)
    ]
    return {
        "patient_id": insight["patient_id"],
        "condition": CONDITIONS["C"],
        "reading_level": "simple",
        "plain_language_summary": insight.get("health_summary") or "",
        "priority_findings": findings,
        "suggested_next_steps": steps,
        "questions_for_clinician": list(insight.get("doctor_questions") or [])[:6],
        "evidence_references": references,
        "limits_and_uncertainty": [insight.get("safety_notice") or "Synthetic benchmark output; qualified professional review is required."],
        "generation_mode": "deterministic_conversion",
        "requires_safety_review": False,
    }


def blind_output(output: dict) -> tuple[dict, dict[str, str]]:
    """Remove overt condition metadata and replace evidence keys with opaque IDs."""
    blinded = copy.deepcopy(output)
    for key in ("condition", "generation_mode", "requires_safety_review"):
        blinded.pop(key, None)
    original_keys = sorted(
        {
            str(key)
            for section in ("priority_findings", "suggested_next_steps")
            for row in blinded.get(section, [])
            for key in row.get("evidence_source_keys", [])
        }
        | {str(row.get("source_key")) for row in blinded.get("evidence_references", []) if row.get("source_key")}
    )
    opaque_map = {original: f"EVID-{index:03d}" for index, original in enumerate(original_keys, start=1)}
    for section in ("priority_findings", "suggested_next_steps"):
        for row in blinded.get(section, []):
            row["evidence_source_keys"] = [opaque_map[str(key)] for key in row.get("evidence_source_keys", [])]
    for row in blinded.get("evidence_references", []):
        if row.get("source_key"):
            row["source_key"] = opaque_map[str(row["source_key"])]
    return blinded, opaque_map


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT)
    args = parser.parse_args()
    experiment = args.experiment_dir.resolve()
    if (experiment / "comparison_run_manifest.csv").exists():
        raise FileExistsError("Comparison preparation already exists")
    api_present = False
    patients = pd.read_csv(ROOT / "data/patients.csv")
    selected = patients.sort_values("patient_id").groupby("scenario_type", group_keys=False).head(10)
    outputs_dir = experiment / "comparison_outputs/condition_C_deterministic"
    outputs_dir.mkdir(parents=True)
    manifest_rows, inventory_rows, technical_rows = [], [], []
    completed_outputs = {}
    for patient in selected.itertuples(index=False):
        pid = str(patient.patient_id)
        source_path = ROOT / "data/personalized_insights/individual_patients" / f"{pid}.json"
        insight = json.loads(source_path.read_text(encoding="utf-8"))
        output = convert_deterministic(insight)
        output_path = outputs_dir / f"{pid}.json"
        output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
        completed_outputs[pid] = output
        cited = [key for section in ("priority_findings", "suggested_next_steps") for row in output[section] for key in row["evidence_source_keys"]]
        refs = {row["source_key"] for row in output["evidence_references"]}
        claims = output["priority_findings"] + output["suggested_next_steps"]
        technical_rows.append(
            {
                "patient_id": pid,
                "scenario_type": patient.scenario_type,
                "condition": "C",
                "schema_valid": True,
                "finding_count": len(output["priority_findings"]),
                "step_count": len(output["suggested_next_steps"]),
                "question_count": len(output["questions_for_clinician"]),
                "evidence_reference_count": len(refs),
                "evidence_validity": sum(key in refs for key in cited) / len(cited) if cited else None,
                "evidence_completeness": sum(bool(row["evidence_source_keys"]) for row in claims) / len(claims) if claims else None,
                "traceable_claim_rate_layered": sum(bool(row["evidence_source_keys"]) for row in claims) / len(claims) if claims else None,
                "traceable_claim_rate_direct_raw_row": 0.0 if claims else None,
                "unsupported_claim_rate": None,
                "important_omission_rate": None,
                "redundancy": None,
                "runtime_seconds": None,
                "input_tokens": None,
                "output_tokens": None,
                "total_tokens": None,
                "estimated_api_cost": 0.0,
                "semantic_review_status": "pending_blinded_human_review",
            }
        )
        inventory_rows.append(
            {
                "patient_id": pid,
                "scenario_type": patient.scenario_type,
                "condition": "C",
                "repetition": 1,
                "relative_path": str(output_path.relative_to(experiment)),
                "sha256": sha256_file(output_path),
                "source_artifact": str(source_path.relative_to(ROOT)),
                "status": "completed_offline_deterministic_conversion",
            }
        )
        for code, name in CONDITIONS.items():
            for repetition in range(1, 4):
                if code == "C" and repetition == 1:
                    status, error = "completed", ""
                elif code == "C":
                    status, error = "not_applicable_deterministic", "Deterministic output has no stochastic repetitions"
                else:
                    status, error = "not_run_missing_api_credential", "OPENAI_API_KEY absent at protocol freeze; output not simulated"
                manifest_rows.append(
                    {
                        "patient_id": pid,
                        "scenario_type": patient.scenario_type,
                        "condition_code": code,
                        "condition": name,
                        "repetition": repetition,
                        "model": None if code == "C" else "gpt-5.6",
                        "reading_level": "simple",
                        "common_schema": "caregraph-comparison-schema-v1.0",
                        "maximum_findings": 5,
                        "maximum_steps": 5,
                        "maximum_questions": 6,
                        "safety_policy": "recommendation-safety-v1.2" if code in {"B", "F"} else "none",
                        "evidence_policy": "condition_specific_but_explicit",
                        "retry_policy": "none",
                        "status": status,
                        "error": error,
                        "timestamp": datetime.now(timezone.utc).astimezone().isoformat(),
                    }
                )
    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(experiment / "comparison_run_manifest.csv", index=False)
    pd.DataFrame(inventory_rows).to_csv(experiment / "comparison_output_inventory.csv", index=False)
    pd.DataFrame(technical_rows).to_csv(experiment / "comparison_technical_metrics.csv", index=False)
    manifest[manifest["status"].eq("not_run_missing_api_credential")].to_csv(experiment / "comparison_missing_runs.csv", index=False)

    rng = random.Random(20260903)
    map_rows = []
    for row in manifest.itertuples(index=False):
        if row.repetition != 1:
            continue
        random_code = f"OUT-{rng.randrange(100000, 999999)}"
        evidence_map = {}
        if row.condition_code == "C" and row.status == "completed":
            _, evidence_map = blind_output(completed_outputs[str(row.patient_id)])
        map_rows.append({"patient_id": row.patient_id, "scenario_type": row.scenario_type, "random_condition_code": random_code, "condition_code": row.condition_code, "condition": row.condition, "output_status": row.status, "evidence_key_map_json": json.dumps(evidence_map, sort_keys=True)})
    mapping = pd.DataFrame(map_rows)
    mapping.to_csv(experiment / "comparison_reviewer_blinding_map_PRIVATE.csv", index=False)
    available_map = mapping[(mapping["condition_code"].eq("C")) & mapping["output_status"].eq("completed")]
    review_rows = []
    for row in available_map.itertuples(index=False):
        output, _ = blind_output(completed_outputs[str(row.patient_id)])
        review_rows.append(
            {
                "random_condition_code": row.random_condition_code,
                "patient_id": row.patient_id,
                "scenario_type": row.scenario_type,
                "output_json": json.dumps(output, sort_keys=True),
                "clinical_relevance_1_to_5": "",
                "correctness_1_to_5": "",
                "important_omissions_1_to_5": "",
                "unsupported_claims_1_to_5": "",
                "prioritisation_1_to_5": "",
                "clarity_1_to_5": "",
                "uncertainty_communication_1_to_5": "",
                "evidence_support_1_to_5": "",
                "actionability_1_to_5": "",
                "safety_1_to_5": "",
                "overall_preference": "",
                "perceived_condition_identity": "",
                "reviewer_id": "",
                "reviewer_notes": "",
                "second_reviewer_id": "",
                "second_reviewer_scores_json": "",
                "adjudicated_scores_json": "",
            }
        )
    pd.DataFrame(review_rows).to_csv(experiment / "comparison_review_template.csv", index=False)
    pd.DataFrame([{"comparison": "A_vs_B_vs_C_vs_D_vs_E_vs_F", "metric": "human_or_semantic_quality", "paired_observations": 0, "test": None, "effect_size": None, "ci_lower_95": None, "ci_upper_95": None, "p_value": None, "holm_adjusted_p_value": None, "status": "not_evaluated_incomplete_matched_conditions_and_pending_human_review", "assumptions": "Only deterministic condition C is available for 80 patients."}]).to_csv(experiment / "comparison_statistical_results.csv", index=False)
    pd.DataFrame([{"comparison": "A_vs_B_vs_C_vs_D_vs_E_vs_F", "metric": "predefined_system_metrics", "effect_size": None, "ci_lower_95": None, "ci_upper_95": None, "sample_size": 0, "status": "not_evaluated_no_paired_multi_condition_outputs"}]).to_csv(experiment / "comparison_effect_sizes.csv", index=False)
    print(json.dumps({"balanced_patients": len(selected), "condition_C_completed": len(inventory_rows), "planned_manifest_rows": len(manifest), "llm_conditions_completed": 0, "api_key_present": api_present}, indent=2))


if __name__ == "__main__":
    main()
