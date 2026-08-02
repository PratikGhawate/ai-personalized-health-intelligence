"""Correct the pre-release comparison blinding package without changing outputs."""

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

from evaluation.run_comparison_preparation import blind_output


DEFAULT_EXPERIMENT = ROOT / "paper_revision_experiments/20260731_174444"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT)
    args = parser.parse_args()
    experiment = args.experiment_dir.resolve()
    failed = experiment / "failed_attempts/comparison_blinding_attempt1"
    failed.mkdir(parents=True, exist_ok=True)
    for name in ("comparison_review_template.csv", "comparison_reviewer_blinding_map_PRIVATE.csv"):
        source, destination = experiment / name, failed / name
        if not destination.exists():
            shutil.copy2(source, destination)

    mapping = pd.read_csv(experiment / "comparison_reviewer_blinding_map_PRIVATE.csv")
    evidence_maps: list[str] = []
    review_rows = []
    for row in mapping.itertuples(index=False):
        evidence_map = {}
        if row.condition_code == "C" and row.output_status == "completed":
            output_path = experiment / "comparison_outputs/condition_C_deterministic" / f"{row.patient_id}.json"
            output = json.loads(output_path.read_text(encoding="utf-8"))
            blinded, evidence_map = blind_output(output)
            review_rows.append(
                {
                    "random_condition_code": row.random_condition_code,
                    "patient_id": row.patient_id,
                    "scenario_type": row.scenario_type,
                    "output_json": json.dumps(blinded, sort_keys=True),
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
        evidence_maps.append(json.dumps(evidence_map, sort_keys=True))
    mapping["evidence_key_map_json"] = evidence_maps
    mapping.to_csv(experiment / "comparison_reviewer_blinding_map_PRIVATE.csv", index=False)
    pd.DataFrame(review_rows).to_csv(experiment / "comparison_review_template.csv", index=False)
    print(json.dumps({"review_rows": len(review_rows), "overt_metadata_removed": ["condition", "generation_mode", "requires_safety_review"], "evidence_keys_opaque": True, "human_columns_blank": True}, indent=2))


if __name__ == "__main__":
    main()
