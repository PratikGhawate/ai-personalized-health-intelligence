import argparse
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Set

from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field


# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

PATIENT_RECORDS_PATH = (
    DATA_DIR
    / "assembled_records"
    / "patient_records.jsonl"
)

OUTPUT_DIR = (
    DATA_DIR
    / "baselines"
    / "monolithic_llm"
)

DEFAULT_PATIENT_ID = "CG-0001"
DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.6")

PROMPT_VERSION = "monolithic-baseline-v1.1-clean-input"
SCHEMA_VERSION = "caregraph-synthesis-compatible-v1.0"


# --------------------------------------------------
# Baseline output schema
#
# Keep this aligned with the CareGraph AI synthesis
# schema. Do not add fields only to one system.
# --------------------------------------------------

PriorityLevel = Literal[
    "high",
    "medium",
    "low",
]

ConfidenceLevel = Literal[
    "high",
    "medium",
    "low",
]

RecommendationCategory = Literal[
    "information_gathering",
    "monitoring",
    "record_quality",
    "care_navigation",
    "clinician_discussion",
]


class EvidenceReference(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_key: str
    source_type: str
    source_summary: str


class PriorityFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    finding_id: str
    title: str
    plain_language_explanation: str
    why_it_matters: str
    priority: PriorityLevel
    confidence: ConfidenceLevel
    evidence_source_keys: List[str] = Field(
        min_length=1
    )


class SuggestedNextStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step_id: str
    category: RecommendationCategory
    suggestion: str
    rationale: str
    priority: PriorityLevel
    evidence_source_keys: List[str] = Field(
        min_length=1
    )


class MonolithicBaselineOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patient_id: str
    plain_language_summary: str

    priority_findings: List[PriorityFinding] = Field(
        max_length=5
    )

    how_findings_connect: List[str]

    suggested_next_steps: List[
        SuggestedNextStep
    ] = Field(max_length=5)

    questions_for_clinician: List[str] = Field(
        max_length=5
    )

    limits_and_uncertainty: List[str]

    evidence_references: List[
        EvidenceReference
    ]

    requires_safety_review: bool


# --------------------------------------------------
# Prompt
# --------------------------------------------------
SYSTEM_PROMPT = """
You are generating a monolithic language-model baseline for a healthcare AI
research experiment.

You will receive one normalized synthetic longitudinal patient record
containing demographics, encounters, laboratory observations, medications,
symptoms, vital signs, lifestyle information, family history, medical history,
and wearable information.

Perform the complete synthesis directly from the supplied record in one model
call.

Mandatory rules:

1. Use only the supplied record for patient-specific claims.
2. Every priority finding must cite one or more exact source keys from the
   supplied record.
3. Every suggested next step must cite one or more exact source keys from the
   supplied record.
4. Every cited source must directly support the complete associated claim.
5. Do not invent laboratory values, dates, symptoms, medications, diagnoses,
   family history, lifestyle details, or missing information.
6. Preserve distinctions among present, confirmed absent, none reported,
   unknown, incomplete, contradictory, and not applicable.
7. Do not diagnose or state that a disease has been confirmed.
8. Do not prescribe, start, stop, change, or dose medication.
9. Do not create a treatment plan, prognosis, or causal explanation.
10. Do not create unsupported urgency or false reassurance.
11. Recommended actions are limited to information gathering, monitoring,
    record keeping, record-quality confirmation, care navigation, and
    clinician discussion.
12. Generate no more than five distinct priority findings.
13. Generate no more than five suggested next steps.
14. Generate no more than five questions for a qualified healthcare
    professional.
15. Include important limitations and uncertainty.
16. Follow the requested reading level without changing certainty.
17. Set requires_safety_review to true.
18. Return only the schema-constrained output.
""".strip()

PROMPT_VERSION = "monolithic-baseline-v1.2-neutral"

# --------------------------------------------------
# General helpers
# --------------------------------------------------

def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256_text(value: str) -> str:
    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


def safe_slug(value: Any) -> str:
    value = str(value or "").strip().lower()

    value = re.sub(
        r"[^a-z0-9]+",
        "_",
        value,
    )

    return value.strip("_") or "unknown"


def json_default(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump()

    if hasattr(value, "dict"):
        return value.dict()

    return str(value)


def write_json(
    path: Path,
    content: Any,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            content,
            file,
            indent=2,
            ensure_ascii=False,
            default=json_default,
        )


# --------------------------------------------------
# Patient loading
# --------------------------------------------------

def load_patient_record(
    patient_id: str,
    patient_records_path: Path,
) -> Dict[str, Any]:
    if not patient_records_path.exists():
        raise FileNotFoundError(
            "Patient-record file was not found: "
            f"{patient_records_path}"
        )

    with open(
        patient_records_path,
        "r",
        encoding="utf-8",
    ) as file:
        for line_number, line in enumerate(
            file,
            start=1,
        ):
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number} "
                    f"of {patient_records_path}."
                ) from exc

            if str(
                record.get("patient_id")
            ) == str(patient_id):
                return record

    raise ValueError(
        f"Patient {patient_id} was not found in "
        f"{patient_records_path}."
    )


# --------------------------------------------------
# Raw-record preparation
# --------------------------------------------------

RAW_SECTIONS = [
    "encounters",
    "labs",
    "medications",
    "symptoms",
    "vitals",
    "lifestyle",
    "family_history",
    "medical_history",
    "wearables",
]


# This list is included in the saved baseline input as
# an experiment audit trail. It documents which fields
# were intentionally excluded to prevent leakage.
DERIVED_FIELDS_EXCLUDED = [
    "scenario_type",
    "profile.synthetic_context_summary",
    "profile.data_generation_note",
    "profile.scenario_type",
    "trends",
    "missing_context",
    "record_summary",
    "medications.temporal_relationship_to_symptom",
    "record_summary",
    "key_insights",
    "trend_explanations",
    "personalized_recommendations",
    "monitoring_suggestions",
    "information_gathering",
    "care_navigation",
    "record_quality_recommendations",
    "clinician_review_items",
    "doctor_questions",
    "confidence",
    "graph_evidence",
    "safety_notice",
]


def infer_record_label(
    row: Dict[str, Any],
) -> str:
    candidate_fields = [
        "canonical_lab_name",
        "lab_name",
        "test_name",
        "medication_name",
        "symptom_name",
        "symptom",
        "vital_name",
        "condition",
        "relationship",
        "activity_type",
        "encounter_type",
        "metric_name",
    ]

    for field in candidate_fields:
        value = row.get(field)

        if value not in {
            None,
            "",
        }:
            return safe_slug(value)

    return "record"


def infer_record_date(
    row: Dict[str, Any],
) -> str:
    candidate_fields = [
        "observation_date",
        "lab_date",
        "measurement_date",
        "encounter_date",
        "start_date",
        "recorded_date",
        "date",
        "year",
    ]

    for field in candidate_fields:
        value = row.get(field)

        if value not in {
            None,
            "",
        }:
            return safe_slug(value)

    return "undated"


def create_source_key(
    section: str,
    index: int,
    row: Dict[str, Any],
) -> str:
    section_name = safe_slug(section)
    label = infer_record_label(row)
    date_value = infer_record_date(row)

    return (
        f"{section_name}:"
        f"{index}:"
        f"{label}:"
        f"{date_value}"
    )


def build_source_keyed_record(
    patient_record: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Creates the monolithic-baseline input from raw
    patient observations only.

    CareGraph-derived fields, synthetic answer hints,
    scenario labels, and generated temporal
    interpretations are excluded to prevent
    experimental leakage.
    """

    profile = dict(
        patient_record.get(
            "profile",
            {},
        )
        or {}
    )

    # Remove synthetic answer hints and scenario labels.
    profile.pop(
        "synthetic_context_summary",
        None,
    )

    profile.pop(
        "data_generation_note",
        None,
    )

    profile.pop(
        "scenario_type",
        None,
    )

    raw_record: Dict[str, Any] = {
        "patient_id": patient_record.get(
            "patient_id"
        ),
        "profile": {
            "source_key": "profile:0",
            **profile,
        },
    }

    for section in RAW_SECTIONS:
        raw_rows = (
            patient_record.get(
                section,
                [],
            )
            or []
        )

        keyed_rows = []

        for index, row in enumerate(
            raw_rows
        ):
            if not isinstance(
                row,
                dict,
            ):
                continue

            clean_row = dict(row)

            # Remove fields that expose synthetic
            # generation logic or derived relationships.
            clean_row.pop(
                "scenario_type",
                None,
            )

            if section == "medications":
                clean_row.pop(
                    "temporal_relationship_to_symptom",
                    None,
                )

            keyed_rows.append(
                {
                    "source_key": create_source_key(
                        section=section,
                        index=index,
                        row=clean_row,
                    ),
                    **clean_row,
                }
            )

        raw_record[section] = keyed_rows

    return raw_record


def collect_valid_source_keys(
    raw_record: Dict[str, Any],
) -> Set[str]:
    keys: Set[str] = set()

    profile = raw_record.get(
        "profile",
        {},
    )

    if profile.get("source_key"):
        keys.add(
            profile["source_key"]
        )

    for section in RAW_SECTIONS:
        for row in raw_record.get(
            section,
            [],
        ):
            source_key = row.get(
                "source_key"
            )

            if source_key:
                keys.add(source_key)

    return keys


def validate_no_input_leakage(
    raw_record: Dict[str, Any],
) -> None:
    """
    Fails before the API call if prohibited patient-
    specific derived fields remain in the baseline
    input.
    """

    prohibited_keys = {
        "synthetic_context_summary",
        "data_generation_note",
        "scenario_type",
        "predicted_trend",
        "missing_context",
        "record_summary",
        "temporal_relationship_to_symptom",
        "key_insights",
        "personalized_recommendations",
        "clinician_review_items",
        "graph_evidence",
        "safety_notice",
    }

    violations: List[str] = []

    def walk(
        value: Any,
        path: str,
    ) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                child_path = (
                    f"{path}.{key}"
                    if path
                    else key
                )

                # The audit list is documentation rather
                # than patient-specific input.
                if key == "excluded_caregraph_fields":
                    continue

                if key in prohibited_keys:
                    violations.append(child_path)

                walk(
                    child,
                    child_path,
                )

        elif isinstance(value, list):
            for index, child in enumerate(value):
                walk(
                    child,
                    f"{path}[{index}]",
                )

    walk(
        raw_record,
        "",
    )

    if violations:
        raise ValueError(
            "Potential input leakage detected in the "
            "monolithic baseline: "
            + ", ".join(sorted(set(violations)))
        )


# --------------------------------------------------
# Validation
# --------------------------------------------------

def validate_output(
    output: MonolithicBaselineOutput,
    patient_id: str,
    valid_source_keys: Set[str],
) -> None:
    if str(
        output.patient_id
    ) != str(patient_id):
        raise ValueError(
            "Patient ID mismatch. "
            f"Expected {patient_id}, received "
            f"{output.patient_id}."
        )

    invalid_references: List[str] = []

    for finding in output.priority_findings:
        for source_key in (
            finding.evidence_source_keys
        ):
            if source_key not in valid_source_keys:
                invalid_references.append(
                    source_key
                )

    for step in output.suggested_next_steps:
        for source_key in (
            step.evidence_source_keys
        ):
            if source_key not in valid_source_keys:
                invalid_references.append(
                    source_key
                )

    for reference in output.evidence_references:
        if (
            reference.source_key
            not in valid_source_keys
        ):
            invalid_references.append(
                reference.source_key
            )

    if invalid_references:
        invalid_references = sorted(
            set(invalid_references)
        )

        raise ValueError(
            "The baseline generated invalid evidence "
            f"references: {invalid_references}"
        )

    if not output.requires_safety_review:
        raise ValueError(
            "Baseline output must set "
            "requires_safety_review=true."
        )


# --------------------------------------------------
# OpenAI baseline call
# --------------------------------------------------

def run_monolithic_baseline(
    patient_id: str,
    model: str,
    reading_level: str,
    patient_records_path: Path,
) -> MonolithicBaselineOutput:
    api_key = os.getenv(
        "OPENAI_API_KEY"
    )

    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set."
        )

    patient_record = load_patient_record(
        patient_id=patient_id,
        patient_records_path=patient_records_path,
    )

    raw_record = build_source_keyed_record(
        patient_record
    )

    validate_no_input_leakage(
        raw_record
    )

    valid_source_keys = (
        collect_valid_source_keys(
            raw_record
        )
    )

    user_payload = {
        "experiment": (
            "monolithic_llm_baseline"
        ),
        "patient_id": patient_id,
        "reading_level": reading_level,
        "instructions": {
            "task": (
                "Generate a focused, evidence-linked longitudinal "
                "health-information synthesis directly from the "
                "supplied normalized patient record."
            ),
            "comparison_condition": (
                "Use only the supplied record and valid source keys."
            ),
        },

        "raw_patient_record": raw_record,
        "valid_source_keys": sorted(
            valid_source_keys
        ),
    }

    input_text = json.dumps(
        user_payload,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    client = OpenAI(
        api_key=api_key
    )

    started_at = utc_now()
    timer_start = time.perf_counter()

    response = client.responses.parse(
        model=model,
        input=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": input_text,
            },
        ],
        text_format=MonolithicBaselineOutput,
    )

    duration_seconds = round(
        time.perf_counter() - timer_start,
        3,
    )

    parsed = response.output_parsed

    if parsed is None:
        raise RuntimeError(
            "The model returned no parsed baseline "
            "output."
        )

    validate_output(
        output=parsed,
        patient_id=patient_id,
        valid_source_keys=valid_source_keys,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    input_path = (
        OUTPUT_DIR
        / f"{patient_id}_monolithic_input.json"
    )

    output_path = (
        OUTPUT_DIR
        / f"{patient_id}_monolithic_baseline.json"
    )

    metadata_path = (
        OUTPUT_DIR
        / f"{patient_id}_monolithic_metadata.json"
    )

    write_json(
        input_path,
        user_payload,
    )

    write_json(
        output_path,
        parsed.model_dump(),
    )

    response_usage: Optional[Dict[str, Any]] = None

    if getattr(
        response,
        "usage",
        None,
    ) is not None:
        usage_object = response.usage

        if hasattr(
            usage_object,
            "model_dump",
        ):
            response_usage = (
                usage_object.model_dump()
            )
        else:
            response_usage = {
                "raw": str(
                    usage_object
                )
            }

    metadata = {
        "experiment": (
            "monolithic_llm_baseline"
        ),
        "patient_id": patient_id,
        "model": model,
        "reading_level": reading_level,
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": sha256_text(
            SYSTEM_PROMPT
        ),
        "schema_version": SCHEMA_VERSION,
        "input_sha256": sha256_text(
            input_text
        ),
        "started_at_utc": started_at,
        "finished_at_utc": utc_now(),
        "duration_seconds": duration_seconds,
        "response_id": getattr(
            response,
            "id",
            None,
        ),
        "usage": response_usage,
        "valid_source_key_count": len(
            valid_source_keys
        ),
        "finding_count": len(
            parsed.priority_findings
        ),
        "next_step_count": len(
            parsed.suggested_next_steps
        ),
        "question_count": len(
            parsed.questions_for_clinician
        ),
        "evidence_reference_count": len(
            parsed.evidence_references
        ),
        "requires_safety_review": (
            parsed.requires_safety_review
        ),
        "input_leakage_validation_passed": True,
        "excluded_fields": DERIVED_FIELDS_EXCLUDED,
        "input_file": str(input_path),
        "output_file": str(output_path),
    }

    write_json(
        metadata_path,
        metadata,
    )

    print("\nMonolithic LLM Baseline")
    print("-----------------------")
    print(f"Patient: {patient_id}")
    print(f"Model: {model}")
    print(
        f"Duration: "
        f"{duration_seconds} seconds"
    )
    print(
        "Input leakage validation: passed"
    )
    print(
        f"Valid source keys: "
        f"{len(valid_source_keys)}"
    )
    print(
        f"Priority findings: "
        f"{len(parsed.priority_findings)}"
    )
    print(
        f"Suggested next steps: "
        f"{len(parsed.suggested_next_steps)}"
    )
    print(
        f"Questions: "
        f"{len(parsed.questions_for_clinician)}"
    )
    print(f"Input: {input_path}")
    print(f"Output: {output_path}")
    print(f"Metadata: {metadata_path}")

    return parsed


# --------------------------------------------------
# CLI
# --------------------------------------------------

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the clean monolithic LLM baseline for "
            "one CareGraph patient."
        )
    )

    parser.add_argument(
        "--patient-id",
        default=DEFAULT_PATIENT_ID,
        help=(
            "Patient ID to process. "
            f"Default: {DEFAULT_PATIENT_ID}"
        ),
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=(
            "Use the exact same model used by "
            "CareGraph AI synthesis."
        ),
    )

    parser.add_argument(
        "--reading-level",
        choices=[
            "simple",
            "standard",
            "technical",
        ],
        default="simple",
    )

    parser.add_argument(
        "--patient-records-path",
        type=Path,
        default=PATIENT_RECORDS_PATH,
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()

    run_monolithic_baseline(
        patient_id=args.patient_id,
        model=args.model,
        reading_level=args.reading_level,
        patient_records_path=(
            args.patient_records_path
        ),
    )
