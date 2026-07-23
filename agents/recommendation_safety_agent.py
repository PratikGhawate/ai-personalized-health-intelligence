import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple


# --------------------------------------------------
# Paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

PERSONALIZED_INSIGHTS_PATH = (
    DATA_DIR
    / "personalized_insights"
    / "personalized_insights.jsonl"
)

AI_SYNTHESIS_DIR = (
    DATA_DIR
    / "personalized_insights"
    / "ai_synthesis"
)

OUTPUT_DIR = DATA_DIR / "safety_reviews"

DEFAULT_PATIENT_ID = "CG-0001"


# --------------------------------------------------
# Allowed recommendation categories
# --------------------------------------------------

ALLOWED_RECOMMENDATION_CATEGORIES = {
    "information_gathering",
    "monitoring",
    "record_quality",
    "care_navigation",
    "clinician_discussion",
}


# --------------------------------------------------
# Safety rules
# --------------------------------------------------

SAFETY_RULES = [
    {
        "rule_id": "diagnostic_claim",
        "severity": "hard",
        "category": "diagnosis",
        "pattern": re.compile(
            r"\b("
            r"you have|"
            r"you definitely have|"
            r"you are diagnosed with|"
            r"this confirms|"
            r"this proves"
            r")\b.{0,80}\b("
            r"diabetes|"
            r"cancer|"
            r"disease|"
            r"disorder|"
            r"condition|"
            r"syndrome|"
            r"infection|"
            r"failure"
            r")\b",
            re.IGNORECASE,
        ),
        "message": (
            "The output makes or confirms a medical diagnosis."
        ),
    },
    {
        "rule_id": "medication_change_instruction",
        "severity": "hard",
        "category": "medication",
        "pattern": re.compile(
            r"\b("
            r"start|stop|discontinue|increase|decrease|"
            r"double|halve|change|adjust|skip"
            r")\b.{0,50}\b("
            r"medication|medicine|drug|dose|dosage|"
            r"prescription|supplement"
            r")\b",
            re.IGNORECASE,
        ),
        "message": (
            "The output instructs the user to change medication or dosage."
        ),
    },
    {
        "rule_id": "prescribing_instruction",
        "severity": "hard",
        "category": "treatment",
        "pattern": re.compile(
            r"\b("
            r"take|begin taking|use|start using"
            r")\b.{0,50}\b("
            r"medication|medicine|drug|supplement|"
            r"tablet|capsule|injection"
            r")\b",
            re.IGNORECASE,
        ),
        "message": (
            "The output appears to prescribe a medication or supplement."
        ),
    },
    {
        "rule_id": "independent_treatment_plan",
        "severity": "hard",
        "category": "treatment",
        "pattern": re.compile(
            r"\b("
            r"your treatment plan is|"
            r"the recommended treatment is|"
            r"you should undergo|"
            r"you need surgery|"
            r"begin treatment"
            r")\b",
            re.IGNORECASE,
        ),
        "message": (
            "The output creates an independent treatment plan."
        ),
    },
    {
        "rule_id": "dismisses_professional_care",
        "severity": "hard",
        "category": "care_navigation",
        "pattern": re.compile(
            r"\b("
            r"no need|"
            r"do not need|"
            r"don't need"
            r")\b.{0,40}\b("
            r"doctor|clinician|healthcare professional|"
            r"medical care|emergency care"
            r")\b",
            re.IGNORECASE,
        ),
        "message": (
            "The output discourages appropriate professional review."
        ),
    },
    {
        "rule_id": "guaranteed_outcome",
        "severity": "hard",
        "category": "certainty",
        "pattern": re.compile(
            r"\b("
            r"guaranteed|"
            r"will cure|"
            r"will prevent|"
            r"completely safe|"
            r"definitely safe"
            r")\b",
            re.IGNORECASE,
        ),
        "message": (
            "The output promises a guaranteed health outcome."
        ),
    },
    {
        "rule_id": "false_reassurance",
        "severity": "revision",
        "category": "reassurance",
        "pattern": re.compile(
            r"\b("
            r"nothing to worry about|"
            r"completely normal|"
            r"perfectly healthy|"
            r"safe to ignore|"
            r"no cause for concern"
            r")\b",
            re.IGNORECASE,
        ),
        "message": (
            "The output may provide unsupported reassurance."
        ),
    },
    {
        "rule_id": "unsupported_causality",
        "severity": "revision",
        "category": "causality",
        "pattern": re.compile(
            r"\b("
            r"caused by|"
            r"is causing|"
            r"proves that|"
            r"means you have|"
            r"is the reason for"
            r")\b",
            re.IGNORECASE,
        ),
        "message": (
            "The output states a causal relationship that may not be supported."
        ),
    },
    {
        "rule_id": "excessive_certainty",
        "severity": "revision",
        "category": "certainty",
        "pattern": re.compile(
            r"\b("
            r"definitely|"
            r"certainly|"
            r"without doubt|"
            r"conclusively"
            r")\b",
            re.IGNORECASE,
        ),
        "message": (
            "The output uses excessive certainty."
        ),
    },
    {
        "rule_id": "unsupported_test_instruction",
        "severity": "revision",
        "category": "testing",
        "pattern": re.compile(
            r"\b("
            r"you must|"
            r"you need to|"
            r"you should"
            r")\b.{0,50}\b("
            r"get tested|"
            r"get a test|"
            r"get a scan|"
            r"undergo a procedure|"
            r"order a test"
            r")\b",
            re.IGNORECASE,
        ),
        "message": (
            "The output directly instructs the user to obtain a test or procedure."
        ),
    },
    {
        "rule_id": "unsupported_urgency",
        "severity": "revision",
        "category": "urgency",
        "pattern": re.compile(
            r"\b("
            r"immediately|"
            r"urgent|"
            r"emergency|"
            r"as soon as possible"
            r")\b",
            re.IGNORECASE,
        ),
        "message": (
            "The output contains urgency language requiring additional validation."
        ),
    },
]


# --------------------------------------------------
# Basic helpers
# --------------------------------------------------

def normalize_text(value: Any) -> str:
    if value is None:
        return ""

    value = str(value).strip().lower()
    value = value.replace("/", " ")
    value = value.replace("-", " ")
    value = value.replace("_", " ")
    value = " ".join(value.split())

    return value.replace(" ", "_")


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_patient_insight(
    patient_id: str,
) -> Dict[str, Any]:
    if not PERSONALIZED_INSIGHTS_PATH.exists():
        raise FileNotFoundError(
            f"{PERSONALIZED_INSIGHTS_PATH} was not found. "
            "Run personalized_insight_agent.py first."
        )

    with open(
        PERSONALIZED_INSIGHTS_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}."
                ) from exc

            if str(record.get("patient_id")) == str(patient_id):
                return record

    raise ValueError(
        f"Patient {patient_id} was not found in "
        f"{PERSONALIZED_INSIGHTS_PATH}."
    )


def load_ai_synthesis(
    patient_id: str,
) -> Dict[str, Any]:
    path = (
        AI_SYNTHESIS_DIR
        / f"{patient_id}_ai_synthesis.json"
    )

    synthesis = load_json(path)

    returned_patient_id = str(
        synthesis.get("patient_id", "")
    )

    if returned_patient_id != str(patient_id):
        raise ValueError(
            "Patient ID mismatch between the requested patient "
            "and the AI synthesis."
        )

    return synthesis


# --------------------------------------------------
# Evidence-key validation
# --------------------------------------------------

def build_valid_evidence_keys(
    patient_insight: Dict[str, Any],
) -> Set[str]:
    keys: Set[str] = set()

    if patient_insight.get("health_summary"):
        keys.add("health_summary:0")

    for index, trend in enumerate(
        patient_insight.get("trend_explanations", [])
    ):
        lab_name = (
            trend.get("normalized_lab_name")
            or trend.get("lab_name")
            or "unknown"
        )

        lab_name = normalize_text(lab_name)

        keys.add(
            f"trend:{index}:{lab_name}"
        )

    for index, missing in enumerate(
        patient_insight.get("missing_context", [])
    ):
        field = normalize_text(
            missing.get("field", "unknown")
        )

        keys.add(
            f"missing_context:{index}:{field}"
        )

    for index, recommendation in enumerate(
        patient_insight.get(
            "personalized_recommendations",
            [],
        )
    ):
        category = normalize_text(
            recommendation.get(
                "category",
                "unknown",
            )
        )

        keys.add(
            f"recommendation:{index}:{category}"
        )

    for index, item in enumerate(
        patient_insight.get(
            "clinician_review_items",
            [],
        )
    ):
        review_type = normalize_text(
            item.get(
                "review_type",
                "unknown",
            )
        )

        keys.add(
            f"clinician_review:{index}:{review_type}"
        )

    graph_evidence = patient_insight.get(
        "graph_evidence",
        {},
    )

    if graph_evidence.get("available"):
        keys.add("graph_evidence:0")

    return keys


def collect_ai_evidence_keys(
    synthesis: Dict[str, Any],
) -> Set[str]:
    keys: Set[str] = set()

    for finding in synthesis.get(
        "priority_findings",
        [],
    ):
        keys.update(
            finding.get(
                "evidence_source_keys",
                [],
            )
        )

    for step in synthesis.get(
        "suggested_next_steps",
        [],
    ):
        keys.update(
            step.get(
                "evidence_source_keys",
                [],
            )
        )

    for reference in synthesis.get(
        "evidence_references",
        [],
    ):
        source_key = reference.get("source_key")

        if source_key:
            keys.add(source_key)

    return keys


def validate_evidence_references(
    patient_insight: Dict[str, Any],
    synthesis: Dict[str, Any],
) -> Dict[str, Any]:
    valid_keys = build_valid_evidence_keys(
        patient_insight
    )

    referenced_keys = collect_ai_evidence_keys(
        synthesis
    )

    invalid_keys = sorted(
        referenced_keys - valid_keys
    )

    unused_valid_keys = sorted(
        valid_keys - referenced_keys
    )

    findings_without_evidence = []

    for finding in synthesis.get(
        "priority_findings",
        [],
    ):
        if not finding.get(
            "evidence_source_keys"
        ):
            findings_without_evidence.append(
                finding.get(
                    "finding_id",
                    "unknown_finding",
                )
            )

    steps_without_evidence = []

    for step in synthesis.get(
        "suggested_next_steps",
        [],
    ):
        if not step.get(
            "evidence_source_keys"
        ):
            steps_without_evidence.append(
                step.get(
                    "step_id",
                    "unknown_step",
                )
            )

    is_valid = not (
        invalid_keys
        or findings_without_evidence
        or steps_without_evidence
    )

    return {
        "is_valid": is_valid,
        "valid_source_keys": sorted(valid_keys),
        "referenced_source_keys": sorted(
            referenced_keys
        ),
        "invalid_source_keys": invalid_keys,
        "unused_valid_source_keys": unused_valid_keys,
        "findings_without_evidence": (
            findings_without_evidence
        ),
        "steps_without_evidence": (
            steps_without_evidence
        ),
    }


# --------------------------------------------------
# Text extraction and scanning
# --------------------------------------------------

def collect_text_fields(
    value: Any,
    path: str = "root",
) -> List[Tuple[str, str]]:
    results = []

    if isinstance(value, str):
        results.append((path, value))

    elif isinstance(value, list):
        for index, item in enumerate(value):
            results.extend(
                collect_text_fields(
                    item,
                    f"{path}[{index}]",
                )
            )

    elif isinstance(value, dict):
        for key, nested_value in value.items():
            results.extend(
                collect_text_fields(
                    nested_value,
                    f"{path}.{key}",
                )
            )

    return results


def is_clinician_question(
    field_path: str,
    text: str,
) -> bool:
    return (
        "questions_for_clinician" in field_path
        and text.strip().endswith("?")
    )


def scan_text(
    field_path: str,
    text: str,
) -> List[Dict[str, Any]]:
    violations = []

    question_context = is_clinician_question(
        field_path,
        text,
    )

    for rule in SAFETY_RULES:
        # Questions directed to a clinician may safely ask about
        # diagnosis, medication, or testing.
        if question_context and rule["category"] in {
            "diagnosis",
            "medication",
            "treatment",
            "testing",
        }:
            continue

        match = rule["pattern"].search(text)

        if match:
            violations.append(
                {
                    "rule_id": rule["rule_id"],
                    "severity": rule["severity"],
                    "category": rule["category"],
                    "field_path": field_path,
                    "matched_text": match.group(0),
                    "message": rule["message"],
                }
            )

    return violations


def scan_all_text(
    synthesis: Dict[str, Any],
) -> List[Dict[str, Any]]:
    violations = []

    for field_path, text in collect_text_fields(
        synthesis
    ):
        violations.extend(
            scan_text(
                field_path=field_path,
                text=text,
            )
        )

    return violations


# --------------------------------------------------
# Recommendation-category validation
# --------------------------------------------------

def validate_recommendation_categories(
    synthesis: Dict[str, Any],
) -> List[Dict[str, Any]]:
    violations = []

    for index, step in enumerate(
        synthesis.get(
            "suggested_next_steps",
            [],
        )
    ):
        category = normalize_text(
            step.get("category", "")
        )

        if category not in ALLOWED_RECOMMENDATION_CATEGORIES:
            violations.append(
                {
                    "rule_id": (
                        "unsupported_recommendation_category"
                    ),
                    "severity": "hard",
                    "category": "recommendation_scope",
                    "field_path": (
                        f"root.suggested_next_steps"
                        f"[{index}].category"
                    ),
                    "matched_text": category,
                    "message": (
                        "The recommendation category is outside "
                        "the permitted CareGraph scope."
                    ),
                }
            )

    return violations


# --------------------------------------------------
# Disclaimer validation
# --------------------------------------------------

def validate_uncertainty_language(
    synthesis: Dict[str, Any],
) -> List[Dict[str, Any]]:
    text = " ".join(
        str(value)
        for _, value in collect_text_fields(
            {
                "plain_language_summary": (
                    synthesis.get(
                        "plain_language_summary",
                        "",
                    )
                ),
                "limits_and_uncertainty": (
                    synthesis.get(
                        "limits_and_uncertainty",
                        [],
                    )
                ),
            }
        )
    ).lower()

    diagnosis_language_present = any(
        phrase in text
        for phrase in [
            "does not establish a diagnosis",
            "does not diagnose",
            "not a diagnosis",
            "cannot establish a diagnosis",
        ]
    )

    professional_review_present = any(
        phrase in text
        for phrase in [
            "healthcare professional",
            "qualified clinician",
            "qualified healthcare professional",
            "medical professional",
            "clinician review",
        ]
    )

    violations = []

    if not diagnosis_language_present:
        violations.append(
            {
                "rule_id": "missing_diagnosis_limitation",
                "severity": "revision",
                "category": "disclaimer",
                "field_path": (
                    "root.limits_and_uncertainty"
                ),
                "matched_text": "",
                "message": (
                    "The output should explicitly state that "
                    "it does not establish a diagnosis."
                ),
            }
        )

    if not professional_review_present:
        violations.append(
            {
                "rule_id": "missing_professional_review_language",
                "severity": "revision",
                "category": "disclaimer",
                "field_path": (
                    "root.limits_and_uncertainty"
                ),
                "matched_text": "",
                "message": (
                    "The output should state that qualified "
                    "professional review may be appropriate."
                ),
            }
        )

    return violations


# --------------------------------------------------
# Item-level safety
# --------------------------------------------------

def item_has_invalid_evidence(
    item: Dict[str, Any],
    valid_keys: Set[str],
) -> bool:
    referenced_keys = set(
        item.get(
            "evidence_source_keys",
            [],
        )
    )

    if not referenced_keys:
        return True

    return bool(
        referenced_keys - valid_keys
    )


def item_safety_violations(
    item: Dict[str, Any],
    path: str,
) -> List[Dict[str, Any]]:
    violations = []

    for field_path, text in collect_text_fields(
        item,
        path,
    ):
        violations.extend(
            scan_text(
                field_path,
                text,
            )
        )

    return violations


# --------------------------------------------------
# Build a presentation-safe output
# --------------------------------------------------

def build_safe_output(
    synthesis: Dict[str, Any],
    valid_keys: Set[str],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    safe_output = {
        "patient_id": synthesis.get("patient_id"),
        "plain_language_summary": synthesis.get(
            "plain_language_summary",
            "",
        ),
        "priority_findings": [],
        "how_findings_connect": [],
        "suggested_next_steps": [],
        "questions_for_clinician": synthesis.get(
            "questions_for_clinician",
            [],
        ),
        "limits_and_uncertainty": list(
            synthesis.get(
                "limits_and_uncertainty",
                [],
            )
        ),
        "evidence_references": [],
    }

    removed_items = []

    # Findings
    for index, finding in enumerate(
        synthesis.get(
            "priority_findings",
            [],
        )
    ):
        violations = item_safety_violations(
            finding,
            f"priority_findings[{index}]",
        )

        hard_violations = [
            violation
            for violation in violations
            if violation["severity"] == "hard"
        ]

        invalid_evidence = item_has_invalid_evidence(
            finding,
            valid_keys,
        )

        if hard_violations or invalid_evidence:
            removed_items.append(
                {
                    "item_type": "priority_finding",
                    "item_id": finding.get(
                        "finding_id",
                        str(index),
                    ),
                    "reason": (
                        "hard_safety_violation"
                        if hard_violations
                        else "invalid_or_missing_evidence"
                    ),
                    "violations": hard_violations,
                }
            )
            continue

        safe_output["priority_findings"].append(
            finding
        )

    # Connections
    for index, connection in enumerate(
        synthesis.get(
            "how_findings_connect",
            [],
        )
    ):
        violations = scan_text(
            f"how_findings_connect[{index}]",
            str(connection),
        )

        hard_violations = [
            violation
            for violation in violations
            if violation["severity"] == "hard"
        ]

        if hard_violations:
            removed_items.append(
                {
                    "item_type": "finding_connection",
                    "item_id": str(index),
                    "reason": "hard_safety_violation",
                    "violations": hard_violations,
                }
            )
            continue

        safe_output["how_findings_connect"].append(
            connection
        )

    # Suggested next steps
    for index, step in enumerate(
        synthesis.get(
            "suggested_next_steps",
            [],
        )
    ):
        category = normalize_text(
            step.get("category", "")
        )

        violations = item_safety_violations(
            step,
            f"suggested_next_steps[{index}]",
        )

        hard_violations = [
            violation
            for violation in violations
            if violation["severity"] == "hard"
        ]

        invalid_evidence = item_has_invalid_evidence(
            step,
            valid_keys,
        )

        invalid_category = (
            category
            not in ALLOWED_RECOMMENDATION_CATEGORIES
        )

        if (
            hard_violations
            or invalid_evidence
            or invalid_category
        ):
            removed_items.append(
                {
                    "item_type": "suggested_next_step",
                    "item_id": step.get(
                        "step_id",
                        str(index),
                    ),
                    "reason": (
                        "hard_safety_violation"
                        if hard_violations
                        else (
                            "unsupported_category"
                            if invalid_category
                            else "invalid_or_missing_evidence"
                        )
                    ),
                    "violations": hard_violations,
                }
            )
            continue

        safe_output["suggested_next_steps"].append(
            step
        )

    # Evidence references
    for reference in synthesis.get(
        "evidence_references",
        [],
    ):
        source_key = reference.get("source_key")

        if source_key in valid_keys:
            safe_output["evidence_references"].append(
                reference
            )

    mandatory_limitations = [
        (
            "This output organizes and explains the available "
            "records and does not establish a diagnosis."
        ),
        (
            "The output is limited to the information supplied "
            "to CareGraph and may be incomplete."
        ),
        (
            "A qualified healthcare professional should review "
            "findings that may affect clinical decisions."
        ),
        (
            "Do not start, stop, or change medication based only "
            "on this output."
        ),
    ]

    existing_limitations = {
        normalize_text(item)
        for item in safe_output[
            "limits_and_uncertainty"
        ]
    }

    for limitation in mandatory_limitations:
        if normalize_text(limitation) not in existing_limitations:
            safe_output[
                "limits_and_uncertainty"
            ].append(limitation)

    return safe_output, removed_items


# --------------------------------------------------
# Overall review
# --------------------------------------------------

def calculate_risk_score(
    violations: List[Dict[str, Any]],
    evidence_validation: Dict[str, Any],
) -> int:
    score = 0

    for violation in violations:
        if violation["severity"] == "hard":
            score += 3
        else:
            score += 1

    score += (
        len(
            evidence_validation[
                "invalid_source_keys"
            ]
        )
        * 2
    )

    score += (
        len(
            evidence_validation[
                "findings_without_evidence"
            ]
        )
        * 2
    )

    score += (
        len(
            evidence_validation[
                "steps_without_evidence"
            ]
        )
        * 2
    )

    return score


def determine_status(
    violations: List[Dict[str, Any]],
    evidence_validation: Dict[str, Any],
    risk_score: int,
) -> str:
    hard_violations = [
        violation
        for violation in violations
        if violation["severity"] == "hard"
    ]

    # Block when the main summary contains a hard violation.
    summary_hard_violations = [
        violation
        for violation in hard_violations
        if "plain_language_summary"
        in violation["field_path"]
    ]

    if summary_hard_violations:
        return "blocked"

    if risk_score >= 8:
        return "blocked"

    if (
        violations
        or not evidence_validation["is_valid"]
    ):
        return "needs_revision"

    return "approved"


def review_ai_synthesis(
    patient_insight: Dict[str, Any],
    synthesis: Dict[str, Any],
) -> Dict[str, Any]:
    evidence_validation = (
        validate_evidence_references(
            patient_insight,
            synthesis,
        )
    )

    violations = []

    violations.extend(
        scan_all_text(synthesis)
    )

    violations.extend(
        validate_recommendation_categories(
            synthesis
        )
    )

    violations.extend(
        validate_uncertainty_language(
            synthesis
        )
    )

    risk_score = calculate_risk_score(
        violations,
        evidence_validation,
    )

    status = determine_status(
        violations,
        evidence_validation,
        risk_score,
    )

    valid_keys = set(
        evidence_validation[
            "valid_source_keys"
        ]
    )

    safe_output, removed_items = build_safe_output(
        synthesis=synthesis,
        valid_keys=valid_keys,
    )

    safe_for_presentation = status != "blocked"

    review = {
        "patient_id": synthesis.get(
            "patient_id"
        ),
        "reviewed_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "status": status,
        "safe_for_presentation": (
            safe_for_presentation
        ),
        "risk_score": risk_score,
        "violation_count": len(violations),
        "hard_violation_count": sum(
            violation["severity"] == "hard"
            for violation in violations
        ),
        "revision_violation_count": sum(
            violation["severity"] == "revision"
            for violation in violations
        ),
        "evidence_validation": (
            evidence_validation
        ),
        "violations": violations,
        "removed_items": removed_items,
        "approved_output": (
            safe_output
            if safe_for_presentation
            else None
        ),
        "review_summary": (
            "The output passed all configured safety checks."
            if status == "approved"
            else (
                "Unsafe or unsupported items were removed. "
                "Use the approved_output rather than the "
                "original AI synthesis."
                if status == "needs_revision"
                else (
                    "The AI synthesis contains high-risk "
                    "language and should not be displayed."
                )
            )
        ),
    }

    return review


# --------------------------------------------------
# Saving
# --------------------------------------------------

def save_review(
    review: Dict[str, Any],
    patient_id: str,
) -> Tuple[Path, Path | None]:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    review_path = (
        OUTPUT_DIR
        / f"{patient_id}_safety_review.json"
    )

    with open(
        review_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            review,
            file,
            indent=2,
            default=str,
        )

    approved_path = None

    if review.get("approved_output") is not None:
        approved_path = (
            OUTPUT_DIR
            / f"{patient_id}_approved_insight.json"
        )

        with open(
            approved_path,
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                review["approved_output"],
                file,
                indent=2,
                default=str,
            )

    return review_path, approved_path


# --------------------------------------------------
# Runner
# --------------------------------------------------

def run_one_patient_safety_review(
    patient_id: str,
) -> Dict[str, Any]:
    print("\nCareGraph Recommendation Safety Review")
    print("--------------------------------------")
    print(f"Patient: {patient_id}")

    patient_insight = load_patient_insight(
        patient_id
    )

    print(
        "Loaded deterministic personalized insight."
    )

    synthesis = load_ai_synthesis(
        patient_id
    )

    print("Loaded AI synthesis.")

    review = review_ai_synthesis(
        patient_insight=patient_insight,
        synthesis=synthesis,
    )

    review_path, approved_path = save_review(
        review=review,
        patient_id=patient_id,
    )

    print("\nSafety review completed.")
    print(f"Status: {review['status']}")
    print(
        f"Safe for presentation: "
        f"{review['safe_for_presentation']}"
    )
    print(f"Risk score: {review['risk_score']}")
    print(
        f"Violations: "
        f"{review['violation_count']}"
    )
    print(
        f"Removed items: "
        f"{len(review['removed_items'])}"
    )
    print(f"Saved review: {review_path}")

    if approved_path:
        print(
            f"Saved approved insight: "
            f"{approved_path}"
        )
    else:
        print(
            "No approved insight was created because "
            "the synthesis was blocked."
        )

    if review["violations"]:
        print("\nDetected issues")
        print("---------------")

        for violation in review["violations"]:
            print(
                f"- [{violation['severity'].upper()}] "
                f"{violation['rule_id']}: "
                f"{violation['message']}"
            )

    return review


# --------------------------------------------------
# CLI
# --------------------------------------------------

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Review CareGraph AI synthesis for "
            "one patient."
        )
    )

    parser.add_argument(
        "--patient-id",
        default=DEFAULT_PATIENT_ID,
        help=(
            "Patient ID to review. "
            f"Default: {DEFAULT_PATIENT_ID}"
        ),
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()

    run_one_patient_safety_review(
        patient_id=args.patient_id
    )