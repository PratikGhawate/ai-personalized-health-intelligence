import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd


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

SAFETY_REVIEW_DIR = DATA_DIR / "safety_reviews"
OUTPUT_DIR = DATA_DIR / "presentations"

DEFAULT_PATIENT_ID = "CG-0001"


# --------------------------------------------------
# General helpers
# --------------------------------------------------

def is_missing(value: Any) -> bool:
    if value is None:
        return True

    if isinstance(value, float) and pd.isna(value):
        return True

    return str(value).strip().lower() in {
        "",
        "nan",
        "none",
        "null",
        "na",
        "n/a",
        "unknown",
        "missing",
    }


def safe_str(value: Any) -> str:
    if is_missing(value):
        return ""

    return str(value).strip()


def normalize_text(value: Any) -> str:
    value = safe_str(value).lower()

    if not value:
        return ""

    value = value.replace("/", " ")
    value = value.replace("-", " ")
    value = value.replace("_", " ")
    value = value.replace("(", " ")
    value = value.replace(")", " ")
    value = " ".join(value.split())

    return value.replace(" ", "_")


def display_name(value: Any) -> str:
    value = safe_str(value)

    if not value:
        return "Unknown"

    return value.replace("_", " ").strip().title()


def unique_strings(values: List[str]) -> List[str]:
    seen = set()
    output = []

    for value in values:
        value = safe_str(value)

        if not value:
            continue

        normalized = normalize_text(value)

        if normalized not in seen:
            seen.add(normalized)
            output.append(value)

    return output


def priority_rank(priority: Any) -> int:
    ranking = {
        "high": 0,
        "medium": 1,
        "low": 2,
    }

    return ranking.get(
        normalize_text(priority),
        3,
    )


# --------------------------------------------------
# File loading
# --------------------------------------------------

def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file was not found: {path}"
        )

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
                    f"Invalid JSON on line {line_number} of "
                    f"{PERSONALIZED_INSIGHTS_PATH}."
                ) from exc

            if str(record.get("patient_id")) == str(patient_id):
                return record

    raise ValueError(
        f"Patient {patient_id} was not found in "
        f"{PERSONALIZED_INSIGHTS_PATH}."
    )


def load_safety_review(
    patient_id: str,
) -> Dict[str, Any]:
    review_path = (
        SAFETY_REVIEW_DIR
        / f"{patient_id}_safety_review.json"
    )

    review = load_json(review_path)

    returned_patient_id = str(
        review.get("patient_id", "")
    )

    if returned_patient_id != str(patient_id):
        raise ValueError(
            "Patient ID mismatch in the safety-review file."
        )

    return review


def load_approved_insight(
    patient_id: str,
) -> Dict[str, Any]:
    approved_path = (
        SAFETY_REVIEW_DIR
        / f"{patient_id}_approved_insight.json"
    )

    insight = load_json(approved_path)

    returned_patient_id = str(
        insight.get("patient_id", "")
    )

    if returned_patient_id != str(patient_id):
        raise ValueError(
            "Patient ID mismatch in the approved-insight file."
        )

    return insight


def validate_presentation_inputs(
    patient_id: str,
    safety_review: Dict[str, Any],
    approved_insight: Dict[str, Any],
) -> None:
    status = normalize_text(
        safety_review.get("status")
    )

    safe_for_presentation = bool(
        safety_review.get("safe_for_presentation")
    )

    if status == "blocked":
        raise ValueError(
            f"The insight for {patient_id} was blocked by the "
            "Recommendation Safety Agent and cannot be presented."
        )

    if not safe_for_presentation:
        raise ValueError(
            f"The insight for {patient_id} is not marked safe "
            "for presentation."
        )

    if not approved_insight:
        raise ValueError(
            "The approved insight is empty."
        )


# --------------------------------------------------
# Evidence-reference helpers
# --------------------------------------------------

def collect_approved_evidence_keys(
    approved_insight: Dict[str, Any],
) -> Set[str]:
    keys: Set[str] = set()

    for finding in approved_insight.get(
        "priority_findings",
        [],
    ):
        keys.update(
            finding.get(
                "evidence_source_keys",
                [],
            )
        )

    for step in approved_insight.get(
        "suggested_next_steps",
        [],
    ):
        keys.update(
            step.get(
                "evidence_source_keys",
                [],
            )
        )

    for reference in approved_insight.get(
        "evidence_references",
        [],
    ):
        source_key = reference.get("source_key")

        if source_key:
            keys.add(source_key)

    return keys


def trend_source_key(
    index: int,
    trend: Dict[str, Any],
) -> str:
    lab_name = (
        trend.get("normalized_lab_name")
        or trend.get("lab_name")
        or "unknown"
    )

    return (
        f"trend:{index}:"
        f"{normalize_text(lab_name)}"
    )


def missing_context_source_key(
    index: int,
    item: Dict[str, Any],
) -> str:
    field = normalize_text(
        item.get("field", "unknown")
    )

    return (
        f"missing_context:{index}:{field}"
    )


def clinician_review_source_key(
    index: int,
    item: Dict[str, Any],
) -> str:
    review_type = normalize_text(
        item.get("review_type", "unknown")
    )

    return (
        f"clinician_review:{index}:{review_type}"
    )


def extract_referenced_trends(
    patient_insight: Dict[str, Any],
    approved_keys: Set[str],
) -> List[Dict[str, Any]]:
    results = []

    for index, trend in enumerate(
        patient_insight.get(
            "trend_explanations",
            [],
        )
    ):
        source_key = trend_source_key(
            index,
            trend,
        )

        if source_key not in approved_keys:
            continue

        results.append(
            {
                "source_key": source_key,
                "lab_name": trend.get("lab_name"),
                "trend": trend.get("trend"),
                "summary": trend.get("summary"),
                "what_it_means": trend.get(
                    "what_it_means"
                ),
                "evidence": trend.get("evidence"),
                "measurement_count": trend.get(
                    "measurement_count"
                ),
                "latest_value": trend.get(
                    "latest_value"
                ),
                "latest_date": trend.get(
                    "latest_date"
                ),
                "confidence": trend.get(
                    "confidence"
                ),
            }
        )

    return results


def extract_referenced_missing_context(
    patient_insight: Dict[str, Any],
    approved_keys: Set[str],
) -> List[Dict[str, Any]]:
    results = []

    for index, item in enumerate(
        patient_insight.get(
            "missing_context",
            [],
        )
    ):
        source_key = missing_context_source_key(
            index,
            item,
        )

        if source_key not in approved_keys:
            continue

        results.append(
            {
                "source_key": source_key,
                "field": item.get("field"),
                "display_name": (
                    item.get("display_name")
                    or display_name(
                        item.get("field")
                    )
                ),
                "priority": item.get(
                    "priority",
                    "medium",
                ),
                "why_it_matters": item.get(
                    "why_it_matters"
                ),
                "suggested_action": item.get(
                    "suggested_action"
                ),
            }
        )

    return sorted(
        results,
        key=lambda item: (
            priority_rank(item.get("priority")),
            safe_str(item.get("display_name")),
        ),
    )


def extract_referenced_clinician_items(
    patient_insight: Dict[str, Any],
    approved_keys: Set[str],
) -> List[Dict[str, Any]]:
    results = []

    for index, item in enumerate(
        patient_insight.get(
            "clinician_review_items",
            [],
        )
    ):
        source_key = clinician_review_source_key(
            index,
            item,
        )

        if source_key not in approved_keys:
            continue

        results.append(
            {
                "source_key": source_key,
                "review_type": item.get(
                    "review_type"
                ),
                "title": item.get("title"),
                "detail": item.get("detail"),
                "evidence": item.get("evidence"),
                "priority": item.get(
                    "priority",
                    "medium",
                ),
            }
        )

    return sorted(
        results,
        key=lambda item: priority_rank(
            item.get("priority")
        ),
    )


# --------------------------------------------------
# Presentation sections
# --------------------------------------------------

def build_findings_view(
    approved_insight: Dict[str, Any],
) -> List[Dict[str, Any]]:
    findings = []

    for finding in approved_insight.get(
        "priority_findings",
        [],
    ):
        findings.append(
            {
                "finding_id": finding.get(
                    "finding_id"
                ),
                "title": finding.get("title"),
                "what_we_found": finding.get(
                    "plain_language_explanation"
                ),
                "what_it_may_mean": finding.get(
                    "why_it_matters"
                ),
                "priority": finding.get(
                    "priority",
                    "medium",
                ),
                "confidence": finding.get(
                    "confidence",
                    "unknown",
                ),
                "evidence_source_keys": finding.get(
                    "evidence_source_keys",
                    [],
                ),
            }
        )

    return sorted(
        findings,
        key=lambda item: (
            priority_rank(item.get("priority")),
            safe_str(item.get("title")),
        ),
    )


def build_next_steps_view(
    approved_insight: Dict[str, Any],
) -> List[Dict[str, Any]]:
    steps = []

    for step in approved_insight.get(
        "suggested_next_steps",
        [],
    ):
        steps.append(
            {
                "step_id": step.get("step_id"),
                "category": step.get("category"),
                "category_display": display_name(
                    step.get("category")
                ),
                "suggestion": step.get(
                    "suggestion"
                ),
                "rationale": step.get(
                    "rationale"
                ),
                "priority": step.get(
                    "priority",
                    "medium",
                ),
                "evidence_source_keys": step.get(
                    "evidence_source_keys",
                    [],
                ),
            }
        )

    return sorted(
        steps,
        key=lambda item: (
            priority_rank(item.get("priority")),
            safe_str(item.get("category")),
        ),
    )


def build_user_view(
    patient_id: str,
    scenario_type: str,
    approved_insight: Dict[str, Any],
    referenced_missing_context: List[Dict[str, Any]],
    safety_review: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "patient_id": patient_id,
        "title": "Your CareGraph Health Insights",
        "scenario_type": scenario_type,
        "summary": approved_insight.get(
            "plain_language_summary",
            "",
        ),
        "what_we_found": build_findings_view(
            approved_insight
        ),
        "how_findings_connect": (
            approved_insight.get(
                "how_findings_connect",
                [],
            )
        ),
        "missing_context_checklist": (
            referenced_missing_context
        ),
        "recommended_next_steps": (
            build_next_steps_view(
                approved_insight
            )
        ),
        "questions_for_clinician": (
            approved_insight.get(
                "questions_for_clinician",
                [],
            )
        ),
        "limits_and_uncertainty": (
            approved_insight.get(
                "limits_and_uncertainty",
                [],
            )
        ),
        "safety_status": safety_review.get(
            "status"
        ),
        "safety_notice": (
            "CareGraph organizes and explains the available "
            "records. It does not establish a diagnosis or "
            "provide an independent treatment plan."
        ),
    }


def build_clinician_view(
    patient_id: str,
    patient_insight: Dict[str, Any],
    approved_insight: Dict[str, Any],
    referenced_trends: List[Dict[str, Any]],
    referenced_missing_context: List[Dict[str, Any]],
    referenced_clinician_items: List[Dict[str, Any]],
    safety_review: Dict[str, Any],
) -> Dict[str, Any]:
    confidence = patient_insight.get(
        "confidence",
        {},
    )

    graph_evidence = patient_insight.get(
        "graph_evidence",
        {},
    )

    return {
        "patient_id": patient_id,
        "scenario_type": patient_insight.get(
            "scenario_type"
        ),
        "brief_type": "caregraph_clinician_brief",
        "summary": approved_insight.get(
            "plain_language_summary",
            "",
        ),
        "priority_findings": build_findings_view(
            approved_insight
        ),
        "referenced_trends": referenced_trends,
        "missing_context": (
            referenced_missing_context
        ),
        "clinician_review_items": (
            referenced_clinician_items
        ),
        "approved_next_steps": (
            build_next_steps_view(
                approved_insight
            )
        ),
        "questions_from_user": (
            approved_insight.get(
                "questions_for_clinician",
                [],
            )
        ),
        "record_confidence": confidence,
        "graph_summary": {
            "available": graph_evidence.get(
                "available",
                False,
            ),
            "edge_count": graph_evidence.get(
                "edge_count",
                0,
            ),
            "relationship_counts": (
                graph_evidence.get(
                    "relationship_counts",
                    {},
                )
            ),
        },
        "evidence_references": (
            approved_insight.get(
                "evidence_references",
                [],
            )
        ),
        "safety_review": {
            "status": safety_review.get(
                "status"
            ),
            "risk_score": safety_review.get(
                "risk_score"
            ),
            "removed_item_count": len(
                safety_review.get(
                    "removed_items",
                    [],
                )
            ),
        },
        "clinical_use_notice": (
            "This summary is based only on the records supplied "
            "to CareGraph and is intended to support, not replace, "
            "clinical review."
        ),
    }


def build_visit_prep_view(
    patient_id: str,
    approved_insight: Dict[str, Any],
    referenced_missing_context: List[Dict[str, Any]],
) -> Dict[str, Any]:
    findings = build_findings_view(
        approved_insight
    )

    steps = build_next_steps_view(
        approved_insight
    )

    return {
        "patient_id": patient_id,
        "title": "Prepare for a Healthcare Discussion",
        "summary_to_share": approved_insight.get(
            "plain_language_summary",
            "",
        ),
        "top_items_to_discuss": [
            {
                "title": finding.get("title"),
                "summary": finding.get(
                    "what_we_found"
                ),
                "priority": finding.get(
                    "priority"
                ),
            }
            for finding in findings[:5]
        ],
        "missing_information_to_collect": [
            {
                "field": item.get(
                    "display_name"
                ),
                "why_it_matters": item.get(
                    "why_it_matters"
                ),
                "suggested_action": item.get(
                    "suggested_action"
                ),
            }
            for item in referenced_missing_context
        ],
        "approved_next_steps": steps,
        "questions_to_ask": (
            approved_insight.get(
                "questions_for_clinician",
                [],
            )
        ),
        "limitations": approved_insight.get(
            "limits_and_uncertainty",
            [],
        ),
    }


def build_dashboard_view(
    patient_id: str,
    scenario_type: str,
    approved_insight: Dict[str, Any],
    referenced_trends: List[Dict[str, Any]],
    referenced_missing_context: List[Dict[str, Any]],
    safety_review: Dict[str, Any],
) -> Dict[str, Any]:
    findings = build_findings_view(
        approved_insight
    )

    next_steps = build_next_steps_view(
        approved_insight
    )

    high_priority_findings = [
        finding
        for finding in findings
        if normalize_text(
            finding.get("priority")
        ) == "high"
    ]

    high_priority_missing = [
        item
        for item in referenced_missing_context
        if normalize_text(
            item.get("priority")
        ) == "high"
    ]

    return {
        "patient_id": patient_id,
        "scenario_type": scenario_type,
        "summary_card": approved_insight.get(
            "plain_language_summary",
            "",
        ),
        "metrics": {
            "total_findings": len(findings),
            "high_priority_findings": len(
                high_priority_findings
            ),
            "referenced_trends": len(
                referenced_trends
            ),
            "missing_context_items": len(
                referenced_missing_context
            ),
            "high_priority_missing_context": len(
                high_priority_missing
            ),
            "recommended_next_steps": len(
                next_steps
            ),
            "questions_for_clinician": len(
                approved_insight.get(
                    "questions_for_clinician",
                    [],
                )
            ),
        },
        "finding_cards": findings,
        "trend_cards": referenced_trends,
        "missing_context_cards": (
            referenced_missing_context
        ),
        "next_step_cards": next_steps,
        "safety_badge": {
            "status": safety_review.get(
                "status"
            ),
            "safe_for_presentation": (
                safety_review.get(
                    "safe_for_presentation"
                )
            ),
        },
    }


# --------------------------------------------------
# Final presentation bundle
# --------------------------------------------------

def build_presentation_bundle(
    patient_id: str,
    patient_insight: Dict[str, Any],
    approved_insight: Dict[str, Any],
    safety_review: Dict[str, Any],
) -> Dict[str, Any]:
    approved_keys = collect_approved_evidence_keys(
        approved_insight
    )

    referenced_trends = extract_referenced_trends(
        patient_insight,
        approved_keys,
    )

    referenced_missing_context = (
        extract_referenced_missing_context(
            patient_insight,
            approved_keys,
        )
    )

    referenced_clinician_items = (
        extract_referenced_clinician_items(
            patient_insight,
            approved_keys,
        )
    )

    scenario_type = safe_str(
        patient_insight.get("scenario_type")
    )

    return {
        "patient_id": patient_id,
        "scenario_type": scenario_type,
        "presentation_version": "1.0",
        "source_status": {
            "safety_review_status": (
                safety_review.get("status")
            ),
            "safe_for_presentation": (
                safety_review.get(
                    "safe_for_presentation"
                )
            ),
            "approved_evidence_key_count": len(
                approved_keys
            ),
        },
        "user_view": build_user_view(
            patient_id=patient_id,
            scenario_type=scenario_type,
            approved_insight=approved_insight,
            referenced_missing_context=(
                referenced_missing_context
            ),
            safety_review=safety_review,
        ),
        "clinician_view": build_clinician_view(
            patient_id=patient_id,
            patient_insight=patient_insight,
            approved_insight=approved_insight,
            referenced_trends=referenced_trends,
            referenced_missing_context=(
                referenced_missing_context
            ),
            referenced_clinician_items=(
                referenced_clinician_items
            ),
            safety_review=safety_review,
        ),
        "visit_prep_view": build_visit_prep_view(
            patient_id=patient_id,
            approved_insight=approved_insight,
            referenced_missing_context=(
                referenced_missing_context
            ),
        ),
        "dashboard_view": build_dashboard_view(
            patient_id=patient_id,
            scenario_type=scenario_type,
            approved_insight=approved_insight,
            referenced_trends=referenced_trends,
            referenced_missing_context=(
                referenced_missing_context
            ),
            safety_review=safety_review,
        ),
    }


# --------------------------------------------------
# Markdown rendering
# --------------------------------------------------

def add_bullets(
    lines: List[str],
    values: List[str],
) -> None:
    for value in values:
        value = safe_str(value)

        if value:
            lines.append(f"- {value}")


def render_user_markdown(
    bundle: Dict[str, Any],
) -> str:
    user_view = bundle["user_view"]
    lines = []

    lines.append(
        f"# {user_view['title']}"
    )
    lines.append("")
    lines.append(
        f"**Patient:** {user_view['patient_id']}"
    )
    lines.append(
        f"**Health context:** "
        f"{display_name(user_view['scenario_type'])}"
    )
    lines.append("")

    lines.append("## Summary")
    lines.append("")
    lines.append(
        user_view.get("summary", "")
    )
    lines.append("")

    findings = user_view.get(
        "what_we_found",
        [],
    )

    if findings:
        lines.append("## What We Found")
        lines.append("")

        for finding in findings:
            lines.append(
                f"### {finding.get('title', 'Finding')}"
            )
            lines.append("")
            lines.append(
                safe_str(
                    finding.get("what_we_found")
                )
            )
            lines.append("")
            lines.append(
                "**What it may mean:** "
                + safe_str(
                    finding.get(
                        "what_it_may_mean"
                    )
                )
            )
            lines.append("")
            lines.append(
                f"**Priority:** "
                f"{display_name(finding.get('priority'))}  "
                f"**Confidence:** "
                f"{display_name(finding.get('confidence'))}"
            )
            lines.append("")

    connections = user_view.get(
        "how_findings_connect",
        [],
    )

    if connections:
        lines.append(
            "## How the Findings May Connect"
        )
        lines.append("")
        add_bullets(lines, connections)
        lines.append("")

    missing_context = user_view.get(
        "missing_context_checklist",
        [],
    )

    if missing_context:
        lines.append(
            "## Missing Information or Context"
        )
        lines.append("")

        for item in missing_context:
            lines.append(
                f"- **{item.get('display_name')} "
                f"({display_name(item.get('priority'))} priority):** "
                f"{safe_str(item.get('why_it_matters'))}"
            )

        lines.append("")

    steps = user_view.get(
        "recommended_next_steps",
        [],
    )

    if steps:
        lines.append(
            "## Recommended Next Steps"
        )
        lines.append("")

        for step in steps:
            lines.append(
                f"- **{step.get('category_display')}:** "
                f"{safe_str(step.get('suggestion'))}"
            )

        lines.append("")

    questions = user_view.get(
        "questions_for_clinician",
        [],
    )

    if questions:
        lines.append(
            "## Questions You May Ask a Healthcare Professional"
        )
        lines.append("")

        for index, question in enumerate(
            questions,
            start=1,
        ):
            lines.append(
                f"{index}. {question}"
            )

        lines.append("")

    limitations = user_view.get(
        "limits_and_uncertainty",
        [],
    )

    if limitations:
        lines.append(
            "## Limits and Uncertainty"
        )
        lines.append("")
        add_bullets(lines, limitations)
        lines.append("")

    lines.append("## Important Notice")
    lines.append("")
    lines.append(
        user_view.get("safety_notice", "")
    )

    return "\n".join(lines).strip() + "\n"


def render_clinician_markdown(
    bundle: Dict[str, Any],
) -> str:
    view = bundle["clinician_view"]
    lines = []

    lines.append("# CareGraph Clinician Brief")
    lines.append("")
    lines.append(
        f"**Patient:** {view['patient_id']}"
    )
    lines.append(
        f"**Scenario:** "
        f"{display_name(view.get('scenario_type'))}"
    )
    lines.append(
        f"**Safety status:** "
        f"{display_name(view['safety_review'].get('status'))}"
    )
    lines.append("")

    lines.append("## Summary")
    lines.append("")
    lines.append(
        view.get("summary", "")
    )
    lines.append("")

    findings = view.get(
        "priority_findings",
        [],
    )

    if findings:
        lines.append("## Priority Findings")
        lines.append("")

        for finding in findings:
            lines.append(
                f"- **{finding.get('title')}:** "
                f"{safe_str(finding.get('what_we_found'))} "
                f"Priority: {display_name(finding.get('priority'))}; "
                f"confidence: {display_name(finding.get('confidence'))}."
            )

        lines.append("")

    trends = view.get(
        "referenced_trends",
        [],
    )

    if trends:
        lines.append("## Longitudinal Trends")
        lines.append("")

        for trend in trends:
            lines.append(
                f"- **{trend.get('lab_name')}:** "
                f"{safe_str(trend.get('summary'))} "
                f"Evidence: {safe_str(trend.get('evidence'))}"
            )

        lines.append("")

    missing_context = view.get(
        "missing_context",
        [],
    )

    if missing_context:
        lines.append("## Missing Context")
        lines.append("")

        for item in missing_context:
            lines.append(
                f"- **{item.get('display_name')}:** "
                f"{safe_str(item.get('why_it_matters'))}"
            )

        lines.append("")

    review_items = view.get(
        "clinician_review_items",
        [],
    )

    if review_items:
        lines.append("## Review Items")
        lines.append("")

        for item in review_items:
            lines.append(
                f"- **{item.get('title')}:** "
                f"{safe_str(item.get('detail'))}"
            )

        lines.append("")

    steps = view.get(
        "approved_next_steps",
        [],
    )

    if steps:
        lines.append(
            "## Safety-Approved Next Steps"
        )
        lines.append("")

        for step in steps:
            lines.append(
                f"- **{step.get('category_display')}:** "
                f"{safe_str(step.get('suggestion'))}"
            )

        lines.append("")

    questions = view.get(
        "questions_from_user",
        [],
    )

    if questions:
        lines.append("## Questions From User")
        lines.append("")

        for index, question in enumerate(
            questions,
            start=1,
        ):
            lines.append(
                f"{index}. {question}"
            )

        lines.append("")

    lines.append("## Use Notice")
    lines.append("")
    lines.append(
        view.get("clinical_use_notice", "")
    )

    return "\n".join(lines).strip() + "\n"


def render_visit_prep_markdown(
    bundle: Dict[str, Any],
) -> str:
    view = bundle["visit_prep_view"]
    lines = []

    lines.append(f"# {view['title']}")
    lines.append("")
    lines.append(
        f"**Patient:** {view['patient_id']}"
    )
    lines.append("")

    lines.append("## Summary to Share")
    lines.append("")
    lines.append(
        view.get("summary_to_share", "")
    )
    lines.append("")

    discussion_items = view.get(
        "top_items_to_discuss",
        [],
    )

    if discussion_items:
        lines.append("## Main Items to Discuss")
        lines.append("")

        for item in discussion_items:
            lines.append(
                f"- **{item.get('title')}:** "
                f"{safe_str(item.get('summary'))}"
            )

        lines.append("")

    missing_items = view.get(
        "missing_information_to_collect",
        [],
    )

    if missing_items:
        lines.append(
            "## Information to Collect, if Available"
        )
        lines.append("")

        for item in missing_items:
            lines.append(
                f"- **{item.get('field')}:** "
                f"{safe_str(item.get('suggested_action'))}"
            )

        lines.append("")

    questions = view.get(
        "questions_to_ask",
        [],
    )

    if questions:
        lines.append("## Questions to Ask")
        lines.append("")

        for index, question in enumerate(
            questions,
            start=1,
        ):
            lines.append(
                f"{index}. {question}"
            )

        lines.append("")

    limitations = view.get(
        "limitations",
        [],
    )

    if limitations:
        lines.append("## Limitations")
        lines.append("")
        add_bullets(lines, limitations)

    return "\n".join(lines).strip() + "\n"


# --------------------------------------------------
# Saving
# --------------------------------------------------

def save_text(
    path: Path,
    content: str,
) -> None:
    with open(path, "w", encoding="utf-8") as file:
        file.write(content)


def save_presentation_bundle(
    bundle: Dict[str, Any],
    patient_id: str,
) -> Dict[str, Path]:
    patient_output_dir = (
        OUTPUT_DIR
        / patient_id
    )

    patient_output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    bundle_path = (
        patient_output_dir
        / f"{patient_id}_presentation_bundle.json"
    )

    user_json_path = (
        patient_output_dir
        / f"{patient_id}_user_view.json"
    )

    clinician_json_path = (
        patient_output_dir
        / f"{patient_id}_clinician_view.json"
    )

    dashboard_json_path = (
        patient_output_dir
        / f"{patient_id}_dashboard_view.json"
    )

    visit_prep_json_path = (
        patient_output_dir
        / f"{patient_id}_visit_prep_view.json"
    )

    user_markdown_path = (
        patient_output_dir
        / f"{patient_id}_user_report.md"
    )

    clinician_markdown_path = (
        patient_output_dir
        / f"{patient_id}_clinician_brief.md"
    )

    visit_prep_markdown_path = (
        patient_output_dir
        / f"{patient_id}_visit_prep.md"
    )

    with open(
        bundle_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            bundle,
            file,
            indent=2,
            default=str,
        )

    view_files = [
        (
            user_json_path,
            bundle["user_view"],
        ),
        (
            clinician_json_path,
            bundle["clinician_view"],
        ),
        (
            dashboard_json_path,
            bundle["dashboard_view"],
        ),
        (
            visit_prep_json_path,
            bundle["visit_prep_view"],
        ),
    ]

    for path, content in view_files:
        with open(
            path,
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                content,
                file,
                indent=2,
                default=str,
            )

    save_text(
        user_markdown_path,
        render_user_markdown(bundle),
    )

    save_text(
        clinician_markdown_path,
        render_clinician_markdown(bundle),
    )

    save_text(
        visit_prep_markdown_path,
        render_visit_prep_markdown(bundle),
    )

    return {
        "bundle": bundle_path,
        "user_json": user_json_path,
        "clinician_json": clinician_json_path,
        "dashboard_json": dashboard_json_path,
        "visit_prep_json": visit_prep_json_path,
        "user_markdown": user_markdown_path,
        "clinician_markdown": clinician_markdown_path,
        "visit_prep_markdown": visit_prep_markdown_path,
    }


def update_presentation_summary_csv(
    bundle: Dict[str, Any],
) -> Path:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = (
        OUTPUT_DIR
        / "presentation_summary.csv"
    )

    dashboard = bundle["dashboard_view"]
    metrics = dashboard["metrics"]

    row = {
        "patient_id": bundle["patient_id"],
        "scenario_type": bundle["scenario_type"],
        "safety_status": dashboard[
            "safety_badge"
        ]["status"],
        "safe_for_presentation": dashboard[
            "safety_badge"
        ]["safe_for_presentation"],
        **metrics,
    }

    new_df = pd.DataFrame([row])

    if path.exists():
        existing_df = pd.read_csv(path)

        existing_df = existing_df[
            existing_df["patient_id"].astype(str)
            != str(bundle["patient_id"])
        ]

        combined_df = pd.concat(
            [
                existing_df,
                new_df,
            ],
            ignore_index=True,
        )
    else:
        combined_df = new_df

    combined_df.to_csv(
        path,
        index=False,
    )

    return path


# --------------------------------------------------
# Console preview
# --------------------------------------------------

def print_presentation_preview(
    bundle: Dict[str, Any],
) -> None:
    user_view = bundle["user_view"]

    print("\nUser Insight Preview")
    print("--------------------")
    print(user_view.get("summary", ""))

    findings = user_view.get(
        "what_we_found",
        [],
    )

    if findings:
        print("\nWhat we found")

        for finding in findings[:5]:
            print(
                f"- [{display_name(finding.get('priority'))}] "
                f"{finding.get('title')}: "
                f"{finding.get('what_we_found')}"
            )

    steps = user_view.get(
        "recommended_next_steps",
        [],
    )

    if steps:
        print("\nRecommended next steps")

        for step in steps[:5]:
            print(
                f"- [{step.get('category_display')}] "
                f"{step.get('suggestion')}"
            )

    questions = user_view.get(
        "questions_for_clinician",
        [],
    )

    if questions:
        print("\nQuestions for clinician")

        for index, question in enumerate(
            questions,
            start=1,
        ):
            print(
                f"{index}. {question}"
            )


# --------------------------------------------------
# Runner
# --------------------------------------------------

def run_presentation_agent(
    patient_id: str,
) -> Dict[str, Any]:
    print("\nCareGraph Presentation Agent")
    print("----------------------------")
    print(f"Patient: {patient_id}")

    patient_insight = load_patient_insight(
        patient_id
    )

    print(
        "Loaded deterministic personalized insight."
    )

    safety_review = load_safety_review(
        patient_id
    )

    print(
        f"Loaded safety review: "
        f"{safety_review.get('status')}"
    )

    approved_insight = load_approved_insight(
        patient_id
    )

    print("Loaded safety-approved insight.")

    validate_presentation_inputs(
        patient_id=patient_id,
        safety_review=safety_review,
        approved_insight=approved_insight,
    )

    bundle = build_presentation_bundle(
        patient_id=patient_id,
        patient_insight=patient_insight,
        approved_insight=approved_insight,
        safety_review=safety_review,
    )

    output_paths = save_presentation_bundle(
        bundle=bundle,
        patient_id=patient_id,
    )

    summary_path = update_presentation_summary_csv(
        bundle
    )

    print("\nPresentation outputs created.")

    for name, path in output_paths.items():
        print(f"{name}: {path}")

    print(f"summary_csv: {summary_path}")

    print_presentation_preview(bundle)

    return bundle


# --------------------------------------------------
# CLI
# --------------------------------------------------

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create CareGraph presentation views "
            "for one safety-approved patient insight."
        )
    )

    parser.add_argument(
        "--patient-id",
        default=DEFAULT_PATIENT_ID,
        help=(
            "Patient ID to present. "
            f"Default: {DEFAULT_PATIENT_ID}"
        ),
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()

    run_presentation_agent(
        patient_id=args.patient_id
    )