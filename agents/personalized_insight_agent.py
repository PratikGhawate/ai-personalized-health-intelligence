import json
import math
import pandas as pd
from pathlib import Path
from typing import Any, Dict, List, Optional


# --------------------------------------------------
# Paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

PATIENT_RECORDS_PATH = (
    DATA_DIR
    / "assembled_records"
    / "patient_records.jsonl"
)

GRAPH_EDGES_PATH = DATA_DIR / "patient_graph_edges.csv"

OUTPUT_DIR = DATA_DIR / "personalized_insights"

OUTPUT_JSONL_PATH = OUTPUT_DIR / "personalized_insights.jsonl"
OUTPUT_CSV_PATH = OUTPUT_DIR / "personalized_insights.csv"
OUTPUT_RECOMMENDATIONS_PATH = OUTPUT_DIR / "personalized_recommendations.csv"
OUTPUT_CLINICIAN_REVIEW_PATH = OUTPUT_DIR / "clinician_review_items.csv"


# --------------------------------------------------
# Controlled explanations
# --------------------------------------------------

LAB_EXPLANATIONS = {
    "a1c": (
        "A1c summarizes average blood-glucose exposure over the "
        "preceding few months."
    ),
    "hba1c": (
        "A1c summarizes average blood-glucose exposure over the "
        "preceding few months."
    ),
    "fasting_glucose": (
        "Fasting glucose measures blood glucose after a period without food."
    ),
    "glucose": (
        "Glucose measurements provide information about blood-sugar levels "
        "at the time of testing."
    ),
    "ldl": (
        "LDL is one part of the lipid profile used to understand "
        "cardiovascular context."
    ),
    "hdl": (
        "HDL is one part of the lipid profile used to understand "
        "cardiovascular context."
    ),
    "triglycerides": (
        "Triglycerides are blood fats that are interpreted together with "
        "other metabolic and cardiovascular information."
    ),
    "total_cholesterol": (
        "Total cholesterol is interpreted together with LDL, HDL, "
        "triglycerides, and other cardiovascular context."
    ),
    "apob": (
        "ApoB reflects the number of certain cholesterol-carrying particles "
        "and may add cardiovascular context."
    ),
    "lp_a": (
        "Lp(a) is a largely inherited cardiovascular marker whose "
        "interpretation depends on broader clinical context."
    ),
    "lpa": (
        "Lp(a) is a largely inherited cardiovascular marker whose "
        "interpretation depends on broader clinical context."
    ),
    "creatinine": (
        "Creatinine is commonly interpreted with age, medical history, "
        "hydration context, and kidney-function estimates."
    ),
    "egfr": (
        "eGFR is an estimate used to describe kidney filtration and is "
        "usually interpreted as a longitudinal pattern."
    ),
    "alt": (
        "ALT is a liver-associated enzyme interpreted with other laboratory "
        "results, medications, symptoms, and medical history."
    ),
    "ast": (
        "AST is interpreted with other liver-associated tests, medications, "
        "symptoms, and medical history."
    ),
    "hemoglobin": (
        "Hemoglobin reflects the oxygen-carrying component of red blood cells."
    ),
    "ferritin": (
        "Ferritin provides information about stored iron but can be affected "
        "by several clinical factors."
    ),
    "tsh": (
        "TSH is commonly interpreted with thyroid symptoms, medications, "
        "and related thyroid measurements."
    ),
    "free_t4": (
        "Free T4 is a thyroid-related measurement usually interpreted "
        "together with TSH and clinical context."
    ),
    "crp": (
        "CRP is a nonspecific marker that may change with inflammation, "
        "infection, or other conditions."
    ),
}


MISSING_CONTEXT_EXPLANATIONS = {
    "blood_pressure": (
        "Blood-pressure information can add cardiovascular and metabolic context."
    ),
    "family_history_diabetes": (
        "Relevant family history may help a clinician understand inherited "
        "or shared risk context."
    ),
    "family_history_cardiovascular": (
        "Relevant family history may help a clinician interpret cardiovascular context."
    ),
    "activity_level": (
        "Activity information can help explain changes in metabolic, "
        "cardiovascular, sleep, and recovery patterns."
    ),
    "sleep_context": (
        "Sleep duration and quality can provide useful context for symptoms, "
        "recovery, metabolic patterns, and wearable signals."
    ),
    "longitudinal_a1c_value": (
        "Multiple dated A1c measurements are needed to assess whether a "
        "pattern persists over time."
    ),
    "longitudinal_fasting_glucose_value": (
        "Multiple dated fasting-glucose measurements improve longitudinal interpretation."
    ),
    "medication_dose": (
        "Medication dose is needed to understand the medication record accurately."
    ),
    "medication_frequency": (
        "Medication frequency is needed to understand how the medication is being used."
    ),
    "medication_start_date": (
        "Medication timing may help compare medication exposure with symptoms "
        "or laboratory changes."
    ),
    "symptom_timeline": (
        "A symptom timeline can help compare symptoms with laboratory, "
        "medication, and lifestyle changes."
    ),
    "repeat_marker": (
        "A repeated measurement may help determine whether a result represents "
        "a persistent pattern or an isolated observation."
    ),
}


TREND_LANGUAGE = {
    "increasing": "appears to increase across the available measurements",
    "decreasing": "appears to decrease across the available measurements",
    "stable": "appears relatively stable across the available measurements",
    "insufficient_data": "does not have enough measurements for a reliable trend",
}


# --------------------------------------------------
# General helpers
# --------------------------------------------------

def is_missing(value: Any) -> bool:
    if value is None:
        return True

    if isinstance(value, float) and math.isnan(value):
        return True

    text = str(value).strip().lower()

    return text in {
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
    value = value.replace("&", " and ")
    value = " ".join(value.split())

    return value.replace(" ", "_")


def display_name(value: Any) -> str:
    value = safe_str(value)

    if not value:
        return "Unknown"

    return value.replace("_", " ").strip().title()


def first_present(
    row: Dict[str, Any],
    candidates: List[str],
    default: Any = None,
) -> Any:
    for candidate in candidates:
        value = row.get(candidate)

        if not is_missing(value):
            return value

    return default


def unique_strings(values: List[str]) -> List[str]:
    seen = set()
    output = []

    for value in values:
        value = safe_str(value)

        if not value:
            continue

        key = value.lower()

        if key not in seen:
            seen.add(key)
            output.append(value)

    return output


# --------------------------------------------------
# Data loading
# --------------------------------------------------

def load_patient_records(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} was not found. Run patient_record_assembler.py first."
        )

    records = []

    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {path}"
                ) from exc

    return records


def load_graph_edges(path: Path) -> pd.DataFrame:
    if not path.exists():
        print(
            "Warning: patient_graph_edges.csv was not found. "
            "Insights will be generated from patient records only."
        )

        return pd.DataFrame()

    graph = pd.read_csv(path)

    if "patient_id" in graph.columns:
        graph["patient_id"] = graph["patient_id"].astype(str)

    return graph


# --------------------------------------------------
# Patient-record extractors
# --------------------------------------------------

def get_lab_name(lab: Dict[str, Any]) -> str:
    return safe_str(
        first_present(
            lab,
            [
                "canonical_lab_name",
                "lab_name",
                "test_name",
            ],
        )
    )


def get_lab_value(lab: Dict[str, Any]) -> Any:
    return first_present(
        lab,
        [
            "lab_value",
            "value",
            "result_value",
        ],
    )


def get_lab_date(lab: Dict[str, Any]) -> str:
    return safe_str(
        first_present(
            lab,
            [
                "lab_date",
                "measurement_date",
                "date",
            ],
        )
    )


def get_trend_lab_name(trend: Dict[str, Any]) -> str:
    return safe_str(
        first_present(
            trend,
            [
                "lab_name",
                "canonical_lab_name",
                "test_name",
            ],
        )
    )


def get_trend_value(trend: Dict[str, Any]) -> str:
    return normalize_text(
        first_present(
            trend,
            [
                "predicted_trend",
                "trend",
                "trend_label",
            ],
        )
    )


def get_missing_field(flag: Dict[str, Any]) -> str:
    return normalize_text(
        first_present(
            flag,
            [
                "missing_field",
                "field",
                "missing_context",
            ],
        )
    )


def get_symptom_name(symptom: Dict[str, Any]) -> str:
    return safe_str(
        first_present(
            symptom,
            [
                "symptom_name",
                "symptom",
                "name",
            ],
        )
    )


def get_medication_name(medication: Dict[str, Any]) -> str:
    return safe_str(
        first_present(
            medication,
            [
                "medication_name",
                "medication",
                "drug_name",
                "name",
            ],
        )
    )


# --------------------------------------------------
# Lab summaries
# --------------------------------------------------

def summarize_labs(record: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    lab_groups: Dict[str, List[Dict[str, Any]]] = {}

    for lab in record.get("labs", []):
        lab_name = get_lab_name(lab)

        if not lab_name:
            continue

        key = normalize_text(lab_name)
        lab_groups.setdefault(key, []).append(lab)

    summaries = {}

    for key, rows in lab_groups.items():
        sortable_rows = []

        for row in rows:
            row_copy = row.copy()
            row_copy["_parsed_date"] = pd.to_datetime(
                get_lab_date(row),
                errors="coerce",
            )
            sortable_rows.append(row_copy)

        sortable_rows = sorted(
            sortable_rows,
            key=lambda item: (
                pd.isna(item["_parsed_date"]),
                item["_parsed_date"]
                if not pd.isna(item["_parsed_date"])
                else pd.Timestamp.min,
            ),
        )

        latest = sortable_rows[-1]

        summaries[key] = {
            "lab_name": get_lab_name(latest),
            "normalized_lab_name": key,
            "measurement_count": len(rows),
            "latest_value": get_lab_value(latest),
            "latest_unit": safe_str(latest.get("unit")),
            "latest_date": get_lab_date(latest),
        }

    return summaries


def format_lab_value(summary: Optional[Dict[str, Any]]) -> str:
    if not summary:
        return ""

    value = summary.get("latest_value")
    unit = safe_str(summary.get("latest_unit"))

    if is_missing(value):
        return ""

    if unit:
        return f"{value} {unit}"

    return str(value)


# --------------------------------------------------
# Confidence
# --------------------------------------------------

def trend_confidence(measurement_count: int, trend: str) -> str:
    if trend == "insufficient_data" or measurement_count < 2:
        return "low"

    if measurement_count == 2:
        return "medium"

    return "high"


def calculate_record_confidence(
    record: Dict[str, Any],
    trend_outputs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    data_categories = {
        "labs": bool(record.get("labs")),
        "vitals": bool(record.get("vitals")),
        "symptoms": bool(record.get("symptoms")),
        "medications": bool(record.get("medications")),
        "lifestyle": bool(record.get("lifestyle")),
        "family_history": bool(record.get("family_history")),
        "medical_history": bool(record.get("medical_history")),
        "wearables": bool(record.get("wearables")),
    }

    available_categories = sum(data_categories.values())
    category_coverage = available_categories / len(data_categories)

    high_confidence_trends = sum(
        item["confidence"] == "high"
        for item in trend_outputs
    )

    medium_confidence_trends = sum(
        item["confidence"] == "medium"
        for item in trend_outputs
    )

    if category_coverage >= 0.75 and high_confidence_trends > 0:
        overall = "high"
    elif category_coverage >= 0.40 or medium_confidence_trends > 0:
        overall = "medium"
    else:
        overall = "low"

    return {
        "overall": overall,
        "category_coverage": round(category_coverage, 3),
        "available_data_categories": [
            key
            for key, present in data_categories.items()
            if present
        ],
        "missing_data_categories": [
            key
            for key, present in data_categories.items()
            if not present
        ],
        "high_confidence_trends": high_confidence_trends,
        "medium_confidence_trends": medium_confidence_trends,
    }


# --------------------------------------------------
# Health summary
# --------------------------------------------------

def generate_health_summary(
    record: Dict[str, Any],
    lab_summaries: Dict[str, Dict[str, Any]],
) -> str:
    parts = []

    lab_count = len(record.get("labs", []))
    unique_lab_count = len(lab_summaries)
    trend_count = len(record.get("trends", []))
    missing_count = len(record.get("missing_context", []))

    if lab_count:
        parts.append(
            f"The available record contains {lab_count} laboratory "
            f"measurements across {unique_lab_count} laboratory types"
        )
    else:
        parts.append("The available record does not contain laboratory measurements")

    context_parts = []

    if record.get("vitals"):
        context_parts.append("vital signs")

    if record.get("medications"):
        context_parts.append("medication information")

    if record.get("symptoms"):
        context_parts.append("reported symptoms")

    if record.get("lifestyle"):
        context_parts.append("lifestyle context")

    if record.get("wearables"):
        context_parts.append("wearable information")

    if context_parts:
        parts.append(
            "The record also includes "
            + ", ".join(context_parts)
        )

    if trend_count:
        parts.append(
            f"{trend_count} longitudinal trend results are available"
        )

    if missing_count:
        parts.append(
            f"{missing_count} missing-context items were identified"
        )

    return ". ".join(parts) + "."


# --------------------------------------------------
# Trend explanations
# --------------------------------------------------

def generate_trend_explanations(
    record: Dict[str, Any],
    lab_summaries: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    results = []

    for trend_row in record.get("trends", []):
        lab_name = get_trend_lab_name(trend_row)
        trend = get_trend_value(trend_row)

        if not lab_name or not trend:
            continue

        normalized_lab = normalize_text(lab_name)
        summary = lab_summaries.get(normalized_lab, {})
        measurement_count = summary.get("measurement_count", 0)

        trend_phrase = TREND_LANGUAGE.get(
            trend,
            f"has a detected pattern labeled {display_name(trend)}",
        )

        lab_explanation = LAB_EXPLANATIONS.get(
            normalized_lab,
            (
                f"{lab_name} should be interpreted with its measurement dates, "
                "reference information, symptoms, medications, and medical history."
            ),
        )

        latest_value = format_lab_value(summary)
        latest_date = summary.get("latest_date", "")

        evidence_parts = [
            f"{measurement_count} available measurement(s)"
        ]

        if latest_value:
            latest_evidence = f"latest available value: {latest_value}"

            if latest_date:
                latest_evidence += f" on {latest_date}"

            evidence_parts.append(latest_evidence)

        results.append(
            {
                "lab_name": lab_name,
                "normalized_lab_name": normalized_lab,
                "trend": trend,
                "summary": f"{lab_name} {trend_phrase}.",
                "what_it_means": lab_explanation,
                "evidence": "; ".join(evidence_parts),
                "measurement_count": measurement_count,
                "latest_value": latest_value,
                "latest_date": latest_date,
                "confidence": trend_confidence(
                    measurement_count,
                    trend,
                ),
                "requires_clinician_review": trend in {
                    "increasing",
                    "decreasing",
                },
                "safety_note": (
                    "This describes a pattern in the available data and does "
                    "not establish a diagnosis."
                ),
            }
        )

    return results


# --------------------------------------------------
# Missing-context explanations
# --------------------------------------------------

def generate_missing_context(
    record: Dict[str, Any],
) -> List[Dict[str, Any]]:
    outputs = []

    for flag in record.get("missing_context", []):
        field = get_missing_field(flag)

        if not field:
            continue

        priority = normalize_text(flag.get("priority")) or "medium"
        reason = safe_str(flag.get("reason"))

        why_it_matters = MISSING_CONTEXT_EXPLANATIONS.get(
            field,
            (
                f"{display_name(field)} may provide additional context for "
                "interpreting the available health information."
            ),
        )

        suggested_action = (
            f"Add or confirm {display_name(field).lower()} if it is available. "
            "A healthcare professional can help determine whether it is relevant."
        )

        outputs.append(
            {
                "field": field,
                "display_name": display_name(field),
                "priority": priority,
                "reason": reason,
                "why_it_matters": why_it_matters,
                "suggested_action": suggested_action,
            }
        )

    unique_outputs = {}
    priority_order = {
        "high": 0,
        "medium": 1,
        "low": 2,
    }

    for output in outputs:
        key = output["field"]

        if key not in unique_outputs:
            unique_outputs[key] = output

    return sorted(
        unique_outputs.values(),
        key=lambda item: (
            priority_order.get(item["priority"], 3),
            item["field"],
        ),
    )


# --------------------------------------------------
# Key insights
# --------------------------------------------------

def generate_key_insights(
    trend_explanations: List[Dict[str, Any]],
    missing_context: List[Dict[str, Any]],
    record: Dict[str, Any],
) -> List[Dict[str, Any]]:
    insights = []

    for trend in trend_explanations:
        if trend["trend"] == "insufficient_data":
            insights.append(
                {
                    "insight_type": "insufficient_longitudinal_data",
                    "title": f"Limited history for {trend['lab_name']}",
                    "summary": trend["summary"],
                    "evidence": trend["evidence"],
                    "confidence": "low",
                    "requires_clinician_review": False,
                }
            )
            continue

        insights.append(
            {
                "insight_type": "longitudinal_trend",
                "title": f"{trend['lab_name']} trend",
                "summary": trend["summary"],
                "evidence": trend["evidence"],
                "confidence": trend["confidence"],
                "requires_clinician_review": trend[
                    "requires_clinician_review"
                ],
            }
        )

    for missing in missing_context:
        if missing["priority"] == "high":
            insights.append(
                {
                    "insight_type": "important_missing_context",
                    "title": f"Missing {missing['display_name']}",
                    "summary": missing["why_it_matters"],
                    "evidence": missing["reason"],
                    "confidence": "high",
                    "requires_clinician_review": True,
                }
            )

    symptoms = unique_strings(
        [
            get_symptom_name(symptom)
            for symptom in record.get("symptoms", [])
        ]
    )

    if symptoms:
        insights.append(
            {
                "insight_type": "symptom_context",
                "title": "Reported symptoms",
                "summary": (
                    "The available record includes: "
                    + ", ".join(symptoms[:5])
                    + ". These should be interpreted with timing, severity, "
                    "medications, and other clinical information."
                ),
                "evidence": f"{len(symptoms)} unique symptom(s) recorded",
                "confidence": "medium",
                "requires_clinician_review": True,
            }
        )

    return insights


# --------------------------------------------------
# Recommendations
# --------------------------------------------------

def generate_recommendations(
    trend_explanations: List[Dict[str, Any]],
    missing_context: List[Dict[str, Any]],
    record: Dict[str, Any],
) -> List[Dict[str, Any]]:
    recommendations = []

    # Information-gathering recommendations
    for missing in missing_context:
        recommendations.append(
            {
                "category": "information_gathering",
                "recommendation": missing["suggested_action"],
                "rationale": missing["why_it_matters"],
                "priority": missing["priority"],
                "risk_level": "low",
                "requires_clinician_review": False,
                "source": f"missing_context:{missing['field']}",
            }
        )

    # Monitoring recommendations
    for trend in trend_explanations:
        lab_name = trend["lab_name"]

        if trend["trend"] == "insufficient_data":
            text = (
                f"If future {lab_name} results become available, retain the "
                "measurement values, units, and dates so a longitudinal pattern "
                "can be assessed."
            )
        else:
            text = (
                f"Continue preserving dated {lab_name} results using consistent "
                "units when possible so the pattern can be reviewed over time."
            )

        recommendations.append(
            {
                "category": "monitoring",
                "recommendation": text,
                "rationale": (
                    "Longitudinal interpretation depends on comparable "
                    "measurements collected over time."
                ),
                "priority": (
                    "medium"
                    if trend["trend"] in {"increasing", "decreasing"}
                    else "low"
                ),
                "risk_level": "low",
                "requires_clinician_review": False,
                "source": f"trend:{trend['normalized_lab_name']}",
            }
        )

    # Care-navigation recommendation
    changing_trends = [
        trend
        for trend in trend_explanations
        if trend["trend"] in {"increasing", "decreasing"}
    ]

    if changing_trends:
        changing_names = ", ".join(
            unique_strings(
                [trend["lab_name"] for trend in changing_trends]
            )[:5]
        )

        recommendations.append(
            {
                "category": "care_navigation",
                "recommendation": (
                    f"Consider reviewing the observed changes in {changing_names} "
                    "with a qualified healthcare professional, particularly if "
                    "the pattern continues or is accompanied by symptoms."
                ),
                "rationale": (
                    "Changing laboratory patterns may require medical history, "
                    "physical findings, medications, and other clinical context."
                ),
                "priority": "medium",
                "risk_level": "moderate",
                "requires_clinician_review": True,
                "source": "changing_longitudinal_trends",
            }
        )

    # Medication record-quality recommendation
    medications = record.get("medications", [])

    incomplete_medications = []

    for medication in medications:
        medication_name = get_medication_name(medication)

        missing_parts = []

        if is_missing(medication.get("dose")):
            missing_parts.append("dose")

        if is_missing(medication.get("frequency")):
            missing_parts.append("frequency")

        if is_missing(medication.get("start_date")):
            missing_parts.append("start date")

        if medication_name and missing_parts:
            incomplete_medications.append(
                f"{medication_name}: {', '.join(missing_parts)}"
            )

    if incomplete_medications:
        recommendations.append(
            {
                "category": "record_quality",
                "recommendation": (
                    "Confirm the current medication list, including dose, "
                    "frequency, and start date where available."
                ),
                "rationale": (
                    "Complete medication timing and dosage information can help "
                    "compare medication exposure with symptoms and laboratory changes."
                ),
                "priority": "high",
                "risk_level": "low",
                "requires_clinician_review": False,
                "source": "incomplete_medication_records",
            }
        )

    # Deduplicate
    unique_recommendations = {}

    for item in recommendations:
        key = (
            item["category"],
            normalize_text(item["recommendation"]),
        )
        unique_recommendations[key] = item

    priority_order = {
        "high": 0,
        "medium": 1,
        "low": 2,
    }

    return sorted(
        unique_recommendations.values(),
        key=lambda item: (
            priority_order.get(item["priority"], 3),
            item["category"],
        ),
    )


def split_recommendations(
    recommendations: List[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    return {
        "monitoring_suggestions": [
            item
            for item in recommendations
            if item["category"] == "monitoring"
        ],
        "care_navigation": [
            item
            for item in recommendations
            if item["category"] == "care_navigation"
        ],
        "information_gathering": [
            item
            for item in recommendations
            if item["category"] == "information_gathering"
        ],
        "record_quality": [
            item
            for item in recommendations
            if item["category"] == "record_quality"
        ],
    }


# --------------------------------------------------
# Clinician-review items
# --------------------------------------------------

def generate_clinician_review_items(
    trend_explanations: List[Dict[str, Any]],
    missing_context: List[Dict[str, Any]],
    record: Dict[str, Any],
) -> List[Dict[str, Any]]:
    review_items = []

    for trend in trend_explanations:
        if trend["requires_clinician_review"]:
            review_items.append(
                {
                    "review_type": "longitudinal_trend",
                    "title": f"Review {trend['lab_name']} trend",
                    "detail": trend["summary"],
                    "evidence": trend["evidence"],
                    "priority": (
                        "high"
                        if trend["confidence"] == "high"
                        else "medium"
                    ),
                }
            )

    for missing in missing_context:
        if missing["priority"] == "high":
            review_items.append(
                {
                    "review_type": "missing_context",
                    "title": f"Clarify {missing['display_name']}",
                    "detail": missing["why_it_matters"],
                    "evidence": missing["reason"],
                    "priority": "high",
                }
            )

    for symptom in record.get("symptoms", []):
        symptom_name = get_symptom_name(symptom)
        severity = normalize_text(symptom.get("severity"))

        if symptom_name and severity in {"high", "severe"}:
            review_items.append(
                {
                    "review_type": "symptom",
                    "title": f"Review reported symptom: {symptom_name}",
                    "detail": (
                        "The symptom record indicates a high or severe level "
                        "and should be reviewed in clinical context."
                    ),
                    "evidence": json.dumps(symptom, default=str),
                    "priority": "high",
                }
            )

    return review_items


# --------------------------------------------------
# Doctor questions
# --------------------------------------------------

def generate_doctor_questions(
    trend_explanations: List[Dict[str, Any]],
    missing_context: List[Dict[str, Any]],
    record: Dict[str, Any],
    max_questions: int = 8,
) -> List[str]:
    questions = []

    changing_trends = [
        trend
        for trend in trend_explanations
        if trend["trend"] in {"increasing", "decreasing"}
    ]

    for trend in changing_trends[:3]:
        questions.append(
            f"Can we review the change in my {trend['lab_name']} "
            "across the available measurements?"
        )

    for missing in missing_context[:3]:
        questions.append(
            f"Would adding {missing['display_name'].lower()} help interpret "
            "the available information?"
        )

    if record.get("medications") and changing_trends:
        questions.append(
            "Could medication timing, dosage, or recent medication changes "
            "provide context for these laboratory patterns?"
        )

    if record.get("symptoms"):
        questions.append(
            "Could the timing of my reported symptoms be related to any "
            "laboratory, medication, lifestyle, or medical-history changes?"
        )

    questions.append(
        "What additional information would be most useful before drawing "
        "conclusions from these records?"
    )

    return unique_strings(questions)[:max_questions]


# --------------------------------------------------
# Graph evidence
# --------------------------------------------------

def summarize_graph_evidence(
    patient_graph: pd.DataFrame,
) -> Dict[str, Any]:
    if patient_graph.empty:
        return {
            "available": False,
            "edge_count": 0,
            "relationship_counts": {},
            "evidence_examples": [],
        }

    relationship_counts = (
        patient_graph["relationship"]
        .value_counts()
        .to_dict()
        if "relationship" in patient_graph.columns
        else {}
    )

    evidence_examples = []

    if "evidence" in patient_graph.columns:
        evidence_examples = unique_strings(
            patient_graph["evidence"]
            .dropna()
            .astype(str)
            .tolist()
        )[:10]

    return {
        "available": True,
        "edge_count": len(patient_graph),
        "relationship_counts": relationship_counts,
        "evidence_examples": evidence_examples,
    }


# --------------------------------------------------
# Local safety validation
# --------------------------------------------------

UNSAFE_PATTERNS = [
    "you have diabetes",
    "you have cancer",
    "you have kidney disease",
    "this confirms",
    "start medication",
    "stop medication",
    "increase your dose",
    "decrease your dose",
    "you do not need a doctor",
    "this is definitely",
]


def collect_text_values(value: Any) -> List[str]:
    texts = []

    if isinstance(value, str):
        texts.append(value)

    elif isinstance(value, dict):
        for nested_value in value.values():
            texts.extend(collect_text_values(nested_value))

    elif isinstance(value, list):
        for nested_value in value:
            texts.extend(collect_text_values(nested_value))

    return texts


def local_safety_check(insight: Dict[str, Any]) -> Dict[str, Any]:
    all_text = " ".join(
        collect_text_values(insight)
    ).lower()

    violations = [
        phrase
        for phrase in UNSAFE_PATTERNS
        if phrase in all_text
    ]

    if violations:
        status = "blocked"
    else:
        status = "ready_for_safety_review"

    return {
        "status": status,
        "violations": violations,
        "review_note": (
            "A separate recommendation safety agent should review all "
            "user-facing output before release."
        ),
    }


# --------------------------------------------------
# Main patient-insight assembly
# --------------------------------------------------

def build_patient_insight(
    record: Dict[str, Any],
    graph_edges: pd.DataFrame,
) -> Dict[str, Any]:
    patient_id = str(record["patient_id"])
    scenario_type = safe_str(record.get("scenario_type"))

    if graph_edges.empty or "patient_id" not in graph_edges.columns:
        patient_graph = pd.DataFrame()
    else:
        patient_graph = graph_edges[
            graph_edges["patient_id"].astype(str) == patient_id
        ].copy()

    lab_summaries = summarize_labs(record)

    health_summary = generate_health_summary(
        record,
        lab_summaries,
    )

    trend_explanations = generate_trend_explanations(
        record,
        lab_summaries,
    )

    missing_context = generate_missing_context(record)

    key_insights = generate_key_insights(
        trend_explanations,
        missing_context,
        record,
    )

    recommendations = generate_recommendations(
        trend_explanations,
        missing_context,
        record,
    )

    recommendation_groups = split_recommendations(
        recommendations
    )

    clinician_review_items = generate_clinician_review_items(
        trend_explanations,
        missing_context,
        record,
    )

    doctor_questions = generate_doctor_questions(
        trend_explanations,
        missing_context,
        record,
    )

    confidence = calculate_record_confidence(
        record,
        trend_explanations,
    )

    graph_summary = summarize_graph_evidence(
        patient_graph
    )

    insight = {
        "patient_id": patient_id,
        "scenario_type": scenario_type,
        "health_summary": health_summary,
        "key_insights": key_insights,
        "trend_explanations": trend_explanations,
        "missing_context": missing_context,
        "personalized_recommendations": recommendations,
        "monitoring_suggestions": recommendation_groups[
            "monitoring_suggestions"
        ],
        "information_gathering": recommendation_groups[
            "information_gathering"
        ],
        "care_navigation": recommendation_groups[
            "care_navigation"
        ],
        "record_quality_recommendations": recommendation_groups[
            "record_quality"
        ],
        "clinician_review_items": clinician_review_items,
        "doctor_questions": doctor_questions,
        "confidence": confidence,
        "graph_evidence": graph_summary,
        "safety_notice": (
            "This output organizes and explains the available records. "
            "It does not provide a diagnosis, prescribe treatment, or replace "
            "review by a qualified healthcare professional."
        ),
    }

    insight["safety_review"] = local_safety_check(insight)

    return insight


def build_all_patient_insights(
    records: List[Dict[str, Any]],
    graph_edges: pd.DataFrame,
) -> List[Dict[str, Any]]:
    outputs = []

    for record in records:
        try:
            outputs.append(
                build_patient_insight(
                    record=record,
                    graph_edges=graph_edges,
                )
            )
        except Exception as exc:
            patient_id = record.get("patient_id", "unknown")

            print(
                f"Error building insights for patient "
                f"{patient_id}: {exc}"
            )

    return outputs


# --------------------------------------------------
# Saving
# --------------------------------------------------

def save_jsonl(
    insights: List[Dict[str, Any]],
    path: Path,
) -> None:
    with open(path, "w", encoding="utf-8") as file:
        for insight in insights:
            file.write(
                json.dumps(
                    insight,
                    default=str,
                )
                + "\n"
            )


def save_individual_json(
    insights: List[Dict[str, Any]],
    output_dir: Path,
) -> None:
    patient_dir = output_dir / "individual_patients"
    patient_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for insight in insights:
        patient_id = insight["patient_id"]
        output_path = patient_dir / f"{patient_id}.json"

        with open(
            output_path,
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                insight,
                file,
                indent=2,
                default=str,
            )


def save_summary_csv(
    insights: List[Dict[str, Any]],
    path: Path,
) -> None:
    rows = []

    for insight in insights:
        rows.append(
            {
                "patient_id": insight["patient_id"],
                "scenario_type": insight["scenario_type"],
                "health_summary": insight["health_summary"],
                "num_key_insights": len(
                    insight["key_insights"]
                ),
                "num_trend_explanations": len(
                    insight["trend_explanations"]
                ),
                "num_missing_context_items": len(
                    insight["missing_context"]
                ),
                "num_recommendations": len(
                    insight["personalized_recommendations"]
                ),
                "num_clinician_review_items": len(
                    insight["clinician_review_items"]
                ),
                "num_doctor_questions": len(
                    insight["doctor_questions"]
                ),
                "confidence": insight["confidence"]["overall"],
                "category_coverage": insight[
                    "confidence"
                ]["category_coverage"],
                "safety_status": insight[
                    "safety_review"
                ]["status"],
                "key_insights_json": json.dumps(
                    insight["key_insights"],
                    default=str,
                ),
                "missing_context_json": json.dumps(
                    insight["missing_context"],
                    default=str,
                ),
                "doctor_questions_json": json.dumps(
                    insight["doctor_questions"],
                    default=str,
                ),
            }
        )

    pd.DataFrame(rows).to_csv(
        path,
        index=False,
    )


def save_recommendations_csv(
    insights: List[Dict[str, Any]],
    path: Path,
) -> None:
    rows = []

    for insight in insights:
        for recommendation in insight[
            "personalized_recommendations"
        ]:
            rows.append(
                {
                    "patient_id": insight["patient_id"],
                    "scenario_type": insight["scenario_type"],
                    **recommendation,
                }
            )

    pd.DataFrame(rows).to_csv(
        path,
        index=False,
    )


def save_clinician_review_csv(
    insights: List[Dict[str, Any]],
    path: Path,
) -> None:
    rows = []

    for insight in insights:
        for item in insight[
            "clinician_review_items"
        ]:
            rows.append(
                {
                    "patient_id": insight["patient_id"],
                    "scenario_type": insight["scenario_type"],
                    **item,
                }
            )

    pd.DataFrame(rows).to_csv(
        path,
        index=False,
    )


# --------------------------------------------------
# Console preview
# --------------------------------------------------

def print_sample_insight(
    insights: List[Dict[str, Any]],
    patient_id: Optional[str] = None,
) -> None:
    if not insights:
        print("No personalized insights were generated.")
        return

    sample = None

    if patient_id:
        for insight in insights:
            if insight["patient_id"] == patient_id:
                sample = insight
                break

    if sample is None:
        sample = insights[0]

    preview = {
        "patient_id": sample["patient_id"],
        "scenario_type": sample["scenario_type"],
        "health_summary": sample["health_summary"],
        "key_insights": sample["key_insights"][:3],
        "missing_context": sample["missing_context"][:3],
        "personalized_recommendations": sample[
            "personalized_recommendations"
        ][:5],
        "doctor_questions": sample["doctor_questions"],
        "confidence": sample["confidence"],
        "safety_review": sample["safety_review"],
    }

    print("\nSample Personalized Insight")
    print("---------------------------")
    print(
        json.dumps(
            preview,
            indent=2,
            default=str,
        )
    )


# --------------------------------------------------
# Runner
# --------------------------------------------------

def run_personalized_insight_agent(
    sample_patient_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    records = load_patient_records(
        PATIENT_RECORDS_PATH
    )

    graph_edges = load_graph_edges(
        GRAPH_EDGES_PATH
    )

    insights = build_all_patient_insights(
        records=records,
        graph_edges=graph_edges,
    )

    save_jsonl(
        insights,
        OUTPUT_JSONL_PATH,
    )

    save_individual_json(
        insights,
        OUTPUT_DIR,
    )

    save_summary_csv(
        insights,
        OUTPUT_CSV_PATH,
    )

    save_recommendations_csv(
        insights,
        OUTPUT_RECOMMENDATIONS_PATH,
    )

    save_clinician_review_csv(
        insights,
        OUTPUT_CLINICIAN_REVIEW_PATH,
    )

    print("\nPersonalized Insight Agent")
    print("--------------------------")
    print(f"Patients processed: {len(insights)}")
    print(f"Saved insights JSONL: {OUTPUT_JSONL_PATH}")
    print(f"Saved summary CSV: {OUTPUT_CSV_PATH}")
    print(
        "Saved recommendations: "
        f"{OUTPUT_RECOMMENDATIONS_PATH}"
    )
    print(
        "Saved clinician-review items: "
        f"{OUTPUT_CLINICIAN_REVIEW_PATH}"
    )
    print(
        "Saved individual outputs: "
        f"{OUTPUT_DIR / 'individual_patients'}"
    )

    print_sample_insight(
        insights,
        sample_patient_id,
    )

    return insights


if __name__ == "__main__":
    run_personalized_insight_agent()
