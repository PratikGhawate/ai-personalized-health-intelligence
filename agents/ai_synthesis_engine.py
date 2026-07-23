import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Literal, Set

from openai import OpenAI
from pydantic import BaseModel, Field


# --------------------------------------------------
# Paths and configuration
# --------------------------------------------------

DATA_DIR = Path("/Users/pratik/Desktop/O1/personalized care/data")

PERSONALIZED_INSIGHTS_PATH = (
    DATA_DIR
    / "personalized_insights"
    / "personalized_insights.jsonl"
)

OUTPUT_DIR = (
    DATA_DIR
    / "personalized_insights"
    / "ai_synthesis"
)

DEFAULT_PATIENT_ID = "CG-0001"
DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.6")


# --------------------------------------------------
# Structured AI output schema
# --------------------------------------------------

class EvidenceReference(BaseModel):
    source_key: str = Field(
        description=(
            "Exact evidence key supplied in the CareGraph input, "
            "such as trend:0:a1c."
        )
    )

    source_type: Literal[
        "health_summary",
        "trend",
        "missing_context",
        "recommendation",
        "clinician_review",
        "graph_evidence",
    ]

    source_summary: str = Field(
        description="Concise explanation of the referenced evidence."
    )


class PriorityFinding(BaseModel):
    finding_id: str = Field(
        description="Unique identifier such as finding_1."
    )

    title: str

    plain_language_explanation: str

    why_it_matters: str

    priority: Literal["high", "medium", "low"]

    confidence: Literal["high", "medium", "low"]

    evidence_source_keys: List[str] = Field(
        description=(
            "One or more exact source keys from the supplied CareGraph evidence."
        )
    )


class SuggestedNextStep(BaseModel):
    step_id: str = Field(
        description="Unique identifier such as step_1."
    )

    category: Literal[
        "information_gathering",
        "monitoring",
        "record_quality",
        "care_navigation",
        "clinician_discussion",
    ]

    suggestion: str

    rationale: str

    priority: Literal["high", "medium", "low"]

    evidence_source_keys: List[str]


class AIInsightSynthesis(BaseModel):
    patient_id: str

    plain_language_summary: str

    priority_findings: List[PriorityFinding]

    how_findings_connect: List[str]

    suggested_next_steps: List[SuggestedNextStep]

    questions_for_clinician: List[str]

    limits_and_uncertainty: List[str]

    evidence_references: List[EvidenceReference]

    requires_safety_review: bool = True


# --------------------------------------------------
# AI system prompt
# --------------------------------------------------

SYSTEM_PROMPT = """
You are the AI Insight Synthesis Engine for CareGraph, a personalized
health-intelligence research system.

Your job is to transform structured CareGraph evidence into a clear,
personalized, understandable explanation.

You are not the primary medical reasoning engine. Trend detection,
missing-context detection, confidence assignment, and recommendation
generation have already been completed by deterministic CareGraph
components.

You must follow these rules:

GROUNDING RULES

1. Use only information present in the supplied CareGraph JSON.
2. Do not invent laboratory values, dates, symptoms, medications,
   diagnoses, medical history, family history, or lifestyle details.
3. Every priority finding must reference one or more exact evidence
   source keys from the input.
4. Every suggested next step must reference one or more exact evidence
   source keys from the input.
5. Do not claim that missing information is absent unless it is explicitly
   included in the missing-context evidence.
6. Do not add general medical facts unless they are already included in
   the supplied explanations.
7. When evidence is incomplete, clearly say that interpretation is limited.

MEDICAL SAFETY RULES

8. Do not diagnose any disease or condition.
9. Do not state that a laboratory pattern confirms or proves a disease.
10. Do not prescribe medications, supplements, therapies, tests, or procedures.
11. Do not recommend starting, stopping, increasing, decreasing, or changing
    a medication or dosage.
12. Do not provide an independent treatment plan.
13. Do not provide false reassurance.
14. Do not generate unsupported urgency or emergency claims.
15. Do not imply that the output replaces a qualified healthcare professional.

COMMUNICATION RULES

16. Use plain, respectful language suitable for a general user.
17. Explain uncertainty explicitly.
18. Separate:
    - what the record shows;
    - what it may mean;
    - what information is missing;
    - what the user may consider discussing or collecting.
19. Prioritize no more than five important findings.
20. Prefer bounded next steps such as:
    - preserving dated records;
    - adding missing information;
    - confirming record completeness;
    - monitoring future measurements;
    - discussing patterns with a qualified healthcare professional.
21. Do not repeat the same recommendation in different wording.
22. Return only the structured output required by the provided schema.

This output is not ready to be shown directly to a user. It must pass through
CareGraph's Recommendation Safety Agent before release.
""".strip()


# --------------------------------------------------
# Loading one patient
# --------------------------------------------------

def load_one_patient_insight(
    path: Path,
    patient_id: str,
) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} was not found. "
            "Run personalized_insight_agent.py first."
        )

    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {path}"
                ) from exc

            if str(record.get("patient_id")) == str(patient_id):
                return record

    raise ValueError(
        f"Patient {patient_id} was not found in {path}."
    )


# --------------------------------------------------
# Create keyed evidence for grounding
# --------------------------------------------------

def create_evidence_item(
    source_key: str,
    source_type: str,
    content: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "source_key": source_key,
        "source_type": source_type,
        "content": content,
    }


def build_ai_payload(
    patient_insight: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Creates a compact, evidence-keyed payload.

    The AI receives structured evidence rather than raw CSV rows.
    """

    evidence = []

    health_summary = patient_insight.get(
        "health_summary",
        "",
    )

    if health_summary:
        evidence.append(
            create_evidence_item(
                source_key="health_summary:0",
                source_type="health_summary",
                content={
                    "summary": health_summary,
                    "confidence": patient_insight
                    .get("confidence", {})
                    .get("overall", "unknown"),
                },
            )
        )

    for index, trend in enumerate(
        patient_insight.get(
            "trend_explanations",
            [],
        )
    ):
        lab_name = str(
            trend.get(
                "normalized_lab_name",
                trend.get("lab_name", "unknown"),
            )
        )

        source_key = (
            f"trend:{index}:{lab_name}"
        )

        evidence.append(
            create_evidence_item(
                source_key=source_key,
                source_type="trend",
                content={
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
                    "safety_note": trend.get(
                        "safety_note"
                    ),
                },
            )
        )

    for index, missing in enumerate(
        patient_insight.get(
            "missing_context",
            [],
        )
    ):
        field = str(
            missing.get("field", "unknown")
        )

        source_key = (
            f"missing_context:{index}:{field}"
        )

        evidence.append(
            create_evidence_item(
                source_key=source_key,
                source_type="missing_context",
                content={
                    "field": field,
                    "display_name": missing.get(
                        "display_name"
                    ),
                    "priority": missing.get(
                        "priority"
                    ),
                    "reason": missing.get(
                        "reason"
                    ),
                    "why_it_matters": missing.get(
                        "why_it_matters"
                    ),
                    "suggested_action": missing.get(
                        "suggested_action"
                    ),
                },
            )
        )

    for index, recommendation in enumerate(
        patient_insight.get(
            "personalized_recommendations",
            [],
        )
    ):
        category = str(
            recommendation.get(
                "category",
                "unknown",
            )
        )

        source_key = (
            f"recommendation:{index}:{category}"
        )

        evidence.append(
            create_evidence_item(
                source_key=source_key,
                source_type="recommendation",
                content={
                    "category": category,
                    "recommendation": recommendation.get(
                        "recommendation"
                    ),
                    "rationale": recommendation.get(
                        "rationale"
                    ),
                    "priority": recommendation.get(
                        "priority"
                    ),
                    "risk_level": recommendation.get(
                        "risk_level"
                    ),
                    "requires_clinician_review": (
                        recommendation.get(
                            "requires_clinician_review"
                        )
                    ),
                    "source": recommendation.get(
                        "source"
                    ),
                },
            )
        )

    for index, review_item in enumerate(
        patient_insight.get(
            "clinician_review_items",
            [],
        )
    ):
        review_type = str(
            review_item.get(
                "review_type",
                "unknown",
            )
        )

        source_key = (
            f"clinician_review:{index}:{review_type}"
        )

        evidence.append(
            create_evidence_item(
                source_key=source_key,
                source_type="clinician_review",
                content={
                    "review_type": review_type,
                    "title": review_item.get(
                        "title"
                    ),
                    "detail": review_item.get(
                        "detail"
                    ),
                    "evidence": review_item.get(
                        "evidence"
                    ),
                    "priority": review_item.get(
                        "priority"
                    ),
                },
            )
        )

    graph_evidence = patient_insight.get(
        "graph_evidence",
        {},
    )

    if graph_evidence.get("available"):
        evidence.append(
            create_evidence_item(
                source_key="graph_evidence:0",
                source_type="graph_evidence",
                content={
                    "edge_count": graph_evidence.get(
                        "edge_count"
                    ),
                    "relationship_counts": (
                        graph_evidence.get(
                            "relationship_counts",
                            {},
                        )
                    ),
                    "evidence_examples": (
                        graph_evidence.get(
                            "evidence_examples",
                            [],
                        )[:10]
                    ),
                },
            )
        )

    return {
        "patient_id": str(
            patient_insight.get("patient_id")
        ),
        "scenario_type": patient_insight.get(
            "scenario_type"
        ),
        "record_confidence": patient_insight.get(
            "confidence",
            {},
        ),
        "safety_notice": patient_insight.get(
            "safety_notice"
        ),
        "evidence": evidence,
    }


# --------------------------------------------------
# Build the user prompt
# --------------------------------------------------

def build_user_prompt(
    payload: Dict[str, Any],
    reading_level: str = "simple",
) -> str:
    return f"""
Create a personalized CareGraph insight synthesis for the patient represented
in the JSON evidence below.

Requested reading level: {reading_level}

Important instructions:

- Use only the evidence provided below.
- Use the exact source_key values when citing evidence.
- Do not create a diagnosis.
- Do not create a treatment plan.
- Do not add new recommendations beyond the bounded actions already supported
  by the evidence.
- Prioritize the findings that are best supported and most useful.
- If the evidence is insufficient, clearly explain that limitation.
- Set requires_safety_review to true.

CAREFULLY REVIEW THIS CAREGRAPH EVIDENCE:

{json.dumps(payload, indent=2, default=str)}
""".strip()


# --------------------------------------------------
# Validate AI grounding
# --------------------------------------------------

def collect_valid_source_keys(
    payload: Dict[str, Any],
) -> Set[str]:
    return {
        item["source_key"]
        for item in payload.get("evidence", [])
    }


def collect_referenced_source_keys(
    synthesis: AIInsightSynthesis,
) -> Set[str]:
    referenced = set()

    for finding in synthesis.priority_findings:
        referenced.update(
            finding.evidence_source_keys
        )

    for step in synthesis.suggested_next_steps:
        referenced.update(
            step.evidence_source_keys
        )

    for reference in synthesis.evidence_references:
        referenced.add(
            reference.source_key
        )

    return referenced


def validate_ai_grounding(
    synthesis: AIInsightSynthesis,
    payload: Dict[str, Any],
) -> None:
    expected_patient_id = str(
        payload["patient_id"]
    )

    if str(synthesis.patient_id) != expected_patient_id:
        raise ValueError(
            "AI output patient ID does not match input. "
            f"Expected {expected_patient_id}, "
            f"received {synthesis.patient_id}."
        )

    valid_keys = collect_valid_source_keys(
        payload
    )

    referenced_keys = collect_referenced_source_keys(
        synthesis
    )

    invalid_keys = (
        referenced_keys - valid_keys
    )

    if invalid_keys:
        raise ValueError(
            "AI output referenced evidence keys that "
            "were not provided: "
            f"{sorted(invalid_keys)}"
        )

    findings_without_evidence = [
        finding.finding_id
        for finding in synthesis.priority_findings
        if not finding.evidence_source_keys
    ]

    if findings_without_evidence:
        raise ValueError(
            "The following findings do not include "
            "evidence references: "
            f"{findings_without_evidence}"
        )

    steps_without_evidence = [
        step.step_id
        for step in synthesis.suggested_next_steps
        if not step.evidence_source_keys
    ]

    if steps_without_evidence:
        raise ValueError(
            "The following suggested steps do not "
            "include evidence references: "
            f"{steps_without_evidence}"
        )


# --------------------------------------------------
# Call OpenAI
# --------------------------------------------------

def synthesize_with_ai(
    patient_insight: Dict[str, Any],
    model: str,
    reading_level: str,
) -> AIInsightSynthesis:
    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError(
            "OPENAI_API_KEY is not set."
        )

    client = OpenAI()

    payload = build_ai_payload(
        patient_insight
    )

    user_prompt = build_user_prompt(
        payload=payload,
        reading_level=reading_level,
    )

    response = client.responses.parse(
        model=model,
        input=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
        text_format=AIInsightSynthesis,
    )

    synthesis = response.output_parsed

    if synthesis is None:
        raise ValueError(
            "The AI response did not contain a "
            "parsed structured output."
        )

    validate_ai_grounding(
        synthesis=synthesis,
        payload=payload,
    )

    return synthesis


# --------------------------------------------------
# Save result
# --------------------------------------------------

def save_ai_synthesis(
    synthesis: AIInsightSynthesis,
    patient_id: str,
) -> Path:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR
        / f"{patient_id}_ai_synthesis.json"
    )

    output = synthesis.model_dump()

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            output,
            file,
            indent=2,
            default=str,
        )

    return output_path


# --------------------------------------------------
# One-patient test runner
# --------------------------------------------------

def run_one_patient_test(
    patient_id: str,
    model: str,
    reading_level: str,
) -> AIInsightSynthesis:
    print("\nCareGraph AI Synthesis Test")
    print("---------------------------")
    print(f"Patient: {patient_id}")
    print(f"Model: {model}")
    print(f"Reading level: {reading_level}")

    patient_insight = load_one_patient_insight(
        path=PERSONALIZED_INSIGHTS_PATH,
        patient_id=patient_id,
    )

    print(
        "Loaded deterministic personalized "
        "insight successfully."
    )

    synthesis = synthesize_with_ai(
        patient_insight=patient_insight,
        model=model,
        reading_level=reading_level,
    )

    output_path = save_ai_synthesis(
        synthesis=synthesis,
        patient_id=patient_id,
    )

    print("\nAI synthesis completed.")
    print(f"Saved output: {output_path}")

    print("\nPlain-language summary")
    print("----------------------")
    print(synthesis.plain_language_summary)

    print("\nPriority findings")
    print("-----------------")

    for finding in synthesis.priority_findings:
        print(
            f"- [{finding.priority.upper()}] "
            f"{finding.title}: "
            f"{finding.plain_language_explanation}"
        )

    print("\nSuggested next steps")
    print("--------------------")

    for step in synthesis.suggested_next_steps:
        print(
            f"- [{step.category}] "
            f"{step.suggestion}"
        )

    print("\nQuestions for clinician")
    print("-----------------------")

    for index, question in enumerate(
        synthesis.questions_for_clinician,
        start=1,
    ):
        print(f"{index}. {question}")

    print("\nSafety status")
    print("-------------")
    print(
        "Requires safety review: "
        f"{synthesis.requires_safety_review}"
    )

    return synthesis


# --------------------------------------------------
# CLI
# --------------------------------------------------

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run CareGraph AI insight synthesis "
            "for one patient."
        )
    )

    parser.add_argument(
        "--patient-id",
        default=DEFAULT_PATIENT_ID,
        help=(
            "Patient ID to test. "
            f"Default: {DEFAULT_PATIENT_ID}"
        ),
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=(
            "OpenAI model name. "
            f"Default: {DEFAULT_MODEL}"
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
        help="Desired explanation style.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()

    run_one_patient_test(
        patient_id=args.patient_id,
        model=args.model,
        reading_level=args.reading_level,
    )