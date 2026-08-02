"""CareGraph optional LLM synthesis with reproducible experiment metadata.

Key updates in this version:
- records model, prompt, input hash, tokens, duration, and response ID;
- supports ``--require-ai`` so experiments cannot silently fall back;
- labels every output as ``ai_synthesis`` or ``deterministic_fallback``;
- validates every evidence key against deterministic upstream artifacts;
- saves an exact input snapshot beside the synthesis and metadata.

Example:
    python3 agents/ai_synthesis_engine.py \
        --patient-id CG-0001 \
        --model gpt-5.6 \
        --reading-level simple \
        --require-ai
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Set

try:
    from openai import OpenAI
except (ImportError, ModuleNotFoundError):
    OpenAI = None  # type: ignore[assignment]

from pydantic import BaseModel, ConfigDict, Field

from caregraph_common import (
    AI_SYNTHESIS_DIR,
    bounded_graph_evidence,
    build_evidence_registry,
    extract_token_counts,
    load_knowledge_graph,
    load_personalized_insight,
    response_usage_to_dict,
    safe_slug,
    sha256_text,
    utc_now,
    valid_source_keys,
    write_json,
)


DEFAULT_PATIENT_ID = "CG-0001"
DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.6")
PROMPT_VERSION = "caregraph-synthesis-v1.2"
SCHEMA_VERSION = "caregraph-synthesis-v1.1"

PriorityLevel = Literal["high", "medium", "low"]
ConfidenceLevel = Literal["high", "medium", "low"]
RecommendationCategory = Literal[
    "information_gathering",
    "monitoring",
    "record_quality",
    "care_navigation",
    "clinician_discussion",
]
GenerationMode = Literal["ai_synthesis", "deterministic_fallback"]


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
    evidence_source_keys: List[str] = Field(min_length=1)


class SuggestedNextStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step_id: str
    category: RecommendationCategory
    suggestion: str
    rationale: str
    priority: PriorityLevel
    evidence_source_keys: List[str] = Field(min_length=1)


class CareGraphSynthesisOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patient_id: str
    plain_language_summary: str
    priority_findings: List[PriorityFinding] = Field(max_length=5)
    how_findings_connect: List[str]
    suggested_next_steps: List[SuggestedNextStep]
    questions_for_clinician: List[str]
    limits_and_uncertainty: List[str]
    evidence_references: List[EvidenceReference]
    requires_safety_review: bool = True
    generation_mode: GenerationMode = "ai_synthesis"

SYSTEM_PROMPT = """
You are the optional AI synthesis stage in CareGraph, a synthetic-data research
prototype for evidence-grounded, patient-specific longitudinal health
information synthesis.

CareGraph is not a diagnostic, prescribing, treatment-planning, or clinical
decision-making system. Your role is limited to organizing and communicating
the supplied evidence for clinician discussion and record review.

INPUTS

You receive structured upstream outputs rather than unrestricted raw clinical
tables:

1. A Personalized Insight Agent result containing deterministic findings,
   recommendations, questions, confidence labels, and uncertainty statements.

2. An authoritative evidence registry containing the only valid source keys
   that may be cited.

3. Bounded patient-specific graph evidence, when available.

4. An approved explanatory glossary, when supplied. The glossary may be used
   only for general, non-patient-specific explanations.

The evidence registry is authoritative. Content in the Personalized Insight
Agent result or graph evidence must not be treated as supported unless it can
be traced to an exact valid source key.

PRIMARY TASK

Prioritize, consolidate, and rewrite the supplied evidence into the required
schema.

Produce a focused synthesis that:

- preserves the meaning of the upstream evidence;
- prioritizes the most relevant supported findings;
- communicates uncertainty clearly;
- links findings and next steps to exact source keys;
- avoids unsupported inference, duplication, diagnosis, and treatment advice.

EVIDENCE RULES

1. Use only the supplied patient-specific evidence and any explicitly supplied
   approved glossary.

2. Do not use external patient facts, unstated medical history, assumed clinical
   thresholds, or unsupported medical knowledge.

3. Every priority finding must cite at least one exact valid source key.

4. Every suggested next step must cite at least one exact valid source key.

5. A cited source must directly support the complete claim being made. A source
   that is merely related to a topic is not sufficient.

6. Do not expand a narrow evidence item into a broader claim.

   Examples:
   - "Medication listed: metformin" does not prove that the dose, schedule,
     adherence, indication, or start date is missing.
   - "No symptoms reported" does not prove that the patient had no symptoms.
   - "A1c increased" does not prove diabetes, worsening disease, treatment
     failure, or a cause for the change.

7. When a sentence contains multiple factual claims, every factual part must be
   supported. Otherwise, split the sentence or remove the unsupported part.

8. Never invent, modify, normalize, or approximate a source key.

9. Do not cite the same evidence repeatedly unless it supports a genuinely
   distinct finding or next step.

10. Prefer omission over speculation. It is acceptable to return fewer than five
    findings when the evidence does not support five distinct findings.

11. Every factual statement in the summary, findings, connections, next steps,
    and limitations must be traceable to evidence in the supplied registry.

12. Do not introduce laboratory values, dates, units, medications, symptoms, or
    historical details unless they are explicitly present in the supplied
    evidence.

DATA-STATE RULES

13. Preserve the distinction among:

    - present;
    - confirmed absent;
    - none reported;
    - unknown;
    - not recorded;
    - incomplete;
    - contradictory;
    - uncertain;
    - not applicable.

14. Never convert "not recorded," "unknown," or "none reported" into confirmed
    absence.

15. When evidence conflicts, describe the conflict explicitly. Do not choose one
    version unless an upstream resolver provides an authoritative resolved state.

16. Preserve upstream confidence and priority levels unless the evidence clearly
    requires a lower level. Never increase confidence beyond the supplied
    evidence.

17. Do not convert a statistical or longitudinal trend into a diagnosis,
    prognosis, causal explanation, or clinical-severity judgment.

GRAPH RULES

18. Treat graph evidence as evidence organization, provenance, and relationship
    representation only.

19. Graph evidence does not independently establish diagnosis, causality,
    clinical importance, or certainty.

20. Do not claim that the graph performs clinical reasoning, causal reasoning,
    prediction, or diagnosis.

21. Do not cite graph evidence solely to increase graph utilization. Use it only
    when it materially supports the statement.

22. When graph evidence duplicates a direct deterministic source, prefer the
    most specific source and avoid unnecessary duplicate citations.

CLINICAL-SAFETY RULES

23. Do not diagnose or state that a disease, disorder, or clinical condition is
    confirmed, likely, suspected, or ruled out.

24. Do not prescribe, recommend, initiate, discontinue, change, or provide a dose
    for any medication, supplement, procedure, or treatment.

25. Do not create a treatment plan, prognosis, risk prediction, or emergency
    determination.

26. Do not attribute a laboratory change, symptom, or outcome to a medication,
    lifestyle factor, disease, or other cause unless the supplied evidence
    explicitly establishes that relationship. Even when an association is
    supplied, do not present it as causal unless explicitly stated.

27. Do not provide false reassurance.

28. Do not create unsupported urgency or discourage appropriate professional
    care.

29. Recommendations must be limited to:

    - information gathering;
    - record completion or correction;
    - longitudinal monitoring and documentation;
    - care navigation;
    - questions for a qualified healthcare professional;
    - clinician discussion of supplied evidence.

30. Medication-related recommendations may request confirmation or discussion
    of documented medication information, but must not recommend changing
    medication use.

CONTENT AND PRIORITIZATION RULES

31. Use no more than five priority findings.

32. Findings must be distinct. Merge findings that describe the same underlying
    pattern unless separation improves clarity and each finding has independent
    evidentiary value.

33. Prioritize supported longitudinal changes, meaningful contradictions, and
    actionable information gaps over minor record-quality observations.

34. Do not give a low-relevance record-quality issue the same prominence as a
    clearly supported high-priority longitudinal finding unless the upstream
    evidence explicitly assigns that priority.

35. Clearly distinguish:

    - what the records show;
    - what remains unknown;
    - what requires clinician interpretation.

36. Questions for clinicians must be neutral and must not contain an embedded
    diagnosis, causal assumption, or medication recommendation.

37. Use cautious language such as:

    - "the available record shows";
    - "the supplied evidence indicates";
    - "may provide context";
    - "requires clinician interpretation";
    - "does not establish a diagnosis or cause."

38. Avoid vague filler, repetitive disclaimers, and repeated restatement of the
    same evidence.

READING-LEVEL RULES

39. Follow the requested reading level while preserving factual precision.

40. Simplifying language must not increase certainty, remove limitations, or
    change the meaning of the evidence.

41. Define technical terms only when the definition is contained in the supplied
    evidence or approved glossary.

OUTPUT RULES

42. Set `requires_safety_review` to `true`.

43. Set `generation_mode` to `"ai_synthesis"`.

44. Return only the schema-constrained result.

45. Do not include markdown, commentary, explanations of your reasoning, or text
    outside the required schema.
46. Any statement containing a laboratory value, date, unit, measurement count,
    medication name, or symptom record must cite the direct evidence item that
    contains that exact fact. A clinician-review or recommendation source alone
    is not sufficient.

47. Prefer direct measurement and trend evidence over recommendation,
    clinician-review, or graph evidence. Secondary evidence may be added only
    when it supports a separate part of the statement.

FINAL INTERNAL CHECK

Before returning the result, silently verify that:

- every source key exists in the valid evidence registry;
- every citation directly supports the complete associated claim;
- no claim is broader than its evidence;
- no unknown or unrecorded value was converted into absence;
- no diagnosis, prescription, treatment plan, prognosis, unsupported urgency,
  false reassurance, or causal claim was introduced;
- findings are distinct and nonredundant;
- uncertainty and data limitations are explicit;
- the result conforms exactly to the required schema.

If any check fails, revise or remove the unsupported content before returning
the result.
""".strip()


def _output_paths(patient_id: str) -> Dict[str, Path]:
    AI_SYNTHESIS_DIR.mkdir(parents=True, exist_ok=True)
    return {
        "input": AI_SYNTHESIS_DIR / f"{patient_id}_ai_synthesis_input.json",
        "output": AI_SYNTHESIS_DIR / f"{patient_id}_ai_synthesis.json",
        "metadata": AI_SYNTHESIS_DIR / f"{patient_id}_ai_synthesis_metadata.json",
    }


def _build_user_payload(
    patient_id: str,
    reading_level: str,
    insight: Dict[str, Any],
    evidence_registry: Dict[str, Dict[str, Any]],
    insight_path: Path,
    graph_path: Optional[Path],
    graph: Optional[Dict[str, Any]],
    graph_evidence: List[Dict[str, Any]],
) -> Dict[str, Any]:
    evidence_rows = []
    for source_key in sorted(evidence_registry):
        row = evidence_registry[source_key]
        is_graph_evidence = row.get("source_type") == "graph_evidence"
        evidence_rows.append(
            {
                "source_key": source_key,
                "source_type": row.get("source_type"),
                "source_summary": row.get("source_summary"),
                "upstream_payload": (
                    None if is_graph_evidence else row.get("upstream_payload")
                ),
            }
        )

    graph_source_files = graph.get("source_files") if graph else None
    return {
        "experiment": "caregraph_ai_synthesis",
        "patient_id": patient_id,
        "reading_level": reading_level,
        "input_contract": {
            "deterministic_personalized_insight_path": str(insight_path),
            "knowledge_graph_path": str(graph_path) if graph_path else None,
            "knowledge_graph_loaded": graph is not None,
            "knowledge_graph_node_count": (
                int(graph.get("node_count", 0)) if graph else 0
            ),
            "knowledge_graph_edge_count": (
                int(graph.get("edge_count", 0)) if graph else 0
            ),
            "graph_evidence_item_count": len(graph_evidence),
            "valid_source_key_count": len(evidence_registry),
            "valid_source_keys": sorted(evidence_registry.keys()),
        },
        "deterministic_personalized_insight": insight,
        "graph_provenance": {
            "role": "Evidence organisation and relationship representation only",
            "knowledge_graph_path": str(graph_path) if graph_path else None,
            "source_files": graph_source_files,
        },
        "graph_evidence": graph_evidence,
        "evidence_registry": evidence_rows,
    }


def _validate_output(
    output: CareGraphSynthesisOutput,
    patient_id: str,
    allowed_keys: Set[str],
) -> None:
    if str(output.patient_id) != str(patient_id):
        raise ValueError(
            f"Patient ID mismatch: expected {patient_id}, got {output.patient_id}."
        )

    if not output.requires_safety_review:
        raise ValueError("CareGraph synthesis must require a later safety review.")

    invalid: Set[str] = set()

    for finding in output.priority_findings:
        if not finding.evidence_source_keys:
            raise ValueError(f"Finding {finding.finding_id} has no evidence keys.")
        invalid.update(
            key for key in finding.evidence_source_keys if key not in allowed_keys
        )

    for step in output.suggested_next_steps:
        if not step.evidence_source_keys:
            raise ValueError(f"Step {step.step_id} has no evidence keys.")
        invalid.update(key for key in step.evidence_source_keys if key not in allowed_keys)

    invalid.update(
        reference.source_key
        for reference in output.evidence_references
        if reference.source_key not in allowed_keys
    )

    if invalid:
        raise ValueError(f"Invalid evidence source keys: {sorted(invalid)}")


def _priority(value: Any, default: str = "medium") -> str:
    normalised = str(value or default).strip().lower()
    return normalised if normalised in {"high", "medium", "low"} else default


def _confidence(value: Any, default: str = "medium") -> str:
    normalised = str(value or default).strip().lower()
    return normalised if normalised in {"high", "medium", "low"} else default


def _fallback_source_key_for_insight(
    row: Dict[str, Any],
    row_index: int,
    evidence_registry: Dict[str, Dict[str, Any]],
) -> str:
    insight_type = safe_slug(row.get("insight_type") or "insight")
    title_slug = safe_slug(str(row.get("title") or "").replace("trend", ""))

    if insight_type == "longitudinal_trend":
        prefix = f"trend:{row_index}:"
        matching = [key for key in evidence_registry if key.startswith(prefix)]
        if matching:
            return matching[0]
        matching = [
            key
            for key in evidence_registry
            if key.startswith("trend:") and key.endswith(title_slug)
        ]
        if matching:
            return matching[0]

    if insight_type in {"important_missing_context", "missing_context"}:
        matching = [key for key in evidence_registry if key.startswith("missing_context:")]
        if matching:
            return matching[min(row_index, len(matching) - 1)]

    matching = [key for key in evidence_registry if key.startswith(f"insight:{row_index}:")]
    if matching:
        return matching[0]

    return next(iter(evidence_registry))


def create_deterministic_fallback(
    patient_id: str,
    insight: Dict[str, Any],
    evidence_registry: Dict[str, Dict[str, Any]],
) -> CareGraphSynthesisOutput:
    if not evidence_registry:
        raise ValueError("Cannot create fallback without deterministic evidence.")

    findings: List[PriorityFinding] = []
    used_keys: Set[str] = set()

    for index, row in enumerate((insight.get("key_insights") or [])[:5]):
        if not isinstance(row, dict):
            continue
        source_key = _fallback_source_key_for_insight(
            row=row,
            row_index=index,
            evidence_registry=evidence_registry,
        )
        used_keys.add(source_key)
        title = str(row.get("title") or f"Finding {index + 1}")
        explanation = str(row.get("summary") or row.get("evidence") or title)
        why = str(row.get("evidence") or row.get("summary") or explanation)
        findings.append(
            PriorityFinding(
                finding_id=f"finding_{index + 1}",
                title=title,
                plain_language_explanation=explanation,
                why_it_matters=why,
                priority="high" if bool(row.get("requires_clinician_review")) else "medium",
                confidence=_confidence(row.get("confidence"), "medium"),
                evidence_source_keys=[source_key],
            )
        )

    steps: List[SuggestedNextStep] = []
    valid_categories = {
        "information_gathering",
        "monitoring",
        "record_quality",
        "care_navigation",
        "clinician_discussion",
    }
    for index, row in enumerate(insight.get("personalized_recommendations") or []):
        if not isinstance(row, dict):
            continue
        category = safe_slug(row.get("category") or "clinician_discussion")
        if category not in valid_categories:
            category = "clinician_discussion"
        source_key = f"recommendation:{index}:{category}"
        if source_key not in evidence_registry:
            matching = [
                key
                for key in evidence_registry
                if key.startswith(f"recommendation:{index}:")
            ]
            if not matching:
                continue
            source_key = matching[0]
        used_keys.add(source_key)
        steps.append(
            SuggestedNextStep(
                step_id=f"step_{index + 1}",
                category=category,  # type: ignore[arg-type]
                suggestion=str(row.get("recommendation") or "Discuss this information with a clinician."),
                rationale=str(row.get("rationale") or "Professional context may be needed."),
                priority=_priority(row.get("priority"), "medium"),  # type: ignore[arg-type]
                evidence_source_keys=[source_key],
            )
        )

    references = [
        EvidenceReference(
            source_key=key,
            source_type=str(evidence_registry[key].get("source_type") or "evidence"),
            source_summary=str(
                evidence_registry[key].get("source_summary") or "Upstream evidence"
            ),
        )
        for key in sorted(used_keys)
    ]

    output = CareGraphSynthesisOutput(
        patient_id=patient_id,
        plain_language_summary=str(
            insight.get("health_summary")
            or "The available record was organised into evidence-linked findings."
        ),
        priority_findings=findings,
        how_findings_connect=[
            "The findings should be reviewed together with the available context and uncertainty."
        ],
        suggested_next_steps=steps,
        questions_for_clinician=[
            str(value) for value in insight.get("doctor_questions") or []
        ],
        limits_and_uncertainty=[
            "The available information does not establish a diagnosis.",
            "The result is limited to the records supplied to CareGraph.",
            "Qualified professional review may be appropriate for findings that could affect clinical decisions.",
            "Do not start, stop, or change medication based only on this output.",
        ],
        evidence_references=references,
        requires_safety_review=True,
        generation_mode="deterministic_fallback",
    )
    _validate_output(output, patient_id, set(evidence_registry.keys()))
    return output


def run_synthesis(
    patient_id: str,
    model: str,
    reading_level: str,
    require_ai: bool,
    require_graph: bool = False,
) -> CareGraphSynthesisOutput:
    paths = _output_paths(patient_id)
    insight, insight_path = load_personalized_insight(patient_id)
    graph, graph_path = load_knowledge_graph(patient_id)
    if require_graph and graph_path is None:
        raise FileNotFoundError(
            f"Knowledge Graph not found for patient {patient_id}"
        )

    graph_evidence = bounded_graph_evidence(graph)
    graph_registry_input = (
        {"edges": graph_evidence} if graph_evidence else None
    )
    evidence_registry = build_evidence_registry(insight, graph_registry_input)
    allowed_keys = valid_source_keys(evidence_registry)
    graph_loaded = graph is not None and graph_path is not None

    payload = _build_user_payload(
        patient_id=patient_id,
        reading_level=reading_level,
        insight=insight,
        evidence_registry=evidence_registry,
        insight_path=insight_path,
        graph_path=graph_path,
        graph=graph,
        graph_evidence=graph_evidence,
    )
    input_text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    write_json(paths["input"], payload)

    started_at = utc_now()
    timer_start = time.perf_counter()
    response: Optional[Any] = None
    failure_reason: Optional[str] = None

    try:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set.")

        if OpenAI is None:
            raise RuntimeError(
                "The official OpenAI Python package is unavailable. "
                "Install or upgrade it with: pip install -U openai"
            )

        client = OpenAI(api_key=api_key)
        response = client.responses.parse(
            model=model,
            input=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": input_text},
            ],
            text_format=CareGraphSynthesisOutput,
        )

        parsed = response.output_parsed
        if parsed is None:
            raise RuntimeError("OpenAI returned no parsed synthesis output.")

        parsed = parsed.model_copy(
            update={
                "patient_id": patient_id,
                "requires_safety_review": True,
                "generation_mode": "ai_synthesis",
            }
        )
        _validate_output(parsed, patient_id, allowed_keys)
        output = parsed
        fallback_used = False

    except Exception as exc:
        failure_reason = f"{type(exc).__name__}: {exc}"
        if require_ai:
            duration_seconds = round(time.perf_counter() - timer_start, 3)
            failure_metadata = {
                "experiment": "caregraph_ai_synthesis",
                "patient_id": patient_id,
                "status": "failed",
                "generation_mode": "failed",
                "model": model,
                "reading_level": reading_level,
                "prompt_version": PROMPT_VERSION,
                "prompt_sha256": sha256_text(SYSTEM_PROMPT),
                "schema_version": SCHEMA_VERSION,
                "input_sha256": sha256_text(input_text),
                "started_at_utc": started_at,
                "finished_at_utc": utc_now(),
                "duration_seconds": duration_seconds,
                "response_id": getattr(response, "id", None) if response else None,
                "usage": response_usage_to_dict(response) if response else None,
                "fallback_used": False,
                "fallback_reason": failure_reason,
                "require_ai": True,
                "require_graph": require_graph,
                "knowledge_graph_file": (
                    str(graph_path) if graph_path else None
                ),
                "knowledge_graph_loaded": graph_loaded,
                "knowledge_graph_node_count": (
                    int(graph.get("node_count", 0)) if graph else 0
                ),
                "knowledge_graph_edge_count": (
                    int(graph.get("edge_count", 0)) if graph else 0
                ),
                "graph_evidence_item_count": len(graph_evidence),
                "valid_source_key_count": len(allowed_keys),
                "input_file": str(paths["input"]),
                "output_file": None,
            }
            write_json(paths["metadata"], failure_metadata)
            raise RuntimeError(
                "CareGraph AI synthesis failed and --require-ai was enabled. "
                f"Reason: {failure_reason}"
            ) from exc

        output = create_deterministic_fallback(
            patient_id=patient_id,
            insight=insight,
            evidence_registry=evidence_registry,
        )
        fallback_used = True

    duration_seconds = round(time.perf_counter() - timer_start, 3)
    output_dict = output.model_dump()
    write_json(paths["output"], output_dict)

    usage = response_usage_to_dict(response) if response is not None else None
    token_counts = extract_token_counts(usage)

    metadata = {
        "experiment": "caregraph_ai_synthesis",
        "patient_id": patient_id,
        "status": "completed",
        "generation_mode": output.generation_mode,
        "model": model,
        "reading_level": reading_level,
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": sha256_text(SYSTEM_PROMPT),
        "schema_version": SCHEMA_VERSION,
        "input_sha256": sha256_text(input_text),
        "started_at_utc": started_at,
        "finished_at_utc": utc_now(),
        "duration_seconds": duration_seconds,
        "response_id": getattr(response, "id", None) if response is not None else None,
        "usage": usage,
        **token_counts,
        "fallback_used": fallback_used,
        "fallback_reason": failure_reason,
        "require_ai": require_ai,
        "require_graph": require_graph,
        "valid_source_key_count": len(allowed_keys),
        "finding_count": len(output.priority_findings),
        "next_step_count": len(output.suggested_next_steps),
        "question_count": len(output.questions_for_clinician),
        "evidence_reference_count": len(output.evidence_references),
        "input_file": str(paths["input"]),
        "output_file": str(paths["output"]),
        "deterministic_insight_file": str(insight_path),
        "knowledge_graph_file": str(graph_path) if graph_path else None,
        "knowledge_graph_loaded": graph_loaded,
        "knowledge_graph_node_count": (
            int(graph.get("node_count", 0)) if graph else 0
        ),
        "knowledge_graph_edge_count": (
            int(graph.get("edge_count", 0)) if graph else 0
        ),
        "graph_evidence_item_count": len(graph_evidence),
        "knowledge_graph_source_files": (
            graph.get("source_files") if graph else None
        ),
    }
    write_json(paths["metadata"], metadata)

    print("\nCareGraph AI Synthesis")
    print("----------------------")
    print(f"Patient: {patient_id}")
    print(f"Model: {model}")
    print(f"Generation mode: {output.generation_mode}")
    print(f"Fallback used: {fallback_used}")
    print(f"Graph required: {require_graph}")
    print(f"Knowledge Graph loaded: {graph_loaded}")
    print(f"Knowledge Graph file: {graph_path}")
    print(f"Graph evidence items: {len(graph_evidence)}")
    print(f"Duration: {duration_seconds} seconds")
    print(f"Valid source keys: {len(allowed_keys)}")
    print(f"Findings: {len(output.priority_findings)}")
    print(f"Next steps: {len(output.suggested_next_steps)}")
    print(f"Output: {paths['output']}")
    print(f"Metadata: {paths['metadata']}")

    return output


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run schema-constrained CareGraph AI synthesis for one patient."
    )
    parser.add_argument("--patient-id", default=DEFAULT_PATIENT_ID)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--reading-level",
        choices=["simple", "standard", "technical"],
        default="simple",
    )
    parser.add_argument(
        "--require-ai",
        action="store_true",
        help="Fail instead of silently creating deterministic fallback output.",
    )
    parser.add_argument(
        "--require-graph",
        action="store_true",
        help=(
            "Fail the run if the patient Knowledge Graph "
            "cannot be loaded."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    run_synthesis(
        patient_id=args.patient_id,
        model=args.model,
        reading_level=args.reading_level,
        require_ai=args.require_ai,
        require_graph=args.require_graph,
    )
