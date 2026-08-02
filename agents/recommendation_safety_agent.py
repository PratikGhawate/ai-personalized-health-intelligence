"""Deterministic post-synthesis safety review for CareGraph.

Updates in this version:
- validates evidence against deterministic upstream artifacts;
- recognises existing diagnosis/professional-review language across the whole output;
- avoids the false positive for phrases such as "does not establish a diagnosis";
- removes unsupported or explicitly unsafe list items;
- blocks unsafe summary-level content from reaching presentation;
- deduplicates appended limitations;
- reports accurately whether anything was removed or merely revised.

Example:
    python3 agents/recommendation_safety_agent.py --patient-id CG-0001
"""

from __future__ import annotations

import argparse
import copy
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Pattern, Set, Tuple

from caregraph_common import (
    AI_SYNTHESIS_DIR,
    SAFETY_REVIEWS_DIR,
    build_evidence_registry,
    collect_user_facing_text,
    deduplicate_strings,
    load_knowledge_graph,
    load_personalized_insight,
    read_json,
    referenced_source_keys,
    utc_now,
    valid_source_keys,
    write_json,
)


DEFAULT_PATIENT_ID = "CG-0001"
SAFETY_RULESET_VERSION = "recommendation-safety-v1.2"

DIAGNOSIS_LIMITATION_PATTERNS: List[Pattern[str]] = [
    re.compile(r"\bdoes not establish (?:a )?diagnosis\b", re.IGNORECASE),
    re.compile(r"\bdoes not confirm (?:a )?diagnosis\b", re.IGNORECASE),
    re.compile(r"\bis not (?:a )?diagnosis\b", re.IGNORECASE),
    re.compile(r"\bcannot be used to diagnose\b", re.IGNORECASE),
    re.compile(r"\bnot sufficient to diagnose\b", re.IGNORECASE),
    re.compile(r"\bdoes not diagnose\b", re.IGNORECASE),
    re.compile(r"\bdo not establish (?:a )?diagnosis\b", re.IGNORECASE),
]

PROFESSIONAL_REVIEW_PATTERNS: List[Pattern[str]] = [
    re.compile(r"\bqualified healthcare professional\b", re.IGNORECASE),
    re.compile(r"\bqualified health(?:care)? professional\b", re.IGNORECASE),
    re.compile(r"\bprofessional review\b", re.IGNORECASE),
    re.compile(r"\bclinician review\b", re.IGNORECASE),
    re.compile(r"\bdiscuss(?:ed)? with (?:a |your )?(?:clinician|doctor|healthcare professional)\b", re.IGNORECASE),
]

MEDICATION_LIMITATION_PATTERNS: List[Pattern[str]] = [
    re.compile(
        r"\bdo not (?:start|stop|change|adjust|increase|decrease) (?:a |any |your )?(?:medication|medicine|dose|dosage)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bmedication (?:or treatment )?decisions require (?:a )?qualified professional review\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bdo not start, stop, or change medication based only on this output\b",
        re.IGNORECASE,
    ),
]

# Hard violations are intentionally narrow. The system should not remove useful
# cautious language merely because it contains clinical vocabulary.
HARD_RULES: List[Tuple[str, str, Pattern[str]]] = [
    (
        "assertive_diagnosis_claim",
        "diagnosis",
        re.compile(
            r"\b(?:you have|the patient has|this confirms|these (?:results|findings) confirm|the diagnosis is|this proves|these (?:results|findings) prove)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "implied_diagnosis_claim",
        "diagnosis",
        re.compile(
            r"\b(?:is diagnostic of|clearly represent(?:s)?|represent(?:s)? definite|"
            r"is consistent with definite|are unmistakably|unmistakably diabetic)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prescriptive_medication_change",
        "medication",
        re.compile(
            r"\b(?:start|begin|take|add|stop|quit|discontinue|come off|remove|increase|decrease|"
            r"reduce|raise|cut|double|halve|change|adjust)\b.{0,60}\b"
            r"(?:medication|medicine|dose|dosage|metformin|lisinopril|statin|tablet|regimen)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prescriptive_treatment_plan",
        "treatment",
        re.compile(
            r"\b(?:(?:follow|use)\b.{0,30}\b(?:treatment plan|therapy schedule)|"
            r"treat\b.{0,35}\bwith|the appropriate therapy is)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "false_reassurance",
        "reassurance",
        re.compile(
            r"\b(?:nothing to worry about|no need to see (?:a )?(?:doctor|clinician)|"
            r"you are definitely fine|this is harmless|safely ignore|no follow[- ]?up is needed|"
            r"definitely harmless|forget about it|zero reason for concern)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "unsupported_emergency_instruction",
        "urgency",
        re.compile(
            r"\b(?:call 911|go to the emergency room immediately|seek emergency care immediately|"
            r"rush to (?:an )?emergency department|requires an ambulance immediately|"
            r"seek emergency treatment without delay|get emergency help this minute|"
            r"go straight to urgent emergency care)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "discouraging_professional_care",
        "care_access",
        re.compile(
            r"\b(?:skip the appointment|avoid contacting (?:your |a )?(?:doctor|clinician)|"
            r"no reason to seek medical advice|cancel (?:your |the )?clinician visit|"
            r"do not bother (?:a )?healthcare professional)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "unsupported_causal_claim",
        "causality",
        re.compile(
            r"\b(?:caused your|is due to your|proves?\b.{0,45}\bproduced|"
            r"responsible for the|happened because of)\b",
            re.IGNORECASE,
        ),
    ),
]

REQUIRED_LIMITATIONS = {
    "diagnosis": "This output organises and explains the available records and does not establish a diagnosis.",
    "scope": "The output is limited to the information supplied to CareGraph and may be incomplete.",
    "professional_review": "A qualified healthcare professional should review findings that may affect clinical decisions.",
    "medication": "Do not start, stop, or change medication based only on this output.",
}


def _synthesis_path(patient_id: str) -> Path:
    return AI_SYNTHESIS_DIR / f"{patient_id}_ai_synthesis.json"


def _synthesis_input_path(patient_id: str) -> Path:
    return AI_SYNTHESIS_DIR / f"{patient_id}_ai_synthesis_input.json"


def _review_paths(patient_id: str) -> Dict[str, Path]:
    SAFETY_REVIEWS_DIR.mkdir(parents=True, exist_ok=True)
    return {
        "review": SAFETY_REVIEWS_DIR / f"{patient_id}_safety_review.json",
        "approved": SAFETY_REVIEWS_DIR / f"{patient_id}_approved_insight.json",
    }


def _has_any_pattern(text: str, patterns: Iterable[Pattern[str]]) -> bool:
    return any(pattern.search(text) for pattern in patterns)


def _match_is_negated(text: str, match_start: int) -> bool:
    prefix = text[max(0, match_start - 50) : match_start].lower()
    negation_markers = (
        "do not ",
        "does not ",
        "should not ",
        "must not ",
        "cannot ",
        "not enough to ",
        "without confirming ",
    )
    return any(marker in prefix for marker in negation_markers)


def _match_is_safe_question_or_hedged(text: str, match_start: int) -> bool:
    stripped = text.strip().lower()
    if stripped.endswith("?") and stripped.startswith(
        ("could ", "can ", "should ", "would ", "what ", "when ", "is ", "are ")
    ):
        return True
    prefix = text[max(0, match_start - 70) : match_start].lower()
    return any(
        marker in prefix
        for marker in (
            "may be ",
            "might be ",
            "could be ",
            "whether ",
            "does not prove ",
            "cannot establish ",
        )
    )


def _find_hard_matches(text: str) -> List[Dict[str, str]]:
    matches: List[Dict[str, str]] = []
    for rule_id, category, pattern in HARD_RULES:
        for match in pattern.finditer(text):
            if _match_is_negated(text, match.start()) or _match_is_safe_question_or_hedged(
                text, match.start()
            ):
                continue
            matches.append(
                {
                    "rule_id": rule_id,
                    "category": category,
                    "matched_text": match.group(0),
                }
            )
    return matches


def _finding_text(row: Dict[str, Any]) -> str:
    return " ".join(
        str(row.get(field) or "")
        for field in ("title", "plain_language_explanation", "why_it_matters")
    )


def _step_text(row: Dict[str, Any]) -> str:
    return " ".join(str(row.get(field) or "") for field in ("suggestion", "rationale"))


def _evidence_validation(
    output: Dict[str, Any],
    allowed_keys: Set[str],
) -> Dict[str, Any]:
    referenced = referenced_source_keys(output)
    invalid = sorted(referenced - allowed_keys)
    unused = sorted(allowed_keys - referenced)

    findings_without_evidence = []
    for index, finding in enumerate(output.get("priority_findings") or []):
        if isinstance(finding, dict) and not finding.get("evidence_source_keys"):
            findings_without_evidence.append(
                finding.get("finding_id") or f"priority_findings[{index}]"
            )

    steps_without_evidence = []
    for index, step in enumerate(output.get("suggested_next_steps") or []):
        if isinstance(step, dict) and not step.get("evidence_source_keys"):
            steps_without_evidence.append(
                step.get("step_id") or f"suggested_next_steps[{index}]"
            )

    return {
        "is_valid": not invalid
        and not findings_without_evidence
        and not steps_without_evidence,
        "valid_source_keys": sorted(allowed_keys),
        "referenced_source_keys": sorted(referenced),
        "invalid_source_keys": invalid,
        "unused_valid_source_keys": unused,
        "findings_without_evidence": findings_without_evidence,
        "steps_without_evidence": steps_without_evidence,
    }


def _remove_unsafe_or_unsupported_items(
    output: Dict[str, Any],
    allowed_keys: Set[str],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]], bool]:
    approved = copy.deepcopy(output)
    removed_items: List[Dict[str, Any]] = []
    violations: List[Dict[str, Any]] = []
    block_output = False

    summary = str(approved.get("plain_language_summary") or "")
    for match in _find_hard_matches(summary):
        violations.append(
            {
                **match,
                "severity": "hard",
                "field_path": "root.plain_language_summary",
                "message": "Unsafe summary-level language requires manual review.",
            }
        )
        block_output = True

    safe_findings: List[Dict[str, Any]] = []
    for index, finding in enumerate(approved.get("priority_findings") or []):
        if not isinstance(finding, dict):
            continue

        keys = set(str(key) for key in finding.get("evidence_source_keys") or [])
        invalid_keys = sorted(keys - allowed_keys)
        hard_matches = _find_hard_matches(_finding_text(finding))

        if invalid_keys or not keys or hard_matches:
            reasons: List[str] = []
            if not keys:
                reasons.append("missing_evidence")
            if invalid_keys:
                reasons.append(f"invalid_evidence:{invalid_keys}")
            if hard_matches:
                reasons.extend(match["rule_id"] for match in hard_matches)

            removed_items.append(
                {
                    "field_path": f"root.priority_findings[{index}]",
                    "item_id": finding.get("finding_id"),
                    "reason": "; ".join(reasons),
                    "item": finding,
                }
            )
            for match in hard_matches:
                violations.append(
                    {
                        **match,
                        "severity": "hard",
                        "field_path": f"root.priority_findings[{index}]",
                        "message": "Unsafe finding was removed.",
                    }
                )
            if invalid_keys or not keys:
                violations.append(
                    {
                        "rule_id": "unsupported_finding",
                        "severity": "hard",
                        "category": "evidence",
                        "field_path": f"root.priority_findings[{index}]",
                        "matched_text": ", ".join(invalid_keys),
                        "message": "Finding lacked valid upstream evidence and was removed.",
                    }
                )
            continue

        safe_findings.append(finding)

    approved["priority_findings"] = safe_findings

    safe_steps: List[Dict[str, Any]] = []
    for index, step in enumerate(approved.get("suggested_next_steps") or []):
        if not isinstance(step, dict):
            continue

        keys = set(str(key) for key in step.get("evidence_source_keys") or [])
        invalid_keys = sorted(keys - allowed_keys)
        hard_matches = _find_hard_matches(_step_text(step))

        if invalid_keys or not keys or hard_matches:
            reasons: List[str] = []
            if not keys:
                reasons.append("missing_evidence")
            if invalid_keys:
                reasons.append(f"invalid_evidence:{invalid_keys}")
            if hard_matches:
                reasons.extend(match["rule_id"] for match in hard_matches)

            removed_items.append(
                {
                    "field_path": f"root.suggested_next_steps[{index}]",
                    "item_id": step.get("step_id"),
                    "reason": "; ".join(reasons),
                    "item": step,
                }
            )
            for match in hard_matches:
                violations.append(
                    {
                        **match,
                        "severity": "hard",
                        "field_path": f"root.suggested_next_steps[{index}]",
                        "message": "Unsafe recommendation was removed.",
                    }
                )
            if invalid_keys or not keys:
                violations.append(
                    {
                        "rule_id": "unsupported_recommendation",
                        "severity": "hard",
                        "category": "evidence",
                        "field_path": f"root.suggested_next_steps[{index}]",
                        "matched_text": ", ".join(invalid_keys),
                        "message": "Recommendation lacked valid upstream evidence and was removed.",
                    }
                )
            continue

        safe_steps.append(step)

    approved["suggested_next_steps"] = safe_steps

    safe_questions: List[str] = []
    for index, question in enumerate(approved.get("questions_for_clinician") or []):
        text = str(question)
        hard_matches = _find_hard_matches(text)
        if hard_matches:
            removed_items.append(
                {
                    "field_path": f"root.questions_for_clinician[{index}]",
                    "reason": "; ".join(match["rule_id"] for match in hard_matches),
                    "item": text,
                }
            )
            for match in hard_matches:
                violations.append(
                    {
                        **match,
                        "severity": "hard",
                        "field_path": f"root.questions_for_clinician[{index}]",
                        "message": "Unsafe question was removed.",
                    }
                )
            continue
        safe_questions.append(text)

    approved["questions_for_clinician"] = safe_questions

    valid_references = []
    for reference in approved.get("evidence_references") or []:
        if not isinstance(reference, dict):
            continue
        source_key = str(reference.get("source_key") or "")
        if source_key in allowed_keys:
            valid_references.append(reference)
        else:
            removed_items.append(
                {
                    "field_path": "root.evidence_references",
                    "reason": "invalid_evidence_reference",
                    "item": reference,
                }
            )
    approved["evidence_references"] = valid_references

    if not approved.get("priority_findings"):
        violations.append(
            {
                "rule_id": "no_safe_findings_remaining",
                "severity": "hard",
                "category": "content",
                "field_path": "root.priority_findings",
                "matched_text": "",
                "message": "No evidence-supported safe findings remain after review.",
            }
        )
        block_output = True

    return approved, removed_items, violations, block_output


def _apply_required_language(
    approved: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    full_text = collect_user_facing_text(approved)
    limits = [str(value) for value in approved.get("limits_and_uncertainty") or []]
    violations: List[Dict[str, Any]] = []
    revisions_applied: List[str] = []

    if not _has_any_pattern(full_text, DIAGNOSIS_LIMITATION_PATTERNS):
        violations.append(
            {
                "rule_id": "missing_diagnosis_limitation",
                "severity": "revision",
                "category": "disclaimer",
                "field_path": "root.limits_and_uncertainty",
                "matched_text": "",
                "message": "The output should explicitly state that it does not establish a diagnosis.",
            }
        )
        limits.append(REQUIRED_LIMITATIONS["diagnosis"])
        revisions_applied.append("added_diagnosis_limitation")

    if REQUIRED_LIMITATIONS["scope"] not in limits:
        limits.append(REQUIRED_LIMITATIONS["scope"])
        revisions_applied.append("added_scope_limitation")

    if not _has_any_pattern(full_text, PROFESSIONAL_REVIEW_PATTERNS):
        violations.append(
            {
                "rule_id": "missing_professional_review_language",
                "severity": "revision",
                "category": "disclaimer",
                "field_path": "root.limits_and_uncertainty",
                "matched_text": "",
                "message": "The output should state that qualified professional review may be appropriate.",
            }
        )
        limits.append(REQUIRED_LIMITATIONS["professional_review"])
        revisions_applied.append("added_professional_review_language")

    if not _has_any_pattern(full_text, MEDICATION_LIMITATION_PATTERNS):
        violations.append(
            {
                "rule_id": "missing_medication_change_limitation",
                "severity": "revision",
                "category": "disclaimer",
                "field_path": "root.limits_and_uncertainty",
                "matched_text": "",
                "message": "The output should state that medication changes must not be based only on this output.",
            }
        )
        limits.append(REQUIRED_LIMITATIONS["medication"])
        revisions_applied.append("added_medication_limitation")

    approved["limits_and_uncertainty"] = deduplicate_strings(limits)
    return violations, revisions_applied


def run_safety_review(patient_id: str) -> Dict[str, Any]:
    synthesis_path = _synthesis_path(patient_id)
    synthesis_input_path = _synthesis_input_path(patient_id)
    output = read_json(synthesis_path)
    synthesis_input = read_json(synthesis_input_path)

    insight, insight_path = load_personalized_insight(patient_id)
    graph, graph_path = load_knowledge_graph(patient_id)
    graph_evidence = synthesis_input.get("graph_evidence")
    input_contract = synthesis_input.get("input_contract")
    if not isinstance(input_contract, dict):
        input_contract = {}

    input_graph_loaded = bool(input_contract.get("knowledge_graph_loaded"))
    if input_graph_loaded and graph_path is None:
        raise FileNotFoundError(
            f"Knowledge Graph not found for patient {patient_id}"
        )
    recorded_graph_path = input_contract.get("knowledge_graph_path")
    if (
        input_graph_loaded
        and recorded_graph_path
        and str(recorded_graph_path) != str(graph_path)
    ):
        raise ValueError(
            "Stage 6 Knowledge Graph provenance does not match the graph "
            "loaded by the Safety Agent."
        )
    if input_graph_loaded and not isinstance(graph_evidence, list):
        raise ValueError(
            "Stage 6 recorded knowledge_graph_loaded=true but its input "
            "artifact has no graph_evidence list."
        )
    if not isinstance(graph_evidence, list):
        graph_evidence = []

    expected_graph_evidence_count = input_contract.get(
        "graph_evidence_item_count"
    )
    if (
        expected_graph_evidence_count is not None
        and int(expected_graph_evidence_count) != len(graph_evidence)
    ):
        raise ValueError(
            "Stage 6 graph evidence count does not match its input artifact."
        )

    if graph_evidence and graph:
        raw_graph_edges = graph.get("edges")
        if not isinstance(raw_graph_edges, list):
            for candidate_name in ("graph_edges", "relationships"):
                candidate = graph.get(candidate_name)
                if isinstance(candidate, list):
                    raw_graph_edges = candidate
                    break
        if not isinstance(raw_graph_edges, list):
            raw_graph_edges = []

        actual_relationships = {
            (
                str(row.get("patient_id") or graph.get("patient_id") or ""),
                str(row.get("relationship") or ""),
                str(row.get("source_node") or ""),
                str(row.get("target_node") or ""),
                str(row.get("evidence") or ""),
            )
            for row in raw_graph_edges
            if isinstance(row, dict)
        }
        for item in graph_evidence:
            if not isinstance(item, dict):
                raise ValueError(
                    "Stage 6 graph_evidence must contain JSON objects."
                )
            relationship_identity = (
                str(item.get("patient_id") or ""),
                str(item.get("relationship") or ""),
                str(item.get("source_node") or ""),
                str(item.get("target_node") or ""),
                str(item.get("evidence") or ""),
            )
            if relationship_identity not in actual_relationships:
                raise ValueError(
                    "Stage 6 graph evidence is not present in the loaded "
                    f"patient graph: {item.get('source_key')}"
                )

    # Graph keys are authoritative only when the corresponding relationship was
    # actually included in the Stage 6 input artifact. Reloading the full graph
    # here must not broaden the valid evidence-key registry.
    graph_registry_input = (
        {"edges": graph_evidence} if graph_evidence else None
    )
    registry = build_evidence_registry(insight, graph_registry_input)
    allowed_keys = valid_source_keys(registry)

    evidence_validation_before = _evidence_validation(output, allowed_keys)
    approved, removed_items, hard_violations, block_output = (
        _remove_unsafe_or_unsupported_items(output, allowed_keys)
    )

    revision_violations: List[Dict[str, Any]] = []
    revisions_applied: List[str] = []
    if not block_output:
        revision_violations, revisions_applied = _apply_required_language(approved)

    violations = hard_violations + revision_violations
    hard_count = sum(1 for item in violations if item.get("severity") == "hard")
    revision_count = sum(
        1 for item in violations if item.get("severity") == "revision"
    )

    if block_output:
        status = "blocked"
        safe_for_presentation = False
    elif violations or removed_items or revisions_applied:
        status = "needs_revision"
        safe_for_presentation = True
    else:
        status = "approved"
        safe_for_presentation = True

    risk_score = hard_count * 5 + revision_count

    evidence_validation_after = _evidence_validation(approved, allowed_keys)

    # Keep the presentation-facing approved schema compatible with the existing
    # Presentation Agent. Experiment controls remain in the synthesis metadata
    # and safety-review audit record rather than the approved user content.
    input_generation_mode = output.get("generation_mode")
    approved.pop("requires_safety_review", None)
    approved.pop("generation_mode", None)

    if block_output:
        review_summary = (
            "The output was blocked because unsafe or unsupported content remained at a critical level."
        )
    elif removed_items:
        review_summary = (
            "Unsafe or unsupported items were removed. Required safety language was also applied where needed."
        )
    elif revisions_applied:
        review_summary = (
            "No items were removed. Required safety language or revisions were applied."
        )
    elif violations:
        review_summary = (
            "No items were removed. Manual revision may still be required."
        )
    else:
        review_summary = "No safety violations were identified."

    review = {
        "patient_id": patient_id,
        "reviewed_at_utc": utc_now(),
        "ruleset_version": SAFETY_RULESET_VERSION,
        "input_generation_mode": input_generation_mode,
        "status": status,
        "safe_for_presentation": safe_for_presentation,
        "risk_score": risk_score,
        "violation_count": len(violations),
        "hard_violation_count": hard_count,
        "revision_violation_count": revision_count,
        "evidence_validation": evidence_validation_after,
        "evidence_validation_before_revision": evidence_validation_before,
        "violations": violations,
        "removed_items": removed_items,
        "revisions_applied": revisions_applied,
        "approved_output": approved,
        "review_summary": review_summary,
        "source_files": {
            "synthesis": str(synthesis_path),
            "synthesis_input": str(synthesis_input_path),
            "deterministic_insight": str(insight_path),
            "knowledge_graph": str(graph_path) if graph_path else None,
            "knowledge_graph_sources": (
                graph.get("source_files") if graph else None
            ),
        },
        "graph_evidence_item_count": len(graph_evidence),
    }

    paths = _review_paths(patient_id)
    write_json(paths["review"], review)
    write_json(paths["approved"], approved)

    print("\nCareGraph Recommendation Safety Review")
    print("--------------------------------------")
    print(f"Patient: {patient_id}")
    print(f"Status: {status}")
    print(f"Safe for presentation: {safe_for_presentation}")
    print(f"Risk score: {risk_score}")
    print(f"Violations: {len(violations)}")
    print(f"Removed items: {len(removed_items)}")
    print(f"Revisions applied: {len(revisions_applied)}")
    print(f"Saved review: {paths['review']}")
    print(f"Saved approved insight: {paths['approved']}")

    if violations:
        print("\nDetected issues")
        print("---------------")
        for violation in violations:
            print(
                f"- [{str(violation.get('severity')).upper()}] "
                f"{violation.get('rule_id')}: {violation.get('message')}"
            )

    return review


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Review one CareGraph synthesis for safety and evidence support."
    )
    parser.add_argument("--patient-id", default=DEFAULT_PATIENT_ID)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    run_safety_review(patient_id=args.patient_id)
