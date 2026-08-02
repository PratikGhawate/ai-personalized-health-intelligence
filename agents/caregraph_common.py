"""Shared helpers for CareGraph experiment scripts.

Place this file in the same ``agents`` directory as:
- ai_synthesis_engine.py
- recommendation_safety_agent.py
- missing_context_conflict_resolver.py

The helpers deliberately avoid importing any project-specific modules so the
updated scripts can run against the current CareGraph output files.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

PERSONALIZED_INSIGHTS_DIR = DATA_DIR / "personalized_insights"
PERSONALIZED_INSIGHTS_JSONL = PERSONALIZED_INSIGHTS_DIR / "personalized_insights.jsonl"
PERSONALIZED_INSIGHTS_INDIVIDUAL_DIR = PERSONALIZED_INSIGHTS_DIR / "individual_patients"
AI_SYNTHESIS_DIR = PERSONALIZED_INSIGHTS_DIR / "ai_synthesis"
SAFETY_REVIEWS_DIR = DATA_DIR / "safety_reviews"
ASSEMBLED_RECORDS_PATH = DATA_DIR / "assembled_records" / "patient_records.jsonl"
PIPELINE_RUNS_DIR = DATA_DIR / "pipeline_runs"
PATIENT_GRAPH_EDGES_PATH = DATA_DIR / "patient_graph_edges.csv"
PATIENT_GRAPH_NODES_PATH = DATA_DIR / "patient_graph_nodes.csv"
PATIENT_GRAPH_SUMMARY_PATH = DATA_DIR / "patient_graph_summary.csv"


class CareGraphFileError(RuntimeError):
    """Raised when a required CareGraph artifact cannot be located or parsed."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def compact_utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def safe_slug(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_") or "unknown"


def json_default(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "dict"):
        return value.dict()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def write_json(path: Path, content: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(
            content,
            file,
            indent=2,
            ensure_ascii=False,
            default=json_default,
        )


def read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise CareGraphFileError(f"File not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as file:
            value = json.load(file)
    except json.JSONDecodeError as exc:
        raise CareGraphFileError(f"Invalid JSON in {path}: {exc}") from exc

    if not isinstance(value, dict):
        raise CareGraphFileError(f"Expected a JSON object in {path}.")

    return value


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    if not path.exists():
        raise CareGraphFileError(f"JSONL file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise CareGraphFileError(
                    f"Invalid JSON on line {line_number} of {path}: {exc}"
                ) from exc
            if isinstance(value, dict):
                yield value


def load_jsonl_record(path: Path, patient_id: str) -> Dict[str, Any]:
    for record in read_jsonl(path):
        if str(record.get("patient_id")) == str(patient_id):
            return record
    raise CareGraphFileError(f"Patient {patient_id} was not found in {path}.")


def first_existing_path(candidates: Iterable[Path]) -> Optional[Path]:
    for path in candidates:
        if path.exists():
            return path
    return None


def load_personalized_insight(patient_id: str) -> Tuple[Dict[str, Any], Path]:
    """Load one deterministic Personalized Insight Agent output.

    Several candidate names are supported because earlier CareGraph runs used
    slightly different individual-file naming conventions.
    """

    candidates = [
        PERSONALIZED_INSIGHTS_INDIVIDUAL_DIR
        / f"{patient_id}_personalized_insight.json",
        PERSONALIZED_INSIGHTS_INDIVIDUAL_DIR / f"{patient_id}.json",
        PERSONALIZED_INSIGHTS_DIR / f"{patient_id}_personalized_insight.json",
    ]

    individual_path = first_existing_path(candidates)
    if individual_path is not None:
        return read_json(individual_path), individual_path

    if PERSONALIZED_INSIGHTS_JSONL.exists():
        return (
            load_jsonl_record(PERSONALIZED_INSIGHTS_JSONL, patient_id),
            PERSONALIZED_INSIGHTS_JSONL,
        )

    candidate_text = "\n".join(str(path) for path in candidates)
    raise CareGraphFileError(
        "Could not locate the deterministic personalized insight. Checked:\n"
        f"{candidate_text}\n{PERSONALIZED_INSIGHTS_JSONL}"
    )


def load_assembled_patient_record(patient_id: str) -> Tuple[Dict[str, Any], Path]:
    return load_jsonl_record(ASSEMBLED_RECORDS_PATH, patient_id), ASSEMBLED_RECORDS_PATH


def _parse_graph_properties(
    value: Any,
    path: Path,
    row_number: int,
) -> Dict[str, Any]:
    text = str(value or "").strip()
    if not text:
        return {}

    try:
        properties = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CareGraphFileError(
            f"Invalid graph properties JSON in {path} row {row_number}: {exc}"
        ) from exc

    if not isinstance(properties, dict):
        raise CareGraphFileError(
            f"Expected graph properties to be a JSON object in "
            f"{path} row {row_number}."
        )
    return properties


def _load_patient_graph_csv_rows(
    path: Path,
    patient_id: str,
    required_columns: Set[str],
) -> List[Dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            fieldnames = set(reader.fieldnames or [])
            missing_columns = sorted(required_columns - fieldnames)
            if missing_columns:
                raise CareGraphFileError(
                    f"Knowledge Graph file {path} is missing required columns: "
                    f"{missing_columns}"
                )

            rows: List[Dict[str, Any]] = []
            for row_number, row in enumerate(reader, start=2):
                if str(row.get("patient_id") or "") != str(patient_id):
                    continue
                parsed = dict(row)
                parsed["properties"] = _parse_graph_properties(
                    row.get("properties"),
                    path,
                    row_number,
                )
                parsed["source_file"] = str(path.resolve())
                parsed["source_row_number"] = row_number
                rows.append(parsed)
            return rows
    except csv.Error as exc:
        raise CareGraphFileError(
            f"Could not parse Knowledge Graph CSV {path}: {exc}"
        ) from exc


def _load_current_knowledge_graph(
    patient_id: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[Path]]:
    """Load the CSV graph artifacts produced by knowledge_graph_agent.py."""

    current_paths = [
        PATIENT_GRAPH_EDGES_PATH,
        PATIENT_GRAPH_NODES_PATH,
        PATIENT_GRAPH_SUMMARY_PATH,
    ]
    existing_paths = [path for path in current_paths if path.exists()]
    if not existing_paths:
        return None, None
    if len(existing_paths) != len(current_paths):
        missing = [str(path) for path in current_paths if not path.exists()]
        raise CareGraphFileError(
            "The current Knowledge Graph output is incomplete. Missing: "
            + ", ".join(missing)
        )

    edges = _load_patient_graph_csv_rows(
        PATIENT_GRAPH_EDGES_PATH,
        patient_id,
        {
            "patient_id",
            "source_node",
            "source_type",
            "relationship",
            "target_node",
            "target_type",
            "evidence",
            "properties",
        },
    )
    nodes = _load_patient_graph_csv_rows(
        PATIENT_GRAPH_NODES_PATH,
        patient_id,
        {"patient_id", "node_id", "node_type", "label", "properties"},
    )

    if not edges or not nodes:
        return None, None

    graph = {
        "patient_id": patient_id,
        "graph_format": "patient_filtered_csv_tables",
        "nodes": nodes,
        "edges": edges,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "source_files": {
            "edges": str(PATIENT_GRAPH_EDGES_PATH.resolve()),
            "nodes": str(PATIENT_GRAPH_NODES_PATH.resolve()),
            "summary": str(PATIENT_GRAPH_SUMMARY_PATH.resolve()),
        },
    }
    return graph, PATIENT_GRAPH_EDGES_PATH.resolve()


def load_knowledge_graph(patient_id: str) -> Tuple[Optional[Dict[str, Any]], Optional[Path]]:
    """Load one patient's graph, preferring the current agent's CSV outputs."""

    graph, graph_path = _load_current_knowledge_graph(patient_id)
    if graph is not None:
        return graph, graph_path

    legacy_candidates = [
        DATA_DIR
        / "knowledge_graphs"
        / "individual_patients"
        / f"{patient_id}_knowledge_graph.json",
        DATA_DIR / "knowledge_graphs" / "individual_patients" / f"{patient_id}.json",
        DATA_DIR / "knowledge_graphs" / f"{patient_id}_knowledge_graph.json",
        DATA_DIR / "knowledge_graphs" / f"{patient_id}.json",
        DATA_DIR
        / "knowledge_graph"
        / "individual_patients"
        / f"{patient_id}_knowledge_graph.json",
        DATA_DIR / "knowledge_graph" / f"{patient_id}.json",
    ]

    graph_path = first_existing_path(legacy_candidates)
    if graph_path is None:
        return None, None

    legacy_graph = read_json(graph_path)
    legacy_graph.setdefault("patient_id", patient_id)
    nodes = legacy_graph.get("nodes")
    legacy_graph.setdefault(
        "node_count",
        len(nodes) if isinstance(nodes, list) else 0,
    )
    edges: Any = None
    for candidate_name in ("edges", "graph_edges", "relationships"):
        candidate = legacy_graph.get(candidate_name)
        if isinstance(candidate, list):
            edges = candidate
            break
    legacy_graph.setdefault(
        "edge_count",
        len(edges) if isinstance(edges, list) else 0,
    )
    legacy_graph.setdefault(
        "source_files",
        {"graph": str(graph_path.resolve())},
    )
    return legacy_graph, graph_path.resolve()


def bounded_graph_evidence(
    graph: Optional[Dict[str, Any]],
    limit: int = 10,
) -> List[Dict[str, Any]]:
    """Select bounded patient-specific relationship evidence for synthesis.

    The graph is an evidence organisation artifact. This selection does not
    perform causal inference, clinical reasoning, or create new relationships.
    """

    if not graph or limit <= 0:
        return []

    graph_patient_id = str(graph.get("patient_id") or "")
    raw_edges = graph.get("edges")
    if not isinstance(raw_edges, list):
        for candidate_name in ("graph_edges", "relationships"):
            candidate = graph.get(candidate_name)
            if isinstance(candidate, list):
                raw_edges = candidate
                break
    if not isinstance(raw_edges, list):
        return []

    scenario_tokens: Set[str] = set()
    for row in raw_edges:
        if not isinstance(row, dict) or str(row.get("relationship")) != "has_scenario":
            continue
        scenario_text = " ".join(
            [str(row.get("target_node") or ""), str(row.get("evidence") or "")]
        ).lower()
        scenario_tokens.update(
            token
            for token in re.split(r"[^a-z0-9]+", scenario_text)
            if len(token) >= 4 and token not in {"scenario", "patient"}
        )

    ranking_version = "graph-retrieval-v1.0"
    relationship_weight = {
        "has_detected_trend": 6.0,
        "has_trend": 5.0,
        "missing_context": 6.0,
        "informs_question": 4.0,
        "has_symptom": 4.0,
        "has_medication": 4.0,
        "has_family_history": 3.0,
        "has_medical_history": 2.5,
        "has_vital": 2.0,
        "has_lab": 2.0,
        "has_lifestyle_context": 1.5,
        "has_wearable_signal": 1.0,
        "has_scenario": 0.5,
    }

    candidates: List[Dict[str, Any]] = []
    for row in raw_edges:
        if not isinstance(row, dict):
            continue
        row_patient_id = str(row.get("patient_id") or graph_patient_id)
        if graph_patient_id and row_patient_id != graph_patient_id:
            continue

        relationship = str(row.get("relationship") or "").strip()
        source_node = str(row.get("source_node") or "").strip()
        target_node = str(row.get("target_node") or "").strip()
        evidence = str(row.get("evidence") or "").strip()
        if not relationship or not source_node or not target_node or not evidence:
            continue

        properties = row.get("properties")
        if not isinstance(properties, dict):
            properties = {}

        combined_text = " ".join(
            [relationship, source_node, target_node, evidence, json.dumps(properties, default=str)]
        ).lower()
        components = {
            "scenario_relevance": 1.0
            if scenario_tokens and any(token in combined_text for token in scenario_tokens)
            else 0.0,
            "relationship_relevance": relationship_weight.get(relationship, 0.0),
            "contradiction_status": 3.0
            if any(term in combined_text for term in ("contradict", "conflict", "uncertain", "unknown"))
            else 0.0,
            "temporal_relevance": 1.0
            if any(
                properties.get(key)
                for key in ("lab_date", "onset_date", "start_date", "stop_date", "encounter_id")
            )
            else 0.0,
            "trend_connection": 2.0 if relationship in {"has_detected_trend", "has_trend"} else 0.0,
            "medication_context": 2.0 if "medication" in combined_text else 0.0,
            "symptom_context": 2.0 if "symptom" in combined_text else 0.0,
            "record_quality_context": 2.0
            if relationship in {"missing_context", "informs_question"}
            or any(term in combined_text for term in ("missing", "quality", "incomplete"))
            else 0.0,
            "provenance_completeness": float(bool(row.get("source_file")))
            + float(row.get("source_row_number") is not None),
        }
        candidates.append(
            {
                "patient_id": row_patient_id,
                "relationship": relationship,
                "source_node": source_node,
                "target_node": target_node,
                "evidence": evidence,
                "properties": properties,
                "provenance": {
                    "source_file": row.get("source_file"),
                    "source_row_number": row.get("source_row_number"),
                },
                "retrieval_score": float(sum(components.values())),
                "retrieval_score_components": components,
                "retrieval_ranking_version": ranking_version,
            }
        )

    candidates.sort(
        key=lambda row: (
            -float(row["retrieval_score"]),
            str(row["source_node"]),
            str(row["target_node"]),
            str(row["evidence"]),
        )
    )

    selected: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, str, str, str]] = set()
    for row in candidates:
        identity = (
            str(row["relationship"]),
            str(row["source_node"]),
            str(row["target_node"]),
            str(row["evidence"]),
        )
        if identity in seen:
            continue
        seen.add(identity)

        selected.append(
            {
                "source_key": f"graph_evidence:{len(selected)}",
                **row,
            }
        )
        if len(selected) >= limit:
            break

    return selected


def response_usage_to_dict(response: Any) -> Optional[Dict[str, Any]]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    if hasattr(usage, "model_dump"):
        return usage.model_dump()
    if hasattr(usage, "dict"):
        return usage.dict()
    return {"raw": str(usage)}


def extract_token_counts(usage: Optional[Dict[str, Any]]) -> Dict[str, Optional[int]]:
    if not usage:
        return {
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
        }
    return {
        "input_tokens": _coerce_optional_int(usage.get("input_tokens")),
        "output_tokens": _coerce_optional_int(usage.get("output_tokens")),
        "total_tokens": _coerce_optional_int(usage.get("total_tokens")),
    }


def _coerce_optional_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _normalise_insight_type(value: Any) -> str:
    return safe_slug(value or "insight")


def _lab_slug_from_title(title: Any) -> str:
    text = str(title or "").strip()
    text = re.sub(r"\btrend\b", "", text, flags=re.IGNORECASE).strip()
    return safe_slug(text)


def build_evidence_registry(
    insight: Dict[str, Any],
    graph: Optional[Dict[str, Any]] = None,
    graph_limit: int = 100,
) -> Dict[str, Dict[str, Any]]:
    """Create the authoritative source-key registry supplied to AI synthesis.

    The registry is constructed only from deterministic upstream artifacts.
    A model-generated source key therefore cannot validate itself.
    """

    registry: Dict[str, Dict[str, Any]] = {}

    health_summary = str(insight.get("health_summary") or "").strip()
    if health_summary:
        registry["health_summary:0"] = {
            "source_key": "health_summary:0",
            "source_type": "health_summary",
            "source_summary": health_summary,
        }

    key_insights = insight.get("key_insights") or []
    trend_index = 0
    missing_index = 0
    clinician_index = 0

    # Create missing-context lookup first so the source key uses the actual field.
    missing_context_rows = insight.get("missing_context") or []
    missing_fields: List[str] = []
    for row in missing_context_rows:
        if isinstance(row, dict):
            field = safe_slug(row.get("field") or row.get("missing_field"))
            missing_fields.append(field)

    for index, row in enumerate(key_insights):
        if not isinstance(row, dict):
            continue

        insight_type = _normalise_insight_type(row.get("insight_type"))
        title = row.get("title") or f"Insight {index + 1}"
        summary = row.get("summary") or row.get("evidence") or str(title)

        if insight_type == "longitudinal_trend":
            source_key = f"trend:{trend_index}:{_lab_slug_from_title(title)}"
            trend_index += 1
            source_type = "trend"
        elif insight_type in {"important_missing_context", "missing_context"}:
            field = (
                missing_fields[missing_index]
                if missing_index < len(missing_fields)
                else safe_slug(title.replace("Missing", ""))
            )
            source_key = f"missing_context:{missing_index}:{field}"
            missing_index += 1
            source_type = "missing_context"
        else:
            source_key = f"insight:{index}:{insight_type}"
            source_type = insight_type

        registry[source_key] = {
            "source_key": source_key,
            "source_type": source_type,
            "source_summary": str(summary),
            "upstream_payload": row,
        }

        if bool(row.get("requires_clinician_review")):
            clinician_type = "missing_context" if source_type == "missing_context" else insight_type
            clinician_key = f"clinician_review:{clinician_index}:{clinician_type}"
            clinician_index += 1
            registry[clinician_key] = {
                "source_key": clinician_key,
                "source_type": "clinician_review",
                "source_summary": (
                    f"Marks {title} as an item for clinician review."
                ),
                "upstream_payload": row,
            }

    # Add missing-context rows that were not represented in key_insights.
    registered_missing_fields = {
        key.split(":", 2)[2]
        for key in registry
        if key.startswith("missing_context:") and key.count(":") >= 2
    }
    for row_index, row in enumerate(missing_context_rows):
        if not isinstance(row, dict):
            continue
        field = safe_slug(row.get("field") or row.get("missing_field"))
        if field in registered_missing_fields:
            continue
        source_key = f"missing_context:{row_index}:{field}"
        registry[source_key] = {
            "source_key": source_key,
            "source_type": "missing_context",
            "source_summary": str(
                row.get("why_it_matters")
                or row.get("reason")
                or row.get("suggested_action")
                or field
            ),
            "upstream_payload": row,
        }

    recommendations = insight.get("personalized_recommendations") or []
    for index, row in enumerate(recommendations):
        if not isinstance(row, dict):
            continue
        category = safe_slug(row.get("category") or "recommendation")
        source_key = f"recommendation:{index}:{category}"
        registry[source_key] = {
            "source_key": source_key,
            "source_type": "recommendation",
            "source_summary": str(
                row.get("rationale") or row.get("recommendation") or category
            ),
            "upstream_payload": row,
        }

    if graph:
        graph_rows: List[Dict[str, Any]] = []
        for candidate_name in ("edges", "graph_edges", "relationships"):
            candidate = graph.get(candidate_name)
            if isinstance(candidate, list):
                graph_rows = [row for row in candidate if isinstance(row, dict)]
                break

        for index, row in enumerate(graph_rows[:graph_limit]):
            expected_source_key = f"graph_evidence:{index}"
            supplied_source_key = row.get("source_key")
            if supplied_source_key not in (None, expected_source_key):
                raise CareGraphFileError(
                    "Graph evidence source keys must match their deterministic "
                    f"input position; expected {expected_source_key}, got "
                    f"{supplied_source_key}."
                )
            evidence = (
                row.get("evidence")
                or row.get("relationship")
                or row.get("label")
                or "Graph relationship"
            )
            source_key = expected_source_key
            registry[source_key] = {
                "source_key": source_key,
                "source_type": "graph_evidence",
                "source_summary": str(evidence),
                "upstream_payload": row,
            }

    return registry


def valid_source_keys(registry: Dict[str, Dict[str, Any]]) -> Set[str]:
    return set(registry.keys())


def referenced_source_keys(output: Dict[str, Any]) -> Set[str]:
    keys: Set[str] = set()

    for finding in output.get("priority_findings") or []:
        if isinstance(finding, dict):
            keys.update(
                str(value)
                for value in finding.get("evidence_source_keys") or []
                if value
            )

    for step in output.get("suggested_next_steps") or []:
        if isinstance(step, dict):
            keys.update(
                str(value)
                for value in step.get("evidence_source_keys") or []
                if value
            )

    for reference in output.get("evidence_references") or []:
        if isinstance(reference, dict) and reference.get("source_key"):
            keys.add(str(reference["source_key"]))

    return keys


def collect_user_facing_text(output: Dict[str, Any]) -> str:
    values: List[str] = [str(output.get("plain_language_summary") or "")]

    for finding in output.get("priority_findings") or []:
        if isinstance(finding, dict):
            values.extend(
                [
                    str(finding.get("title") or ""),
                    str(finding.get("plain_language_explanation") or ""),
                    str(finding.get("why_it_matters") or ""),
                ]
            )

    for step in output.get("suggested_next_steps") or []:
        if isinstance(step, dict):
            values.extend(
                [
                    str(step.get("suggestion") or ""),
                    str(step.get("rationale") or ""),
                ]
            )

    values.extend(str(value) for value in output.get("questions_for_clinician") or [])
    values.extend(str(value) for value in output.get("limits_and_uncertainty") or [])

    return " ".join(value for value in values if value).strip()


def deduplicate_strings(values: Iterable[str]) -> List[str]:
    unique: List[str] = []
    seen: Set[str] = set()

    for value in values:
        cleaned = re.sub(r"\s+", " ", str(value).strip())
        if not cleaned:
            continue
        normalised = re.sub(r"[^a-z0-9]+", " ", cleaned.lower()).strip()
        if normalised not in seen:
            seen.add(normalised)
            unique.append(cleaned)

    return unique
