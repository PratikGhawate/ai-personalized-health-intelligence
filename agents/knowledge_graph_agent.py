import json
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ASSEMBLED_DIR = DATA_DIR / "assembled_records"
PATIENT_RECORDS_PATH = ASSEMBLED_DIR / "patient_records.jsonl"

OUTPUT_EDGES_PATH = DATA_DIR / "patient_graph_edges.csv"
OUTPUT_NODES_PATH = DATA_DIR / "patient_graph_nodes.csv"
OUTPUT_SUMMARY_PATH = DATA_DIR / "patient_graph_summary.csv"


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def normalize_text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""

    value = str(value).strip().lower()
    value = value.replace("/", " ")
    value = value.replace("-", " ")
    value = value.replace("_", " ")
    value = value.replace("&", "and")
    value = " ".join(value.split())
    value = value.replace(" ", "_")

    return value


def safe_str(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""

    return str(value).strip()


def make_node_id(node_type: str, patient_id: str, label: str) -> str:
    clean_label = normalize_text(label)
    return f"{patient_id}::{node_type}::{clean_label}"


def add_node(
    nodes: Dict[str, Dict[str, Any]],
    node_id: str,
    node_type: str,
    label: str,
    patient_id: str,
    properties: Dict[str, Any] | None = None,
) -> None:
    if properties is None:
        properties = {}

    if node_id not in nodes:
        nodes[node_id] = {
            "node_id": node_id,
            "node_type": node_type,
            "label": label,
            "patient_id": patient_id,
            "properties": json.dumps(properties, default=str),
        }


def add_edge(
    edges: List[Dict[str, Any]],
    patient_id: str,
    source_node: str,
    source_type: str,
    relationship: str,
    target_node: str,
    target_type: str,
    evidence: str = "",
    properties: Dict[str, Any] | None = None,
) -> None:
    if properties is None:
        properties = {}

    edges.append(
        {
            "patient_id": patient_id,
            "source_node": source_node,
            "source_type": source_type,
            "relationship": relationship,
            "target_node": target_node,
            "target_type": target_type,
            "evidence": evidence,
            "properties": json.dumps(properties, default=str),
        }
    )


def load_patient_records(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run patient_record_assembler.py first."
        )

    records = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    return records


# --------------------------------------------------
# Extractors from patient record
# --------------------------------------------------

def get_lab_name(lab: Dict[str, Any]) -> str:
    return (
        safe_str(lab.get("canonical_lab_name"))
        or safe_str(lab.get("lab_name"))
        or "unknown_lab"
    )


def get_lab_value(lab: Dict[str, Any]) -> str:
    value = lab.get("lab_value")
    if value is None:
        value = lab.get("value")

    unit = safe_str(lab.get("unit"))

    if value is None:
        return ""

    if unit:
        return f"{value} {unit}"

    return str(value)


def get_trend_lab_name(trend: Dict[str, Any]) -> str:
    return safe_str(trend.get("lab_name")) or safe_str(trend.get("canonical_lab_name"))


def get_trend_value(trend: Dict[str, Any]) -> str:
    return safe_str(trend.get("predicted_trend"))


def get_missing_field(flag: Dict[str, Any]) -> str:
    return safe_str(flag.get("missing_field"))


def get_symptom_name(symptom: Dict[str, Any]) -> str:
    return safe_str(symptom.get("symptom_name")) or safe_str(symptom.get("symptom"))


def get_medication_name(med: Dict[str, Any]) -> str:
    return safe_str(med.get("medication_name")) or safe_str(med.get("medication"))


def get_condition_name(row: Dict[str, Any]) -> str:
    return safe_str(row.get("condition_name")) or safe_str(row.get("condition"))


def get_family_condition_name(row: Dict[str, Any]) -> str:
    return safe_str(row.get("condition_name")) or safe_str(row.get("family_condition"))


# --------------------------------------------------
# Graph construction
# --------------------------------------------------

def build_graph_for_patient(record: Dict[str, Any]) -> tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    patient_id = record["patient_id"]
    scenario_type = record.get("scenario_type", "")

    edges = []
    nodes = {}

    patient_node = f"{patient_id}::patient"
    add_node(
        nodes=nodes,
        node_id=patient_node,
        node_type="patient",
        label=patient_id,
        patient_id=patient_id,
        properties={
            "scenario_type": scenario_type,
            "profile": record.get("profile", {}),
        },
    )

    scenario_node = make_node_id("scenario", patient_id, scenario_type)
    add_node(
        nodes=nodes,
        node_id=scenario_node,
        node_type="scenario",
        label=scenario_type,
        patient_id=patient_id,
    )

    add_edge(
        edges=edges,
        patient_id=patient_id,
        source_node=patient_node,
        source_type="patient",
        relationship="has_scenario",
        target_node=scenario_node,
        target_type="scenario",
    )

    # -----------------------------
    # Labs
    # -----------------------------
    for lab in record.get("labs", []):
        lab_name = get_lab_name(lab)
        lab_value = get_lab_value(lab)

        lab_node = make_node_id("lab", patient_id, lab_name)

        add_node(
            nodes=nodes,
            node_id=lab_node,
            node_type="lab",
            label=lab_name,
            patient_id=patient_id,
            properties={
                "latest_or_observed_value": lab_value,
                "unit": lab.get("unit"),
                "reference_low": lab.get("reference_range_low"),
                "reference_high": lab.get("reference_range_high"),
            },
        )

        add_edge(
            edges=edges,
            patient_id=patient_id,
            source_node=patient_node,
            source_type="patient",
            relationship="has_lab",
            target_node=lab_node,
            target_type="lab",
            evidence=f"{lab_name}: {lab_value}",
            properties={
                "lab_id": lab.get("lab_id"),
                "encounter_id": lab.get("encounter_id"),
                "lab_date": lab.get("lab_date"),
                "lab_value": lab.get("lab_value"),
                "unit": lab.get("unit"),
            },
        )

    # -----------------------------
    # Trends
    # -----------------------------
    for trend in record.get("trends", []):
        lab_name = get_trend_lab_name(trend)
        predicted_trend = get_trend_value(trend)

        if not lab_name or not predicted_trend:
            continue

        lab_node = make_node_id("lab", patient_id, lab_name)
        trend_node = make_node_id("trend", patient_id, f"{lab_name}_{predicted_trend}")

        add_node(
            nodes=nodes,
            node_id=lab_node,
            node_type="lab",
            label=lab_name,
            patient_id=patient_id,
        )

        add_node(
            nodes=nodes,
            node_id=trend_node,
            node_type="trend",
            label=f"{lab_name}: {predicted_trend}",
            patient_id=patient_id,
            properties={
                "lab_name": lab_name,
                "predicted_trend": predicted_trend,
            },
        )

        add_edge(
            edges=edges,
            patient_id=patient_id,
            source_node=lab_node,
            source_type="lab",
            relationship="has_trend",
            target_node=trend_node,
            target_type="trend",
            evidence=f"{lab_name} trend detected as {predicted_trend}",
        )

        add_edge(
            edges=edges,
            patient_id=patient_id,
            source_node=patient_node,
            source_type="patient",
            relationship="has_detected_trend",
            target_node=trend_node,
            target_type="trend",
            evidence=f"{lab_name} trend detected as {predicted_trend}",
        )

    # -----------------------------
    # Missing context
    # -----------------------------
    for flag in record.get("missing_context", []):
        missing_field = get_missing_field(flag)

        if not missing_field:
            continue

        missing_node = make_node_id("missing_context", patient_id, missing_field)

        add_node(
            nodes=nodes,
            node_id=missing_node,
            node_type="missing_context",
            label=missing_field,
            patient_id=patient_id,
            properties={
                "reason": flag.get("reason"),
                "priority": flag.get("priority"),
            },
        )

        add_edge(
            edges=edges,
            patient_id=patient_id,
            source_node=patient_node,
            source_type="patient",
            relationship="missing_context",
            target_node=missing_node,
            target_type="missing_context",
            evidence=flag.get("reason", ""),
            properties={
                "priority": flag.get("priority"),
            },
        )

        question_node = make_node_id(
            "visit_question",
            patient_id,
            f"ask_about_{missing_field}"
        )

        question_text = f"Should we review missing context for {missing_field.replace('_', ' ')}?"

        add_node(
            nodes=nodes,
            node_id=question_node,
            node_type="visit_question",
            label=question_text,
            patient_id=patient_id,
            properties={
                "question_category": "missing_context",
                "source_missing_field": missing_field,
            },
        )

        add_edge(
            edges=edges,
            patient_id=patient_id,
            source_node=missing_node,
            source_type="missing_context",
            relationship="informs_question",
            target_node=question_node,
            target_type="visit_question",
            evidence=f"Missing context may require clinician discussion: {missing_field}",
        )

    # -----------------------------
    # Symptoms
    # -----------------------------
    for symptom in record.get("symptoms", []):
        symptom_name = get_symptom_name(symptom)

        if not symptom_name:
            continue

        symptom_node = make_node_id("symptom", patient_id, symptom_name)

        add_node(
            nodes=nodes,
            node_id=symptom_node,
            node_type="symptom",
            label=symptom_name,
            patient_id=patient_id,
            properties={
                "severity": symptom.get("severity"),
                "onset_date": symptom.get("onset_date"),
                "duration_days": symptom.get("duration_days"),
                "frequency": symptom.get("frequency"),
            },
        )

        add_edge(
            edges=edges,
            patient_id=patient_id,
            source_node=patient_node,
            source_type="patient",
            relationship="has_symptom",
            target_node=symptom_node,
            target_type="symptom",
            evidence=f"Symptom reported: {symptom_name}",
        )

    # -----------------------------
    # Medications
    # -----------------------------
    for med in record.get("medications", []):
        med_name = get_medication_name(med)

        if not med_name:
            continue

        med_node = make_node_id("medication", patient_id, med_name)

        add_node(
            nodes=nodes,
            node_id=med_node,
            node_type="medication",
            label=med_name,
            patient_id=patient_id,
            properties={
                "dose": med.get("dose"),
                "frequency": med.get("frequency"),
                "start_date": med.get("start_date"),
                "stop_date": med.get("stop_date"),
                "medication_type": med.get("medication_type"),
            },
        )

        add_edge(
            edges=edges,
            patient_id=patient_id,
            source_node=patient_node,
            source_type="patient",
            relationship="has_medication",
            target_node=med_node,
            target_type="medication",
            evidence=f"Medication listed: {med_name}",
        )

    # -----------------------------
    # Vitals
    # -----------------------------
    for vital in record.get("vitals", []):
        systolic = vital.get("systolic_bp")
        diastolic = vital.get("diastolic_bp")

        if systolic is not None and diastolic is not None:
            bp_label = f"blood_pressure_{systolic}_{diastolic}"
            bp_node = make_node_id("vital", patient_id, bp_label)

            add_node(
                nodes=nodes,
                node_id=bp_node,
                node_type="vital",
                label=f"Blood pressure {systolic}/{diastolic}",
                patient_id=patient_id,
                properties=vital,
            )

            add_edge(
                edges=edges,
                patient_id=patient_id,
                source_node=patient_node,
                source_type="patient",
                relationship="has_vital",
                target_node=bp_node,
                target_type="vital",
                evidence=f"Blood pressure: {systolic}/{diastolic}",
            )

    # -----------------------------
    # Lifestyle
    # -----------------------------
    for item in record.get("lifestyle", []):
        for field in ["activity_level", "smoking_status", "alcohol_use", "diet_pattern", "sleep_hours", "stress_level"]:
            value = item.get(field)

            if value is None or safe_str(value) == "":
                continue

            lifestyle_node = make_node_id("lifestyle", patient_id, f"{field}_{value}")

            add_node(
                nodes=nodes,
                node_id=lifestyle_node,
                node_type="lifestyle",
                label=f"{field}: {value}",
                patient_id=patient_id,
                properties={
                    "field": field,
                    "value": value,
                },
            )

            add_edge(
                edges=edges,
                patient_id=patient_id,
                source_node=patient_node,
                source_type="patient",
                relationship="has_lifestyle_context",
                target_node=lifestyle_node,
                target_type="lifestyle",
                evidence=f"{field}: {value}",
            )

    # -----------------------------
    # Family history
    # -----------------------------
    for fh in record.get("family_history", []):
        condition = get_family_condition_name(fh)

        if not condition:
            continue

        fh_node = make_node_id("family_history", patient_id, condition)

        add_node(
            nodes=nodes,
            node_id=fh_node,
            node_type="family_history",
            label=condition,
            patient_id=patient_id,
            properties=fh,
        )

        add_edge(
            edges=edges,
            patient_id=patient_id,
            source_node=patient_node,
            source_type="patient",
            relationship="has_family_history",
            target_node=fh_node,
            target_type="family_history",
            evidence=f"Family history: {condition}",
        )

    # -----------------------------
    # Medical history
    # -----------------------------
    for mh in record.get("medical_history", []):
        condition = get_condition_name(mh)

        if not condition:
            continue

        mh_node = make_node_id("medical_history", patient_id, condition)

        add_node(
            nodes=nodes,
            node_id=mh_node,
            node_type="medical_history",
            label=condition,
            patient_id=patient_id,
            properties=mh,
        )

        add_edge(
            edges=edges,
            patient_id=patient_id,
            source_node=patient_node,
            source_type="patient",
            relationship="has_medical_history",
            target_node=mh_node,
            target_type="medical_history",
            evidence=f"Medical history: {condition}",
        )

    # -----------------------------
    # Wearables
    # -----------------------------
    for wearable in record.get("wearables", []):
        wearable_date = safe_str(wearable.get("date")) or safe_str(wearable.get("wearable_date"))

        for field in ["resting_heart_rate", "hrv", "sleep_hours", "steps", "activity_minutes"]:
            value = wearable.get(field)

            if value is None or safe_str(value) == "":
                continue

            wearable_node = make_node_id(
                "wearable",
                patient_id,
                f"{field}_{wearable_date}_{value}"
            )

            add_node(
                nodes=nodes,
                node_id=wearable_node,
                node_type="wearable",
                label=f"{field}: {value}",
                patient_id=patient_id,
                properties={
                    "field": field,
                    "value": value,
                    "date": wearable_date,
                },
            )

            add_edge(
                edges=edges,
                patient_id=patient_id,
                source_node=patient_node,
                source_type="patient",
                relationship="has_wearable_signal",
                target_node=wearable_node,
                target_type="wearable",
                evidence=f"{field}: {value}",
            )

    return edges, nodes


def build_all_graphs(records: List[Dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    all_edges = []
    all_nodes = []

    summary_rows = []

    for record in records:
        patient_id = record["patient_id"]
        scenario_type = record.get("scenario_type", "")

        edges, nodes = build_graph_for_patient(record)

        all_edges.extend(edges)
        all_nodes.extend(nodes.values())

        edge_count_by_type = pd.Series([e["relationship"] for e in edges]).value_counts().to_dict()
        node_count_by_type = pd.Series([n["node_type"] for n in nodes.values()]).value_counts().to_dict()

        summary_rows.append(
            {
                "patient_id": patient_id,
                "scenario_type": scenario_type,
                "num_nodes": len(nodes),
                "num_edges": len(edges),
                "node_count_by_type": json.dumps(node_count_by_type),
                "edge_count_by_type": json.dumps(edge_count_by_type),
            }
        )

    edges_df = pd.DataFrame(all_edges)
    nodes_df = pd.DataFrame(all_nodes)
    summary_df = pd.DataFrame(summary_rows)

    edges_df = edges_df.drop_duplicates(
        subset=[
            "patient_id",
            "source_node",
            "relationship",
            "target_node",
        ]
    ).reset_index(drop=True)

    nodes_df = nodes_df.drop_duplicates(
        subset=["node_id"]
    ).reset_index(drop=True)

    return edges_df, nodes_df, summary_df


def print_sample_graph(edges_df: pd.DataFrame, nodes_df: pd.DataFrame, patient_id: str | None = None) -> None:
    if edges_df.empty:
        print("No graph edges created.")
        return

    if patient_id is None:
        patient_id = edges_df["patient_id"].iloc[0]

    sample_edges = edges_df[edges_df["patient_id"] == patient_id].head(25)
    sample_nodes = nodes_df[nodes_df["patient_id"] == patient_id].head(25)

    print("\nSample graph")
    print("------------")
    print(f"Patient: {patient_id}")

    print("\nSample nodes")
    print(sample_nodes[["node_id", "node_type", "label"]])

    print("\nSample edges")
    print(
        sample_edges[
            [
                "source_node",
                "relationship",
                "target_node",
                "evidence",
            ]
        ]
    )


def run_knowledge_graph_agent(sample_patient_id: str | None = None):
    records = load_patient_records(PATIENT_RECORDS_PATH)

    edges_df, nodes_df, summary_df = build_all_graphs(records)

    edges_df.to_csv(OUTPUT_EDGES_PATH, index=False)
    nodes_df.to_csv(OUTPUT_NODES_PATH, index=False)
    summary_df.to_csv(OUTPUT_SUMMARY_PATH, index=False)

    print("\nKnowledge Graph Agent")
    print("---------------------")
    print(f"Patients processed: {summary_df['patient_id'].nunique()}")
    print(f"Total nodes: {len(nodes_df)}")
    print(f"Total edges: {len(edges_df)}")
    print(f"Saved edges: {OUTPUT_EDGES_PATH}")
    print(f"Saved nodes: {OUTPUT_NODES_PATH}")
    print(f"Saved summary: {OUTPUT_SUMMARY_PATH}")

    print_sample_graph(edges_df, nodes_df, sample_patient_id)

    return edges_df, nodes_df, summary_df


if __name__ == "__main__":
    run_knowledge_graph_agent()
