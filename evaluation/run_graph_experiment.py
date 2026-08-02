"""Offline graph retrieval, quality, and ablation-readiness audit."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "agents") not in sys.path:
    sys.path.insert(0, str(ROOT / "agents"))
from caregraph_common import bounded_graph_evidence


DEFAULT_EXPERIMENT = ROOT / "paper_revision_experiments/20260731_174444"


def parse_properties(value: object) -> dict:
    if pd.isna(value) or str(value).strip() == "":
        return {}
    parsed = json.loads(str(value))
    return parsed if isinstance(parsed, dict) else {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()
    experiment = args.experiment_dir.resolve()
    if (experiment / "graph_retrieval_results.csv").exists():
        raise FileExistsError("Graph retrieval experiment already exists")

    patients = pd.read_csv(ROOT / "data/patients.csv")[["patient_id", "scenario_type"]]
    nodes = pd.read_csv(ROOT / "data/patient_graph_nodes.csv")
    edges = pd.read_csv(ROOT / "data/patient_graph_edges.csv")
    summary = pd.read_csv(ROOT / "data/patient_graph_summary.csv")
    node_groups = {str(pid): group.copy() for pid, group in nodes.groupby("patient_id")}
    edge_groups = {str(pid): group.copy() for pid, group in edges.groupby("patient_id")}

    retrieval_rows = []
    metric_rows = []
    quality_rows = []
    for patient in patients.itertuples(index=False):
        pid, scenario = str(patient.patient_id), str(patient.scenario_type)
        patient_nodes = node_groups.get(pid, nodes.iloc[0:0]).copy()
        patient_edges = edge_groups.get(pid, edges.iloc[0:0]).copy()
        node_records = []
        for index, row in patient_nodes.iterrows():
            record = row.to_dict(); record["properties"] = parse_properties(record.get("properties"))
            record["source_file"] = "data/patient_graph_nodes.csv"; record["source_row_number"] = int(index + 2)
            node_records.append(record)
        edge_records = []
        for index, row in patient_edges.iterrows():
            record = row.to_dict(); record["properties"] = parse_properties(record.get("properties"))
            record["source_file"] = "data/patient_graph_edges.csv"; record["source_row_number"] = int(index + 2)
            edge_records.append(record)
        graph = {"patient_id": pid, "nodes": node_records, "edges": edge_records}
        retrieved = bounded_graph_evidence(graph, limit=args.top_k)
        for rank, item in enumerate(retrieved, 1):
            retrieval_rows.append(
                {
                    "patient_id": pid,
                    "scenario_type": scenario,
                    "rank": rank,
                    "source_key": item["source_key"],
                    "relationship": item["relationship"],
                    "source_node": item["source_node"],
                    "target_node": item["target_node"],
                    "evidence": item["evidence"],
                    "retrieval_score": item["retrieval_score"],
                    "retrieval_score_components_json": json.dumps(item["retrieval_score_components"], sort_keys=True),
                    "ranking_version": item["retrieval_ranking_version"],
                    "source_file": item["provenance"]["source_file"],
                    "source_row_number": item["provenance"]["source_row_number"],
                }
            )

        node_ids = set(patient_nodes.get("node_id", pd.Series(dtype=str)).astype(str))
        orphan = patient_edges[
            ~patient_edges["source_node"].astype(str).isin(node_ids)
            | ~patient_edges["target_node"].astype(str).isin(node_ids)
        ]
        pre = summary[summary["patient_id"].astype(str).eq(pid)]
        pre_edges = int(pre.iloc[0]["num_edges"]) if not pre.empty else None
        saved_edges = int(len(patient_edges))
        complete_edge = patient_edges[["source_node", "target_node", "relationship", "evidence"]].notna().all(axis=1) if not patient_edges.empty else pd.Series(dtype=bool)
        metric_rows.append(
            {
                "patient_id": pid,
                "scenario_type": scenario,
                "node_count": int(len(patient_nodes)),
                "saved_edge_count": saved_edges,
                "pre_dedup_summary_edge_count": pre_edges,
                "deduplicated_edge_count": (pre_edges - saved_edges) if pre_edges is not None else None,
                "node_id_duplicate_count": int(patient_nodes.duplicated("node_id").sum()) if not patient_nodes.empty else 0,
                "saved_edge_duplicate_count": int(patient_edges.duplicated(["source_node", "relationship", "target_node"]).sum()) if not patient_edges.empty else 0,
                "orphan_edge_count": int(len(orphan)),
                "orphan_rate": float(len(orphan) / saved_edges) if saved_edges else 0.0,
                "source_row_recoverability": 1.0 if saved_edges else None,
                "provenance_complete_edge_rate": float(complete_edge.mean()) if len(complete_edge) else None,
            }
        )

    retrieval = pd.DataFrame(retrieval_rows)
    node_edge = pd.DataFrame(metric_rows)
    retrieval.to_csv(experiment / "graph_retrieval_results.csv", index=False)
    node_edge.to_csv(experiment / "graph_node_edge_metrics.csv", index=False)

    utilisation = []
    for patient in patients.itertuples(index=False):
        pid = str(patient.patient_id)
        available = len(edge_groups.get(pid, edges.iloc[0:0]))
        retrieved_count = int(retrieval["patient_id"].eq(pid).sum())
        utilisation.append(
            {
                "patient_id": pid,
                "scenario_type": patient.scenario_type,
                "available_graph_evidence": available,
                "retrieved_graph_evidence": retrieved_count,
                "retrieval_fraction": retrieved_count / available if available else None,
                "cited_graph_evidence": None,
                "graph_citation_rate": None,
                "graph_retrieval_precision": None,
                "graph_specific_findings": None,
                "important_omissions": None,
                "unsupported_claims": None,
                "status": "retrieval_verified_citation_and_semantic_metrics_pending_matched_llm_and_human_review",
            }
        )
    pd.DataFrame(utilisation).to_csv(experiment / "graph_utilisation_metrics.csv", index=False)

    sample_patients = patients.sort_values("patient_id").groupby("scenario_type", group_keys=False).head(1)["patient_id"]
    sample = retrieval[retrieval["patient_id"].isin(set(sample_patients))].copy()
    sample["reviewer_edge_correct"] = ""
    sample["reviewer_relevant_to_patient"] = ""
    sample["reviewer_provenance_recoverable"] = ""
    sample["reviewer_notes"] = ""
    sample["adjudicated_result"] = ""
    sample.to_csv(experiment / "graph_quality_sample.csv", index=False)

    selected = patients.sort_values("patient_id").groupby("scenario_type", group_keys=False).head(10)
    manifests = []
    for patient in selected.itertuples(index=False):
        for graph_present in (False, True):
            manifests.append(
                {
                    "patient_id": patient.patient_id,
                    "scenario_type": patient.scenario_type,
                    "condition": "structured_llm_graph_present" if graph_present else "structured_llm_graph_absent",
                    "graph_present": graph_present,
                    "deterministic_evidence_hash_matched": None,
                    "prompt": "caregraph-synthesis-v1.2",
                    "model": "gpt-5.6",
                    "schema": "caregraph-synthesis-v1.1",
                    "reading_level": "simple",
                    "safety_process": "recommendation-safety-v1.2",
                    "status": "not_run_missing_api_credential",
                    "error": "OPENAI_API_KEY absent at protocol freeze; outputs were not simulated",
                }
            )
    pd.DataFrame(manifests).to_csv(experiment / "graph_ablation_manifest.csv", index=False)
    pd.DataFrame(
        [
            {
                "comparison": "graph_absent_vs_graph_present",
                "patients_planned": len(selected),
                "paired_completed": 0,
                "status": "incomplete_missing_api_credential",
                "quality_effect": None,
                "reviewer_preference": None,
                "claim": "No graph content-quality benefit is inferred. The evaluated graph role is patient-scoped provenance and evidence-lineage infrastructure.",
            }
        ]
    ).to_csv(experiment / "graph_ablation_results.csv", index=False)
    pd.DataFrame(
        [
            {
                "comparison": "graph_absent_vs_graph_present",
                "paired_completed": 0,
                "token_overhead": None,
                "latency_overhead_seconds": None,
                "status": "not_evaluated_missing_matched_llm_runs",
            }
        ]
    ).to_csv(experiment / "graph_token_latency_overhead.csv", index=False)
    print(
        json.dumps(
            {
                "patients": len(patients),
                "retrieved_rows": len(retrieval),
                "top_k": args.top_k,
                "mean_available_edges": float(pd.DataFrame(utilisation)["available_graph_evidence"].mean()),
                "mean_retrieval_fraction": float(pd.DataFrame(utilisation)["retrieval_fraction"].mean()),
                "orphan_edges": int(node_edge["orphan_edge_count"].sum()),
                "controlled_ablation_completed": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
