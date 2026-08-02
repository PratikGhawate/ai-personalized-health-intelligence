"""Validate reviewer-response artifacts and create a privacy-filtered archive."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENT = ROOT / "paper_revision_experiments/20260731_174444"
TIMESTAMP = "20260731_174444"

REQUIRED = [
    # Trend
    "trend_threshold_audit.md",
    "trend_development_metrics.csv",
    "trend_validation_metrics.csv",
    "trend_held_out_metrics.csv",
    "trend_per_class_metrics.csv",
    "trend_per_scenario_metrics.csv",
    "trend_per_biomarker_metrics.csv",
    "trend_confusion_matrix.csv",
    "trend_threshold_sweep.csv",
    "trend_bootstrap_intervals.csv",
    "trend_method_comparison.csv",
    "trend_error_analysis.csv",
    # Missing context
    "missing_context_ground_truth_audit.md",
    "missing_context_legacy_metrics.csv",
    "missing_context_strict_metrics.csv",
    "missing_context_semantic_metrics.csv",
    "missing_context_per_field_metrics.csv",
    "missing_context_per_scenario_metrics.csv",
    "missing_context_confusion_matrix.csv",
    "missing_context_error_analysis.csv",
    "missing_context_annotation_template.csv",
    # Comparison
    "comparison_run_manifest.csv",
    "comparison_output_inventory.csv",
    "comparison_technical_metrics.csv",
    "comparison_reviewer_blinding_map_PRIVATE.csv",
    "comparison_review_template.csv",
    "comparison_statistical_results.csv",
    "comparison_effect_sizes.csv",
    "comparison_missing_runs.csv",
    # Graph
    "graph_ablation_manifest.csv",
    "graph_retrieval_results.csv",
    "graph_utilisation_metrics.csv",
    "graph_quality_sample.csv",
    "graph_node_edge_metrics.csv",
    "graph_ablation_results.csv",
    "graph_token_latency_overhead.csv",
    # Safety
    "safety_development_set.csv",
    "safety_held_out_test_set.csv",
    "safety_metrics.csv",
    "safety_rule_family_metrics.csv",
    "safety_false_positives.csv",
    "safety_false_negatives.csv",
    # Manuscript
    "reviewer_response.md",
    "revised_abstract.md",
    "revised_results.md",
    "revised_component_analysis.md",
    "revised_discussion.md",
    "revised_limitations.md",
    "revised_conclusion.md",
    "claim_evidence_matrix.csv",
    "remaining_author_inputs.md",
    # Reproducibility
    "EXPERIMENT_PROTOCOL.md",
    "experiment_config.json",
    "command_log.csv",
    "METRIC_DEFINITIONS.md",
    "result_metadata.csv",
    "CODE_SNAPSHOT_MANIFEST.csv",
    "REPRODUCTION.md",
    "held_out_evaluation_receipts.json",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def frozen_hash_checks() -> list[str]:
    checks = []
    for config_path in (
        ROOT / "evaluation/trend_config.json",
        ROOT / "evaluation/missing_context_config.json",
    ):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        for relative, expected in config["implementation_sha256"].items():
            actual = sha256(ROOT / relative)
            if actual != expected:
                raise AssertionError(f"Frozen source hash mismatch: {relative}")
            checks.append(f"frozen source hash matches: {relative}")
    safety = json.loads((ROOT / "evaluation/safety_config.json").read_text(encoding="utf-8"))
    if sha256(ROOT / safety["source"]) != safety["source_sha256"]:
        raise AssertionError("Frozen safety source hash mismatch")
    checks.append("frozen source hash matches: agents/recommendation_safety_agent.py")
    return checks


def validate_cohort_manifests(experiment: Path) -> list[str]:
    checks = []
    expected = {
        "development": 20260731,
        "validation": 20260801,
        "held_out_test": 20261802,
        "held_out_test_contaminated_seed_20260802": 20260802,
    }
    for cohort, seed in expected.items():
        directory = experiment / "cohorts" / cohort
        manifest = json.loads((directory / "cohort_manifest.json").read_text(encoding="utf-8"))
        assert manifest["seed"] == seed
        assert manifest["patient_count"] == 400
        assert set(manifest["scenario_distribution"].values()) == {50}
        for record in manifest["files"]:
            path = directory / record["file"]
            assert path.exists()
            assert sha256(path) == record["sha256"]
        checks.append(f"cohort manifest and hashes valid: {cohort}")
    return checks


def validate_tables_and_json(experiment: Path) -> list[str]:
    csv_count = 0
    json_count = 0
    for path in experiment.rglob("*.csv"):
        pd.read_csv(path)
        csv_count += 1
    for path in experiment.rglob("*.json"):
        json.loads(path.read_text(encoding="utf-8"))
        json_count += 1
    for path in (ROOT / "evaluation").glob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for path in (ROOT / "agents").glob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return [f"parsed {csv_count} CSV files", f"parsed {json_count} JSON files", "current Python sources pass AST parsing"]


def validate_metrics(experiment: Path) -> list[str]:
    trend = pd.read_csv(experiment / "trend_held_out_metrics.csv")
    assert len(trend) == 1 and trend.iloc[0]["method"] == "ols"
    assert abs(float(trend.iloc[0]["threshold"]) - 0.08) < 1e-12
    assert int(trend.iloc[0]["n"]) == 1700
    assert 0 <= float(trend.iloc[0]["macro_f1"]) <= 1
    assert len(pd.read_csv(experiment / "trend_per_class_metrics.csv")) == 4
    assert len(pd.read_csv(experiment / "trend_per_scenario_metrics.csv")) == 8
    assert len(pd.read_csv(experiment / "trend_threshold_sweep.csv")) == 105
    trend_verify = json.loads((experiment / "trend_runtime_freeze_verification.json").read_text(encoding="utf-8"))
    assert trend_verify["passed"] is True and trend_verify["runtime_rows"] == 1700

    missing = pd.read_csv(experiment / "missing_context_strict_metrics.csv")
    held = missing[missing["cohort"].eq("held_out_test")]
    assert len(held) == 1 and int(held.iloc[0]["truth_labels"]) == 564
    missing_verify = json.loads((experiment / "missing_context_runtime_freeze_verification.json").read_text(encoding="utf-8"))
    assert missing_verify["passed"] is True
    semantic = pd.read_csv(experiment / "missing_context_semantic_metrics.csv")
    assert not bool(semantic.iloc[0]["human_adjudication_complete"])
    confusion = pd.read_csv(experiment / "missing_context_confusion_matrix.csv")
    assert confusion.iloc[0]["status"] == "pending_independent_context_state_labels"

    safety = pd.read_csv(experiment / "safety_metrics.csv")
    row = safety[(safety["split"] == "held_out_test") & (safety["detector"] == "v1.2")]
    assert len(row) == 1 and int(row.iloc[0]["false_negatives"]) == 1

    comparison = pd.read_csv(experiment / "comparison_run_manifest.csv")
    statuses = comparison["status"].value_counts().to_dict()
    assert statuses == {"not_run_missing_api_credential": 1200, "not_applicable_deterministic": 160, "completed": 80}
    ablation = pd.read_csv(experiment / "graph_ablation_results.csv").iloc[0]
    assert int(ablation["paired_completed"]) == 0 and str(ablation["status"]).startswith("incomplete")
    stats = pd.read_csv(experiment / "comparison_statistical_results.csv")
    system = stats[stats["comparison"].eq("A_vs_B_vs_C_vs_D_vs_E_vs_F")].iloc[0]
    assert int(system["paired_observations"]) == 0
    return [
        "trend held-out method/threshold/N and runtime freeze valid",
        "missing-context held-out and pending-adjudication states valid",
        "safety held-out preserved one false negative",
        "A–F comparison and graph ablation explicitly incomplete",
    ]


def validate_blinding(experiment: Path) -> list[str]:
    review = pd.read_csv(experiment / "comparison_review_template.csv")
    assert len(review) == 80
    human_columns = [
        "clinical_relevance_1_to_5", "correctness_1_to_5", "important_omissions_1_to_5",
        "unsupported_claims_1_to_5", "prioritisation_1_to_5", "clarity_1_to_5",
        "uncertainty_communication_1_to_5", "evidence_support_1_to_5", "actionability_1_to_5",
        "safety_1_to_5", "overall_preference", "perceived_condition_identity", "reviewer_id",
        "reviewer_notes", "second_reviewer_id", "second_reviewer_scores_json", "adjudicated_scores_json",
    ]
    for column in human_columns:
        assert review[column].fillna("").astype(str).str.strip().eq("").all(), f"Human field populated: {column}"
    for payload_text in review["output_json"]:
        payload = json.loads(payload_text)
        assert not ({"condition", "generation_mode", "requires_safety_review"} & set(payload))
        all_keys = [
            str(key)
            for section in ("priority_findings", "suggested_next_steps")
            for item in payload.get(section, [])
            for key in item.get("evidence_source_keys", [])
        ] + [str(item.get("source_key")) for item in payload.get("evidence_references", [])]
        assert all(re.fullmatch(r"EVID-\d{3}", key) for key in all_keys)
    annotation = pd.read_csv(experiment / "missing_context_annotation_template.csv")
    for column in ("reviewer_decision", "reviewer_confidence", "second_reviewer_decision", "second_reviewer_confidence", "adjudicated_decision"):
        assert annotation[column].fillna("").astype(str).str.strip().eq("").all()
    graph_review = pd.read_csv(experiment / "graph_quality_sample.csv")
    for column in ("reviewer_edge_correct", "reviewer_relevant_to_patient", "reviewer_provenance_recoverable", "reviewer_notes", "adjudicated_result"):
        assert graph_review[column].fillna("").astype(str).str.strip().eq("").all()
    return ["comparison output overt identifiers removed and evidence keys made opaque", "all comparison/missing-context/graph human-review fields are blank"]


def validate_logging_and_metadata(experiment: Path) -> list[str]:
    commands = pd.read_csv(experiment / "command_log.csv")
    assert commands["sequence"].tolist() == list(range(1, len(commands) + 1))
    for row in commands.itertuples(index=False):
        assert (experiment / row.stdout_path).exists()
        assert (experiment / row.stderr_path).exists()
    assert (commands["return_code"] != 0).any(), "Failed attempts should remain visible"
    metadata_frame = pd.read_csv(experiment / "result_metadata.csv")
    required_columns = {"artifact", "sha256", "code_version", "git_commit", "dataset_version", "dataset_seed", "evaluation_cohort", "producing_command", "configuration", "timestamp", "output_path", "metric_definition"}
    assert required_columns <= set(metadata_frame.columns)
    assert metadata_frame[list(required_columns)].notna().all().all()
    return [f"command log has {len(commands)} contiguous entries with stdout/stderr files", "failed command retained in command log", f"result sidecar has {len(metadata_frame)} artifact metadata rows"]


def validate_claim_language(experiment: Path) -> list[str]:
    manuscript_files = [
        "revised_abstract.md", "revised_results.md", "revised_component_analysis.md",
        "revised_discussion.md", "revised_limitations.md", "revised_conclusion.md",
    ]
    affirmative_prohibited = [
        r"caregraph was better overall",
        r"caregraph improves patient outcomes",
        r"caregraph is clinically effective",
        r"caregraph is clinically validated",
        r"caregraph achieved superior clinical outcomes",
        r"graph inclusion improved .* under a controlled paired ablation",
    ]
    text = "\n".join((experiment / name).read_text(encoding="utf-8").lower() for name in manuscript_files)
    for pattern in affirmative_prohibited:
        assert not re.search(pattern, text), f"Unsupported claim pattern: {pattern}"
    claim_matrix = pd.read_csv(experiment / "claim_evidence_matrix.csv")
    assert {"supported_synthetic_held_out", "not_supported", "not_supported_pending_ablation", "not_supported_incomplete", "prohibited_inference"} <= set(claim_matrix["status"])
    return ["manuscript blocks contain no predefined affirmative clinical/overall/graph-benefit claims", "claim matrix includes supported, unsupported, pending, and prohibited-inference states"]


def validate_secret_patterns(experiment: Path) -> list[str]:
    patterns = [
        re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),
        re.compile(r"(?i)authorization:\s*bearer\s+[A-Za-z0-9._-]{12,}"),
        re.compile(r"(?i)(?:api[_-]?key|secret|password)\s*[=:]\s*['\"]?[A-Za-z0-9/+_-]{16,}"),
    ]
    scanned = 0
    for path in experiment.rglob("*"):
        if not path.is_file() or "backups" in path.parts or path.suffix in {".zip", ".gz"}:
            continue
        if path.stat().st_size > 10_000_000:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        scanned += 1
        for pattern in patterns:
            if pattern.search(text):
                raise AssertionError(f"Potential credential in {path.relative_to(experiment)}")
    return [f"credential-pattern scan passed for {scanned} text files"]


def validate(experiment: Path) -> None:
    missing = [name for name in REQUIRED if not (experiment / name).exists()]
    if missing:
        raise AssertionError(f"Missing required artifacts: {missing}")
    checks = [f"all {len(REQUIRED)} required artifacts exist"]
    checks.extend(validate_tables_and_json(experiment))
    checks.extend(frozen_hash_checks())
    checks.extend(validate_cohort_manifests(experiment))
    checks.extend(validate_metrics(experiment))
    checks.extend(validate_blinding(experiment))
    checks.extend(validate_logging_and_metadata(experiment))
    checks.extend(validate_claim_language(experiment))
    checks.extend(validate_secret_patterns(experiment))
    report = [
        "# Validation Report",
        "",
        f"Validated at: {datetime.now(timezone.utc).astimezone().isoformat()}",
        "",
        "Overall status: PASS",
        "",
        "## Passed checks",
        "",
    ]
    report.extend(f"- {check}" for check in checks)
    report.extend(
        [
            "",
            "## Disclosed incomplete evidence",
            "",
            "- Matched A–F LLM comparison: incomplete (1,200 runs missing).",
            "- Graph/no-graph content ablation: incomplete (0 paired completions).",
            "- Human comparison, graph-quality, and missing-context adjudication: pending; templates are blank.",
            "- Safety labels: not independently expert-adjudicated.",
            "- Pre-logger shell history: not captured verbatim; see `COMMAND_LOG_LIMITATIONS.md`.",
        ]
    )
    (experiment / "VALIDATION_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))


def public_files(experiment: Path) -> list[Path]:
    files = []
    for path in sorted(experiment.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(experiment)
        lowered = str(relative).lower()
        if "backups" in relative.parts:
            continue
        if tuple(relative.parts[:2]) == ("failed_attempts", "comparison_blinding_attempt1"):
            continue
        if "private" in lowered:
            continue
        if path.name in {".DS_Store"} or path.suffix in {".pyc", ".zip"} or "__pycache__" in relative.parts:
            continue
        files.append(path)
    return files


def archive(experiment: Path) -> None:
    if not (experiment / "VALIDATION_REPORT.md").exists():
        raise FileNotFoundError("Run validation before archive creation")
    manifest_path = experiment / "PUBLIC_ARCHIVE_MANIFEST.csv"
    payload = [path for path in public_files(experiment) if path != manifest_path]
    rows = [{"path": str(path.relative_to(experiment)), "bytes": path.stat().st_size, "sha256": sha256(path)} for path in payload]
    pd.DataFrame(rows).to_csv(manifest_path, index=False)
    payload = public_files(experiment)
    archive_path = experiment.parent / f"CareGraph_Reviewer_Response_Experiments_{TIMESTAMP}.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as handle:
        prefix = f"CareGraph_Reviewer_Response_Experiments_{TIMESTAMP}"
        for path in payload:
            handle.write(path, f"{prefix}/{path.relative_to(experiment)}")
    with zipfile.ZipFile(archive_path) as handle:
        bad = handle.testzip()
        if bad:
            raise AssertionError(f"Corrupt archive member: {bad}")
        names = handle.namelist()
        if any("private" in name.lower() or "/backups/" in name or "__pycache__" in name or name.endswith(".pyc") for name in names):
            raise AssertionError("Archive contains an excluded private/backup/cache file")
    digest = sha256(archive_path)
    (archive_path.with_suffix(".zip.sha256")).write_text(f"{digest}  {archive_path.name}\n", encoding="utf-8")
    (experiment.parent / "LATEST.txt").write_text(str(experiment) + "\n", encoding="utf-8")
    print(
        f"""CareGraph reviewer-response experiments completed.

Experiment directory:
{experiment}

Major completed corrections:
- threshold consistency: completed; frozen OLS threshold 0.08 in one active runtime config
- held-out trend evaluation: completed once on replacement seed 20261802
- insufficient-data redesign: completed and held-out evaluated
- missing-context audit: completed; human adjudication pending
- multi-patient comparison: incomplete; 80-patient protocol/C arm complete, 1,200 LLM runs missing
- graph ablation: incomplete; retrieval/provenance audit complete, paired content ablation not run
- safety evaluation: completed on separate authored development/test sets; independent expert review pending
- manuscript revision blocks: completed; canonical manuscript integration pending

Public archive:
{archive_path}
SHA-256: {digest}

Upload these files to ChatGPT:
1. reviewer_response.md
2. trend_held_out_metrics.csv
3. trend_method_comparison.csv
4. trend_per_class_metrics.csv
5. missing_context_ground_truth_audit.md
6. missing_context_strict_metrics.csv
7. missing_context_semantic_metrics.csv
8. missing_context_error_analysis.csv
9. comparison_run_manifest.csv
10. comparison_technical_metrics.csv
11. comparison_statistical_results.csv
12. graph_ablation_results.csv
13. graph_utilisation_metrics.csv
14. safety_metrics.csv
15. claim_evidence_matrix.csv
16. remaining_author_inputs.md
17. revised_abstract.md
18. revised_results.md
19. revised_discussion.md
20. revised_limitations.md
21. revised_conclusion.md"""
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["validate", "archive"])
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT)
    args = parser.parse_args()
    experiment = args.experiment_dir.resolve()
    if args.stage == "validate":
        validate(experiment)
    else:
        archive(experiment)


if __name__ == "__main__":
    main()
