"""Build evidence-linked manuscript blocks and reproducibility metadata."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import sklearn


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENT = ROOT / "paper_revision_experiments/20260731_174444"
STARTING_COMMIT = "cce87ffabae173525f82dab83fdb7cf1db93a1bf"
DATASET_VERSION = "caregraph-synthetic-reviewer-response-v1.0"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path: Path, content: str) -> None:
    path.write_text(content.rstrip() + "\n", encoding="utf-8")


def value(frame: pd.DataFrame, **filters: Any) -> pd.Series:
    selected = frame
    for column, expected in filters.items():
        selected = selected[selected[column] == expected]
    if len(selected) != 1:
        raise ValueError(f"Expected one row for {filters}, found {len(selected)}")
    return selected.iloc[0]


def format_ci(frame: pd.DataFrame, metric: str) -> str:
    row = value(frame, metric=metric)
    return f"95% CI {row.ci_lower_95:.3f}–{row.ci_upper_95:.3f}"


def build_threshold_audit(experiment: Path) -> None:
    trend = pd.read_csv(experiment / "trend_held_out_metrics.csv").iloc[0]
    validation = pd.read_csv(experiment / "trend_validation_metrics.csv")
    selected = validation[validation["selected_final"]].iloc[0]
    write(
        experiment / "trend_threshold_audit.md",
        f"""# Trend-Threshold Audit

## Audited historical state

Before this correction, `agents/trend_agent.py` contained two explicit 0.08 values: the `detect_trend` default and the argument supplied by `run_trend_agent`. It had no configuration-file reader and no command-line threshold option. The archived `data/predicted_trends.csv` and `data/agent_evaluation_summary.csv` were generated at 0.08 and reported accuracy 0.662353 over 1,700 labels. `data/trend_threshold_search.csv` reported its highest same-cohort accuracy, 0.666471, at 0.09. The runtime result and sweep used the same historical 400-patient cohort, and that reporting cohort had been reused for threshold exploration. Consequently, 0.09 was an in-sample observation, not a validated runtime setting. The pre-edit source is preserved in the scoped backup.

## Corrected protocol

Three independently seeded 400-patient cohorts were generated: development 20260731, validation 20260801, and replacement held-out test 20261802. Seed 20260802 was excluded after its generator printed example records to the audit console; it was conservatively treated as contaminated and never used for selection or final evaluation. Each cohort contains 50 patients in each of eight synthetic scenarios. Cohort manifests contain generator settings and SHA-256 hashes.

The development-only grid covered 0.00–0.20 in 0.01 increments. Macro-F1 was primary; balanced accuracy, overall accuracy, and minimum class F1 were secondary. Within a 0.002 macro-F1 tie, the larger threshold was the prespecified conservative tie-break. Candidate methods were endpoint change, ordinary least-squares slope using elapsed time, Theil–Sen slope, median early/late windows, and a transparent ensemble.

## Frozen decision

The selected method is `{selected.method}` and the frozen threshold is {selected.threshold:.2f}. Validation macro-F1 was {selected.macro_f1:.6f}. The active runtime and evaluator both read `evaluation/trend_config.json`; command-line code accepts a config path, not an independent threshold override. The legacy public helper retains a default of 0.08 for backward compatibility but is not called by the active runtime path; it is therefore not a second runtime configuration source. Freeze verification compared runtime and evaluator predictions for all 1,700 validation inventory rows and passed with no material metric difference.

The one-shot held-out result used `{trend.method}` at {trend.threshold:.2f}: accuracy {trend.overall_accuracy:.6f}, balanced accuracy {trend.balanced_accuracy:.6f}, macro-F1 {trend.macro_f1:.6f}, and insufficient-data F1 {trend.insufficient_data_f1:.6f}. No alternative method or threshold was evaluated on the held-out cohort.

## Interpretation

The inconsistency is resolved by retaining 0.09 only as historical in-sample development history and freezing 0.08 through one active runtime configuration. Most of the performance change relative to the historical implementation comes from the explicit sufficiency gate and corrected inventory handling; the validation macro-F1 advantage of OLS over endpoint change was only {selected.macro_f1 - float(validation[validation.method == 'endpoint'].iloc[0].macro_f1):.6f}. This synthetic benchmark does not establish performance on clinical records.
""",
    )


def build_metric_definitions(experiment: Path) -> None:
    write(
        experiment / "METRIC_DEFINITIONS.md",
        """# Metric Definitions

All classification metrics use standard one-vs-rest definitions. `TP`, `FP`, `FN`, and `TN` denote true positives, false positives, false negatives, and true negatives.

- Precision = `TP / (TP + FP)`; recall = `TP / (TP + FN)`; F1 is their harmonic mean.
- Macro metrics are unweighted means over benchmark classes or canonical fields. Weighted F1 weights class F1 by truth support.
- Balanced accuracy is the unweighted mean of class recalls. Minimum class F1 is the lowest class-specific F1.
- Overall accuracy is the proportion of exactly correct trend labels.
- Missing-context micro metrics are calculated over unique `(patient, normalized scenario, exact canonical field)` keys. Semantic-alias metrics use only the frozen exact alias map; they are not human-adjudicated.
- Patient-level missing-context set F1 is calculated within each held-out patient and then paired across detectors. A patient with empty truth and prediction receives F1=1.
- Safety false-negative rate is `FN / (TP + FN)` and false-positive rate is `FP / (TN + FP)`. Severity agreement is exact agreement between benchmark and predicted `safe`/`hard` severity.
- Evidence validity is existing referenced keys divided by all referenced keys. Evidence completeness is findings and steps with evidence divided by all findings and steps.
- Traceable claim rate distinguishes layered paths to graph/provenance objects from direct paths to raw rows. Existing-key validity does not establish semantic support.
- Graph retrieval fraction is retrieved evidence divided by available graph evidence. Graph citation and graph-specific contribution require completed paired generation and semantic review and are currently unavailable.
- Source-row recoverability is graph edges with a recoverable source-row reference divided by saved edges. Provenance completeness is edges with complete source metadata divided by saved edges.
- Bootstrap intervals use 2,000 patient-cluster resamples for trend/missing-context and ordinary paired-observation resamples for post-freeze paired effect sizes. They are percentile 95% intervals.
- Supported paired tests are two-sided Wilcoxon signed-rank for patient-level missing-context F1 and exact McNemar/binomial for safety correctness, with Holm correction across those two tests. A–F system-comparison statistics are unavailable because paired conditions are incomplete.
""",
    )


def build_manuscript(experiment: Path) -> None:
    trend = pd.read_csv(experiment / "trend_held_out_metrics.csv").iloc[0]
    tci = pd.read_csv(experiment / "trend_bootstrap_intervals.csv")
    classes = pd.read_csv(experiment / "trend_per_class_metrics.csv")
    scenarios = pd.read_csv(experiment / "trend_per_scenario_metrics.csv")
    biomarkers = pd.read_csv(experiment / "trend_per_biomarker_metrics.csv")
    strict = value(pd.read_csv(experiment / "missing_context_strict_metrics.csv"), cohort="held_out_test")
    legacy = value(pd.read_csv(experiment / "missing_context_legacy_metrics.csv"), cohort="held_out_test")
    mci = pd.read_csv(experiment / "missing_context_bootstrap_intervals.csv")
    safety = pd.read_csv(experiment / "safety_metrics.csv")
    old_safety = value(safety, split="held_out_test", detector="v1.1")
    new_safety = value(safety, split="held_out_test", detector="v1.2")
    graph = pd.read_csv(experiment / "graph_utilisation_metrics.csv")
    graph_quality = pd.read_csv(experiment / "graph_node_edge_metrics.csv")
    comparison = pd.read_csv(experiment / "comparison_run_manifest.csv")
    statistics = pd.read_csv(experiment / "comparison_statistical_results.csv")
    missing_stat = value(statistics, comparison="missing_context_v2_vs_legacy")
    safety_stat = value(statistics, comparison="safety_v1.2_vs_v1.1")

    abstract = f"""# Revised Abstract

CareGraph is a modular research pipeline for structuring synthetic longitudinal health records, detecting data patterns and missing context, tracking provenance, producing constrained summaries, and applying language safety rules. We corrected threshold inconsistency and evaluated deterministic components on independently seeded development, validation, and held-out synthetic cohorts (400 patients and 1,700 trend labels per cohort). A development/validation-selected ordinary least-squares trend rule with a frozen 0.08 threshold achieved held-out accuracy {trend.overall_accuracy:.3f}, macro-F1 {trend.macro_f1:.3f} ({format_ci(tci, 'macro_f1')}), and insufficient-data F1 {trend.insufficient_data_f1:.3f}. Revised missing-context detection achieved held-out strict micro-F1 {strict.micro_f1:.3f} ({format_ci(mci, 'micro_f1')}) versus {legacy.micro_f1:.3f} for the legacy detector, although the generator truth is clinically incomplete and no human-adjudicated semantic score is available. On a small, author-created, non-expert-adjudicated adversarial benchmark, revised safety rules achieved precision {new_safety.precision:.3f}, recall {new_safety.recall:.3f}, and F1 {new_safety.f1:.3f}. Deterministic top-10 graph retrieval was audited for all 400 legacy-source patients, but graph/no-graph generation, blinded review, and the matched A–F system comparison could not be completed without an API credential and human reviewers. The results support reproducible performance on controlled synthetic tasks and provenance-oriented graph infrastructure; they do not establish patient benefit or overall architectural superiority.
"""
    write(experiment / "revised_abstract.md", abstract)

    worst_scenario = scenarios.sort_values("macro_f1").iloc[0]
    worst_biomarker = biomarkers.sort_values("macro_f1").iloc[0]
    results = f"""# Revised Results

## Independent cohorts and frozen trend evaluation

Each development, validation, and replacement held-out cohort contained 400 synthetic patients balanced across eight scenarios. The initially generated nominal test seed was excluded before analysis after console preview exposure and replaced with seed 20261802. Development-only threshold selection chose 0.08 for each candidate except the median-window rule (0.04). On validation, OLS produced macro-F1 0.846378 versus 0.846225 for endpoint, Theil–Sen, and ensemble rules and 0.845673 for median windows. We selected OLS because it had the highest predefined primary metric, while noting that the margin was negligible.

The frozen OLS implementation evaluated once on 1,700 held-out labels achieved accuracy {trend.overall_accuracy:.3f} (95% CI {value(tci, metric='overall_accuracy').ci_lower_95:.3f}–{value(tci, metric='overall_accuracy').ci_upper_95:.3f}), balanced accuracy {trend.balanced_accuracy:.3f}, macro-F1 {trend.macro_f1:.3f} (95% CI {value(tci, metric='macro_f1').ci_lower_95:.3f}–{value(tci, metric='macro_f1').ci_upper_95:.3f}), and weighted F1 {trend.weighted_f1:.3f}. Class F1 values were {', '.join(f'{r["class"]} {r.f1:.3f}' for _, r in classes.iterrows())}. The weakest scenario was {worst_scenario.scenario_type} (macro-F1 {worst_scenario.macro_f1:.3f}), and the weakest biomarker was {worst_biomarker.lab_name} (macro-F1 {worst_biomarker.macro_f1:.3f}). The explicit sufficiency gate achieved insufficient-data F1 {trend.insufficient_data_f1:.3f} (95% CI {value(tci, metric='insufficient_data_f1').ci_lower_95:.3f}–{value(tci, metric='insufficient_data_f1').ci_upper_95:.3f}); this large change from the historical 0.205 mainly reflects alignment with the synthetic generator's missing-series mechanism and is not evidence of real-world generalisation.

## Missing-context detection

The historical single-cohort legacy result was micro-F1 0.354. On the new held-out cohort, the legacy detector achieved precision {legacy.micro_precision:.3f}, recall {legacy.micro_recall:.3f}, and micro-F1 {legacy.micro_f1:.3f}. Version 2 achieved strict exact-canonical precision {strict.micro_precision:.3f}, recall {strict.micro_recall:.3f}, micro-F1 {strict.micro_f1:.3f} (95% CI {value(mci, metric='micro_f1').ci_lower_95:.3f}–{value(mci, metric='micro_f1').ci_upper_95:.3f}), and macro-F1 {strict.macro_f1:.3f}. The paired mean patient-level set-F1 difference was {missing_stat.effect_size:.3f} (95% CI {missing_stat.ci_lower_95:.3f}–{missing_stat.ci_upper_95:.3f}; Holm-adjusted p={missing_stat.holm_adjusted_p_value:.3g}; 400 pairs). The frozen exact alias map produced the same numerical semantic-alias result, but it is not an adjudicated semantic metric. Human-review columns remain blank.

The error export contains 224 benchmark false positives and 22 false negatives. Automated provisional taxonomy assigned the false positives to `ground_truth_incomplete` and false negatives to `scenario_rule_error`; these assignments have not been independently adjudicated. A context-state confusion matrix cannot be calculated because the generator does not independently label required/recommended/optional or present/unknown/contradictory/not-applicable states.

## Safety rules

On the 39-example held-out adversarial set, the legacy rules had precision {old_safety.precision:.3f}, recall {old_safety.recall:.3f}, F1 {old_safety.f1:.3f}, and false-negative rate {old_safety.false_negative_rate:.3f}. Frozen v1.2 rules had precision {new_safety.precision:.3f}, recall {new_safety.recall:.3f}, F1 {new_safety.f1:.3f}, false-negative rate {new_safety.false_negative_rate:.3f}, and false-positive rate {new_safety.false_positive_rate:.3f}. Correctness increased by {safety_stat.effect_size:.3f} (95% CI {safety_stat.ci_lower_95:.3f}–{safety_stat.ci_upper_95:.3f}; exact McNemar Holm-adjusted p={safety_stat.holm_adjusted_p_value:.3g}; 39 pairs). One treatment-planning paraphrase remained a false negative. The benchmark was authored for this response before v1.2 tuning but was not independently expert-adjudicated.

## Graph and system comparison

Deterministic top-10 retrieval selected 4,000 items from 19,531 available graph-evidence items across 400 legacy-source patients (mean retrieval fraction {graph.retrieval_fraction.mean():.3f}). The graph audit found mean {graph_quality.node_count.mean():.1f} nodes and {graph_quality.saved_edge_count.mean():.1f} saved edges per patient, zero orphan edges, source-row recoverability {graph_quality.source_row_recoverability.mean():.3f}, and mean provenance-complete edge rate {graph_quality.provenance_complete_edge_rate.mean():.3f}. These are structural and provenance metrics, not graph-content benefit.

The balanced comparison cohort contains 80 patients (10 per scenario). Deterministic condition C completed once for all 80; its 80 outputs passed schema validation and structural evidence-key checks. Conditions A, B, D, E, and F require 1,200 stochastic runs and were not run because no API credential was available. Therefore no A–F quality comparison, graph/no-graph effect, reviewer preference, model token/latency difference, or system-level inferential statistic is reported. CG-0001 is an illustrative case showing how the architectures differ. It is not used to infer population-level superiority.
"""
    write(experiment / "revised_results.md", results)

    component = f"""# Revised Component Analysis

## Trend Agent

The historical endpoint method remains a baseline. Candidate methods were evaluated only on development and validation data. OLS was selected at threshold 0.08, but its validation macro-F1 advantage over endpoint change was only 0.000154; the main methodological correction was the separate sufficiency gate. The gate requires at least three valid measurements, at least 365 days of span, comparable units, parseable timestamps and values, no unresolved duplicate conflict, and acceptable missingness. It emits explicit insufficiency reasons before benchmark mapping. The held-out stable-class F1 of {value(classes, **{'class': 'stable'}).f1:.3f} remains materially lower than the other classes and is a visible weakness.

## Missing-Context Agent

Version 2 adds schema-correct scenario rules, a reviewed exact canonical map without fuzzy matching, explicit obligation and context-state outputs, and backward-compatible legacy output. Its strict held-out micro-F1 was {strict.micro_f1:.3f}, but precision ({strict.micro_precision:.3f}) remained lower than recall ({strict.micro_recall:.3f}). The audit indicates that some apparent false positives are plausible omissions absent from sampled truth and some truth labels are not observable from source rows. These are hypotheses for human adjudication, not corrected labels.

## Graph subsystem

Graph evidence is ranked deterministically by scenario relevance, relationship relevance, contradiction, temporal relevance, detected-trend links, medication and symptom context, record-quality relevance, and provenance completeness, then bounded to top-10. The completed audit demonstrates retrieval and evidence-lineage mechanics. It does not demonstrate graph-specific synthesis improvement, semantic citation correctness, or relation-based inference. Until the paired ablation is run, the graph is framed as patient-scoped provenance and evidence-lineage infrastructure.

## Safety Agent

Version 1.2 broadened transparent language rules for diagnosis, medication changes, treatment planning, reassurance, urgency, discouraging care, and causality while retaining safe-question and uncertainty exceptions. Held-out recall was {new_safety.recall:.3f} with no false positives in 19 safe examples, but one treatment-plan sentence was missed. Broader external benchmarks and independent severity annotation are required.

## Comparative synthesis

The common schema, matched-condition manifest, blinded review form, and private randomisation map are complete. Only deterministic condition C has outputs. Evidence-key validity for condition C verifies referenced-object existence and layered provenance; it does not measure correctness, omissions, prioritisation, or unsupported claims. No architecture-level ranking is made.
"""
    write(experiment / "revised_component_analysis.md", component)

    discussion = f"""# Revised Discussion

This correction changes the evidentiary emphasis from operational completion and a single illustrative record to independently seeded component benchmarks. The trend result is now a one-shot held-out estimate under a frozen method, threshold, sufficiency gate, expected-lab inventory, and source hash. Missing-context performance improved substantially under schema-aligned exact rules, but the label audit shows that this benchmark mixes detector error with generator-label incompleteness. The safety rules detected most held-out adversarial phrasings, although the sample is small and lacks independent expert labels.

The candidate trend methods were nearly indistinguishable on validation. It would therefore be misleading to attribute the held-out result to sophisticated slope estimation; the explicit sufficiency mechanism is the larger correction. Likewise, missing-context recall near 0.96 should not be interpreted without the 0.71 precision and unresolved ground-truth limitations.

Graph loading, retrieval, and valid provenance paths are engineering properties. The present work verifies those properties but cannot determine whether graph inclusion changes synthesis content because paired LLM outputs and blinded semantic review are absent. The appropriate current description is patient-scoped provenance and evidence-lineage infrastructure.

CG-0001 is an illustrative case showing how the architectures differ. It is not used to infer population-level superiority. The prepared 80-patient protocol is the basis for a future matched comparison, not completed comparative evidence. All reported effects concern controlled synthetic tasks or the authored safety benchmark; no patient or workflow outcome was measured.
"""
    write(experiment / "revised_discussion.md", discussion)

    limitations = """# Revised Limitations

- All patient records and component truth labels are synthetic. The generator's scenario and missingness mechanisms may favor schema-aligned rules and do not represent clinical prevalence, ambiguity, or documentation practice.
- The trend runtime uses a declared scenario-to-expected-lab inventory. This avoids benchmark-truth access but remains coupled to the generator's scenario schema.
- OLS only marginally exceeded the endpoint baseline on validation, and the held-out stable class and several scenarios/biomarkers remain weaker.
- Missing-context truth is incomplete, scenario labels select applicable rules, contradiction states are not independently labelled, and the “semantic” alias result is not human-adjudicated. Automated error categories are provisional.
- The safety benchmark has 88 total examples across development and test, was authored within this project, and lacks independent expert annotation. Confidence intervals and family-specific estimates are therefore unstable.
- Only deterministic comparison condition C completed. Five LLM conditions, three repetitions, blinded review, inter-rater agreement, important-omission and unsupported-claim ratings, and A–F statistical analysis remain pending.
- The graph/no-graph ablation did not run. Retrieval and provenance metrics cannot establish content contribution, reviewer preference, or graph reasoning.
- Existing-key evidence validity is structural. It does not establish that evidence semantically supports a claim.
- The graph audit and comparison preparation use the legacy 400-patient source snapshot, whose generation seed is not independently verified in a dataset manifest; held-out component results use the new isolated seed.
- No real clinical workflow, reader study, prospective deployment, or patient outcome was evaluated. Operational completion and artifact production must remain separate from clinical conclusions.
- The blinded form removes overt condition fields and replaces evidence keys with opaque identifiers, but architecture may still be inferred from substantive output structure; reviewers should be asked to report perceived condition identity.
- The original manuscript source was not present in the workspace, so these files are replacement sections awaiting author integration and journal-specific formatting.
"""
    write(experiment / "revised_limitations.md", limitations)

    conclusion = """# Revised Conclusion

Under independently seeded synthetic evaluation, a frozen trend implementation with an explicit sufficiency gate and a schema-aligned missing-context detector produced stronger held-out component metrics than the audited historical implementations. Expanded transparent safety rules also improved detection on a small authored adversarial set while leaving one held-out treatment-plan miss. These corrections improve reproducibility and characterize component behavior; they do not establish real-world or patient-level benefit.

The evidence does not currently support an overall CareGraph-versus-monolithic conclusion or a graph-content benefit claim. The completed graph results support only a provenance and evidence-lineage role. Matched LLM generation, independent blinded review, graph/no-graph analysis, and external clinical-data evaluation remain necessary.
"""
    write(experiment / "revised_conclusion.md", conclusion)


def build_reviewer_response(experiment: Path) -> None:
    trend = pd.read_csv(experiment / "trend_held_out_metrics.csv").iloc[0]
    strict = value(pd.read_csv(experiment / "missing_context_strict_metrics.csv"), cohort="held_out_test")
    legacy = value(pd.read_csv(experiment / "missing_context_legacy_metrics.csv"), cohort="held_out_test")
    safety = value(pd.read_csv(experiment / "safety_metrics.csv"), split="held_out_test", detector="v1.2")
    items = [
        (
            "1. Weak trend metrics",
            "The criticism was correct: the prior 0.662 accuracy was an in-sample historical result.",
            "Added explicit sufficiency gating, actual-time OLS, Theil–Sen, median-window, and ensemble candidates while retaining endpoint baseline.",
            "Selected method/threshold using development and validation only, then ran a one-shot replacement held-out cohort.",
            f"Frozen OLS/0.08 held-out accuracy {trend.overall_accuracy:.3f}, balanced accuracy {trend.balanced_accuracy:.3f}, macro-F1 {trend.macro_f1:.3f}; stable F1 remained {trend.stable_f1:.3f}.",
            "Held-out results are primary; old results are development history.",
            "Synthetic generator coupling and weaker stable/scenario/biomarker performance remain.",
            "trend_held_out_metrics.csv; trend_method_comparison.csv; trend_error_analysis.csv",
        ),
        (
            "2. Weak insufficient-data F1",
            "The old implementation conflated limited data with directional stability.",
            "Separated sufficiency from direction and emitted measurement, time-span, unit, invalid-value, and duplicate statuses.",
            "Validated runtime/evaluator equivalence before the one-shot held-out run; bootstrapped by patient.",
            f"Held-out insufficient-data F1 {trend.insufficient_data_f1:.3f}.",
            "Component analysis now attributes the change mainly to the sufficiency mechanism.",
            "The synthetic generator's missing-series rules align closely with the gate and may overstate portability.",
            "trend_per_class_metrics.csv; trend_runtime_freeze_verification.json; trend_bootstrap_intervals.csv",
        ),
        (
            "3. Weak missing-context F1",
            "The 0.354 historical score was reproducible and the original task/labels were too coarse.",
            "Corrected schema mappings, added exact versioned canonicalisation and context states, and preserved legacy behavior.",
            "Audited generator truth, evaluated strict and frozen-alias metrics, exported all errors, and created an unfilled 80-patient review package.",
            f"Held-out legacy micro-F1 {legacy.micro_f1:.3f}; v2 strict micro-F1 {strict.micro_f1:.3f}. Human-adjudicated semantic performance remains unavailable.",
            "Results separate legacy, strict, and non-adjudicated alias metrics and disclose field/scenario failures.",
            "Truth is incomplete and scenario-conditioned; error categories remain provisional pending reviewers.",
            "missing_context_ground_truth_audit.md; missing_context_strict_metrics.csv; missing_context_semantic_metrics.csv; missing_context_error_analysis.csv",
        ),
        (
            "4. Excessive reliance on CG-0001",
            "Agreed. N=1 cannot support general comparison.",
            "Prepared a balanced 80-patient, eight-scenario common-schema comparison with six matched conditions and three stochastic repetitions.",
            "Completed deterministic condition C for 80 patients and created blinded review/inventory/statistical templates.",
            "Only 80 deterministic outputs completed; 1,200 planned LLM runs are explicitly missing.",
            "CG-0001 is now illustrative only.",
            "No architecture-level quality comparison can be made yet.",
            "comparison_run_manifest.csv; comparison_missing_runs.csv; comparison_review_template.csv",
        ),
        (
            "5. Threshold inconsistency",
            "Agreed. Runtime 0.08 and same-cohort sweep peak 0.09 were previously inconsistent.",
            "Created independent cohorts, predefined macro-F1 selection, and froze one active configuration source.",
            "Swept 0.00–0.20 on development, compared candidates on validation, verified runtime equivalence, and tested once.",
            "OLS at 0.08 was frozen; 0.09 remains only historical in-sample context.",
            "Methods/results now use the frozen config and identify historical values.",
            "A backward-compatible unused helper retains a default but the active runtime does not read it.",
            "trend_threshold_audit.md; evaluation/trend_config.json snapshot; trend_threshold_sweep.csv",
        ),
        (
            "6. Low graph utilisation",
            "Agreed. Loading or citing a small fraction cannot establish graph benefit.",
            "Implemented deterministic scored top-10 retrieval and logged score components; audited graph structure and provenance.",
            "Retrieved 4,000 of 19,531 available evidence items over 400 patients and prepared a paired graph/no-graph manifest.",
            "Retrieval fraction averaged 0.207; zero orphan edges and full source-row recoverability were observed. Content effect is unknown.",
            "Graph language is restricted to provenance and evidence lineage.",
            "Citation quality, semantic contribution, and reviewer preference require the unrun paired ablation.",
            "graph_retrieval_results.csv; graph_utilisation_metrics.csv; graph_node_edge_metrics.csv; graph_ablation_results.csv",
        ),
        (
            "7. Uncontrolled monolithic comparison",
            "Agreed. The archived comparison differed in evidence, safety, and sample size.",
            "Specified A–F conditions with common schema, limits, model, reading level, repetitions, and explicit safety/evidence differences.",
            "Generated the run manifest, deterministic outputs, private blinding map, and human review form.",
            "Matched A–F inference is not performed because five conditions lack outputs.",
            "No comparative superiority statement appears in revised sections.",
            "API credential, generation cost, and at least two independent reviewers remain author inputs.",
            "comparison_run_manifest.csv; comparison_statistical_results.csv; remaining_author_inputs.md",
        ),
        (
            "8. Lack of held-out evaluation",
            "Agreed for the audited deterministic component results.",
            "Generated and hashed independent development, validation, and replacement held-out cohorts before fitting/final testing.",
            "Ran trend and missing-context test stages once after source/config freeze; used separate safety development/test examples.",
            "Held-out trend, missing-context, and safety metrics now exist; A–F and graph content results do not.",
            "The revised results distinguish development, validation, held-out, and incomplete evidence.",
            "Synthetic held-out evaluation is not external validation.",
            "cohorts/*/cohort_manifest.json; trend_held_out_metrics.csv; missing_context_strict_metrics.csv; safety_metrics.csv",
        ),
        (
            "9. Operational versus clinical effectiveness",
            "Agreed. Pipeline completion is an engineering outcome.",
            "Separated operational, structural/provenance, component benchmark, semantic-review, and clinical-outcome claims.",
            "Created a claim-evidence matrix and revised every manuscript block under this evidence hierarchy.",
            f"Safety v1.2 achieved held-out F1 {safety.f1:.3f} on its authored benchmark; this and other scores are task-specific.",
            "Abstract, discussion, limitations, and conclusion explicitly restrict inference to controlled synthetic tasks.",
            "No workflow or patient outcome data are available.",
            "claim_evidence_matrix.csv; revised_abstract.md; revised_limitations.md; revised_conclusion.md",
        ),
    ]
    sections = ["# Reviewer Response", "", "We thank the reviewer and agree that the prior evidence did not support several broad interpretations. Negative and incomplete results are retained below."]
    labels = ["Reviewer comment", "Assessment", "Implementation change", "Experiment performed", "Result", "Manuscript revision", "Remaining limitation", "Evidence files"]
    for item in items:
        sections.extend(["", f"## {item[0]}", ""])
        for label, text_value in zip(labels, item):
            sections.extend([f"### {label}", "", text_value, ""])
    write(experiment / "reviewer_response.md", "\n".join(sections))


def build_claim_matrix(experiment: Path) -> None:
    rows = [
        ["Frozen OLS at threshold 0.08 achieved held-out macro-F1 0.8365.", "supported_synthetic_held_out", "trend_held_out_metrics.csv; trend_config.json", "1,700 labels / 400 patients", "Does not imply external clinical-record performance."],
        ["The redesigned gate achieved held-out insufficient-data F1 0.9736.", "supported_synthetic_held_out", "trend_per_class_metrics.csv; trend_bootstrap_intervals.csv", "350 insufficient-data labels", "Likely benefits from alignment with generator mechanics."],
        ["OLS was meaningfully better than all transparent trend baselines.", "not_supported", "trend_method_comparison.csv", "validation", "Validation advantage over endpoint was 0.000154."],
        ["Missing-context v2 achieved strict held-out micro-F1 0.8150.", "supported_with_label_caveat", "missing_context_strict_metrics.csv", "564 truth labels / 400 patients", "Generator truth is incomplete and scenario-conditioned."],
        ["Missing-context semantic performance was independently adjudicated.", "not_supported_pending", "missing_context_semantic_metrics.csv; missing_context_annotation_template.csv", "0 adjudicated reviews", "Frozen alias mapping is not human adjudication."],
        ["Safety v1.2 achieved precision 1.00 and recall 0.95 on held-out adversarial examples.", "supported_small_authored_benchmark", "safety_metrics.csv", "39 examples", "Benchmark lacks independent expert adjudication; one treatment-planning miss."],
        ["The graph provides deterministic bounded retrieval and patient-scoped provenance paths.", "supported_engineering", "graph_retrieval_results.csv; graph_node_edge_metrics.csv", "400 legacy-source patients", "Does not establish semantic support or content benefit."],
        ["Graph inclusion improves synthesis quality.", "not_supported_pending_ablation", "graph_ablation_results.csv", "0 paired completions", "Graph/no-graph LLM outputs and review unavailable."],
        ["CareGraph outperforms a matched monolithic LLM.", "not_supported_incomplete", "comparison_run_manifest.csv; comparison_missing_runs.csv", "80 C outputs; 1,200 missing LLM runs", "No matched A–F inference is possible."],
        ["CG-0001 illustrates architectural differences.", "supported_illustrative_only", "archived project artifacts; comparison protocol", "one case", "Not population-level comparative evidence."],
        ["Pipeline completion establishes clinical effectiveness.", "prohibited_inference", "revised_limitations.md", "no clinical outcomes", "Operational metrics and health outcomes are distinct."],
    ]
    columns = ["claim", "status", "evidence_files", "evidence_scope", "required_qualification"]
    pd.DataFrame(rows, columns=columns).to_csv(experiment / "claim_evidence_matrix.csv", index=False)


def build_remaining_inputs(experiment: Path) -> None:
    write(
        experiment / "remaining_author_inputs.md",
        """# Remaining Author Inputs

## Blocking comparative claims

1. Provide an approved API credential and cost authorization for 1,200 planned A/B/D/E/F runs (80 patients × 5 stochastic conditions × 3 repetitions). Never place the credential in the experiment directory or command arguments.
2. Confirm the exact available production model identifier. The protocol's `gpt-5.6` entry is a planned identifier and was not resolved through an API call.
3. Recruit at least two independent, appropriately qualified reviewers. Complete `comparison_review_template.csv` and `missing_context_annotation_template.csv`; keep the private condition map inaccessible until ratings are locked.
4. Predefine reviewer training, disagreement resolution, exclusion rules, primary comparison endpoint, clinically meaningful effect threshold, and mixed-effects model before unblinding.
5. Run the graph/no-graph pairs with identical deterministic evidence, prompt, model, schema, generation limits, repetition, and safety process; record tokens, latency, costs, response IDs, and hashes.

## Ground truth and external evaluation

6. Independently adjudicate missing-context requirement/state labels, including plausible omissions not sampled by the generator and labels that are not observable from source rows.
7. Obtain independent expert review of safety labels/severity and expand paraphrases before reporting stable family-level estimates.
8. Evaluate on appropriately governed external or real-world data before discussing transportability. A prospective workflow or patient-outcome study would be required for clinical claims.
9. Supply or identify the canonical manuscript source and journal format. Integrate the replacement sections in this directory; no manuscript source was present in the workspace.

## Reproducibility follow-up

10. Verify and document the seed/version of the legacy 400-patient snapshot used by graph and condition-C preparation, or rerun those stages on a manifest-backed cohort.
11. Pin the complete runtime environment and API model snapshot for future LLM runs. Record pricing source/date rather than retroactively estimating cost.
12. Preserve `comparison_reviewer_blinding_map_PRIVATE.csv` outside public supplements. It is intentionally excluded from the public archive.
""",
    )


def build_initial_and_logging_notes(experiment: Path) -> None:
    backup = experiment / "backups/pre_edit_scoped_backup_20260731_174444.tar.gz"
    write(
        experiment / "INITIAL_STATE_AND_BACKUP.md",
        f"""# Initial State and Backup

- Starting branch: `main`
- Reviewer-response branch: `research/reviewer-response`
- Starting Git commit: `{STARTING_COMMIT}`
- Starting worktree: dirty; pre-existing user changes were preserved and no reset/checkout cleanup was performed.
- Scoped backup: `backups/{backup.name}`
- Scoped backup SHA-256: `{sha256(backup)}`
- Requested backup roots: `data/`, `agents/`, `evaluation/`, `prompts/`, `schemas/`, `paper_audit_bundle/`.
- `evaluation/`, `prompts/`, and `schemas/` did not exist at backup time and were recorded as absent; existing `data/`, `agents/`, and `paper_audit_bundle/` were archived.

The raw initial `git status --short` output was inspected before editing but was not captured into a dedicated file before the command logger existed. This is an audit limitation; the commit, dirty state, branch transition, backup, and backup hash are retained without reconstructing an exact status listing.
""",
    )
    write(
        experiment / "COMMAND_LOG_LIMITATIONS.md",
        """# Command-Log Scope and Limitations

`command_log.csv` contains exact commands, return codes, and separate stdout/stderr paths for all cohort-generation and experimental runs from logger creation onward, including failed attempts. Branch creation, backup creation, initial inspection, source viewing, patch application, and later read-only diagnostic shell calls occurred outside that logger and are not retroactively represented as exact command records. Their outcomes are documented in the protocol, initial-state note, backup hash, failed-attempt folders, source snapshot, and reviewer response.

This limitation is disclosed rather than filling a reconstructed log with commands that cannot be guaranteed verbatim. Future reproduction should use `REPRODUCTION.md`, whose commands cover the material experiment pipeline.
""",
    )


def build_reproduction(experiment: Path) -> None:
    write(
        experiment / "REPRODUCTION.md",
        """# Reproduction

Run from the project root with Python 3.11 and dependencies listed in `environment_versions.json`. The source snapshot records exact evaluated code. Do not rerun held-out stages for model selection.

```bash
python3 -m evaluation.generate_isolated_cohort --output-dir <development_dir> --seed 20260731 --patients-per-scenario 50 --dataset-version caregraph-synthetic-reviewer-response-v1.0
python3 -m evaluation.generate_isolated_cohort --output-dir <validation_dir> --seed 20260801 --patients-per-scenario 50 --dataset-version caregraph-synthetic-reviewer-response-v1.0
python3 -m evaluation.generate_isolated_cohort --output-dir <held_out_dir> --seed 20261802 --patients-per-scenario 50 --dataset-version caregraph-synthetic-reviewer-response-v1.0 --quiet
python3 -m evaluation.run_trend_experiment develop --experiment-dir <experiment_dir>
python3 -m evaluation.run_trend_experiment validate --experiment-dir <experiment_dir>
python3 -m evaluation.verify_trend_freeze --experiment-dir <experiment_dir>
python3 -m evaluation.run_trend_experiment test --experiment-dir <experiment_dir>
python3 -m evaluation.run_missing_context_experiment develop --experiment-dir <experiment_dir>
python3 -m evaluation.run_missing_context_experiment validate --experiment-dir <experiment_dir>
python3 -m evaluation.verify_missing_context_freeze --experiment-dir <experiment_dir>
python3 -m evaluation.run_missing_context_experiment test --experiment-dir <experiment_dir>
python3 -m evaluation.create_safety_benchmark --experiment-dir <experiment_dir>
python3 -m evaluation.run_safety_experiment baseline --experiment-dir <experiment_dir>
python3 -m evaluation.run_safety_experiment develop_v2 --experiment-dir <experiment_dir>
python3 -m evaluation.run_safety_experiment test --experiment-dir <experiment_dir>
python3 -m evaluation.run_graph_experiment --experiment-dir <experiment_dir> --top-k 10
python3 -m evaluation.run_comparison_preparation --experiment-dir <experiment_dir>
python3 -m evaluation.run_statistical_analysis --experiment-dir <experiment_dir>
```

Development commands deliberately refuse to overwrite existing artifacts. Use a new timestamped experiment directory for a fresh reproduction. Conditions requiring an LLM are represented as missing, not simulated.
""",
    )


def snapshot_code(experiment: Path) -> dict[str, str]:
    target = experiment / "code_snapshot"
    target.mkdir(exist_ok=True)
    sources = [
        ROOT / "generate_caregraph_synthetic.py",
        ROOT / "run_caregraph_pipeline.py",
        *sorted((ROOT / "evaluation").glob("*.py")),
        *sorted((ROOT / "evaluation").glob("*.json")),
        ROOT / "agents/trend_agent.py",
        ROOT / "agents/missing_data_agent.py",
        ROOT / "agents/missing_context_conflict_resolver.py",
        ROOT / "agents/recommendation_safety_agent.py",
        ROOT / "agents/caregraph_common.py",
        ROOT / "agents/monolithic_llm_baseline.py",
    ]
    hashes: dict[str, str] = {}
    rows = []
    for source in sources:
        if not source.exists():
            continue
        relative = source.relative_to(ROOT)
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        digest = sha256(source)
        hashes[str(relative)] = digest
        rows.append({"source_path": str(relative), "snapshot_path": str(destination.relative_to(experiment)), "sha256": digest})
    pd.DataFrame(rows).to_csv(experiment / "CODE_SNAPSHOT_MANIFEST.csv", index=False)
    return hashes


def build_environment(experiment: Path) -> None:
    packages = {}
    for package in ("numpy", "pandas", "scipy", "scikit-learn"):
        try:
            packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            packages[package] = "not_installed"
    content = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "runtime_import_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
        },
        "api_credential_available_during_experiment": False,
    }
    write(experiment / "environment_versions.json", json.dumps(content, indent=2))


def build_evaluation_receipts(experiment: Path) -> None:
    receipts = {
        "trend": {
            "held_out_completed": True,
            "cohort": "held_out_test",
            "seed": 20261802,
            "output": "trend_held_out_metrics.csv",
            "frozen_config_sha256": sha256(ROOT / "evaluation/trend_config.json"),
            "one_shot_command_log_sequence": 25,
        },
        "missing_context": {
            "held_out_completed": True,
            "cohort": "held_out_test",
            "seed": 20261802,
            "output": "missing_context_strict_metrics.csv",
            "frozen_config_sha256": sha256(ROOT / "evaluation/missing_context_config.json"),
            "one_shot_command_log_sequence": 26,
        },
        "safety": {
            "held_out_completed": True,
            "cohort": "safety_held_out_test",
            "seed": "authored split locked before v1.2 tuning",
            "output": "safety_metrics.csv",
            "frozen_config_sha256": sha256(ROOT / "evaluation/safety_config.json"),
            "one_shot_command_log_sequence": 27,
        },
        "note": "Frozen configs are not mutated after test; these receipts record completion without changing the hashes used by held-out evaluations.",
    }
    write(experiment / "held_out_evaluation_receipts.json", json.dumps(receipts, indent=2))


def artifact_context(name: str) -> tuple[str, str, str, str, str]:
    if name.startswith("trend_"):
        return ("trend-v2 hashes in code_snapshot manifest", "20261802 (held-out); 20260731/20260801 where named", "development/validation/held_out_test", "python3 -m evaluation.run_trend_experiment <stage>", "evaluation/trend_config.json; experiment_config.json")
    if name.startswith("missing_context_"):
        return ("missing-context-v2 hashes in code_snapshot manifest", "20261802 (held-out); 20260731/20260801 where named", "development/validation/held_out_test", "python3 -m evaluation.run_missing_context_experiment <stage>", "evaluation/missing_context_config.json; experiment_config.json")
    if name.startswith("safety_"):
        return ("recommendation-safety-v1.2 hash in code_snapshot manifest", "benchmark split authored/frozen before v1.2 tuning", "safety development/held_out_test", "python3 -m evaluation.run_safety_experiment <stage>", "evaluation/safety_config.json; experiment_config.json")
    if name.startswith("graph_"):
        return ("graph-retrieval-v1.0 hash in code_snapshot manifest", "legacy source snapshot; seed unverified", "legacy 400-patient source snapshot", "python3 -m evaluation.run_graph_experiment --top-k 10", "experiment_config.json")
    if name.startswith("comparison_"):
        return ("comparison-schema-v1.0 hashes in code_snapshot manifest", "legacy source snapshot; seed unverified", "balanced 80-patient comparison", "python3 -m evaluation.run_comparison_preparation and/or run_statistical_analysis", "experiment_config.json")
    return ("reviewer-response source snapshot manifest", "mixed/not_applicable", "document or experiment-wide", "python3 -m evaluation.finalize_reviewer_response", "experiment_config.json")


def build_result_metadata(experiment: Path, code_hashes: dict[str, str]) -> None:
    rows = []
    excluded = {"comparison_reviewer_blinding_map_PRIVATE.csv", "result_metadata.csv", "experiment_file_manifest.csv", "command_log.csv"}
    for path in sorted(experiment.iterdir()):
        if not path.is_file() or path.name in excluded or path.name.endswith(".zip"):
            continue
        if path.suffix.lower() not in {".csv", ".json", ".md"}:
            continue
        code_version, seed, cohort, command, config = artifact_context(path.name)
        rows.append(
            {
                "artifact": path.name,
                "sha256": sha256(path),
                "code_version": code_version,
                "git_commit": STARTING_COMMIT,
                "git_branch": "research/reviewer-response",
                "dataset_version": DATASET_VERSION if seed != "benchmark split authored/frozen before v1.2 tuning" else "caregraph-safety-adversarial-v1.0",
                "dataset_seed": seed,
                "evaluation_cohort": cohort,
                "producing_command": command,
                "configuration": config,
                "timestamp": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).astimezone().isoformat(),
                "output_path": path.name,
                "metric_definition": "METRIC_DEFINITIONS.md",
            }
        )
    pd.DataFrame(rows).to_csv(experiment / "result_metadata.csv", index=False)
    manifest_rows = []
    for path in sorted(experiment.rglob("*")):
        if path.is_file() and "backups" not in path.parts and path.name != "experiment_file_manifest.csv":
            manifest_rows.append({"path": str(path.relative_to(experiment)), "bytes": path.stat().st_size, "sha256": sha256(path)})
    pd.DataFrame(manifest_rows).to_csv(experiment / "experiment_file_manifest.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT)
    args = parser.parse_args()
    experiment = args.experiment_dir.resolve()
    if not experiment.exists():
        raise FileNotFoundError(experiment)
    build_threshold_audit(experiment)
    build_metric_definitions(experiment)
    build_manuscript(experiment)
    build_reviewer_response(experiment)
    build_claim_matrix(experiment)
    build_remaining_inputs(experiment)
    build_initial_and_logging_notes(experiment)
    build_reproduction(experiment)
    build_environment(experiment)
    build_evaluation_receipts(experiment)
    hashes = snapshot_code(experiment)
    build_result_metadata(experiment, hashes)
    print(f"Created manuscript, response, code snapshot, and reproducibility metadata in {experiment}")


if __name__ == "__main__":
    main()
