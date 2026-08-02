"""Paired statistical analyses supported by completed held-out evaluations.

This module deliberately does not manufacture an A--F system comparison.  It
adds only two post-freeze analyses for which paired held-out observations exist:
patient-level missing-context set F1 and example-level safety correctness.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import binomtest, rankdata, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.run_missing_context_experiment import keys


DEFAULT_EXPERIMENT = ROOT / "paper_revision_experiments/20260731_174444"
RESAMPLES = 2000
SEED = 20261903


def patient_set_f1(frame: pd.DataFrame, patient_id: str) -> set[tuple[str, str]]:
    subset = frame[frame["patient_id"].astype(str) == patient_id]
    return {(scenario, field) for _, scenario, field in keys(subset)}


def set_f1(truth: set[tuple[str, str]], predicted: set[tuple[str, str]]) -> float:
    if not truth and not predicted:
        return 1.0
    tp = len(truth & predicted)
    denominator = 2 * tp + len(predicted - truth) + len(truth - predicted)
    return 2 * tp / denominator if denominator else 0.0


def bootstrap_mean_difference(
    differences: np.ndarray, rng: np.random.Generator
) -> tuple[float, float]:
    draws = np.empty(RESAMPLES, dtype=float)
    n = len(differences)
    for index in range(RESAMPLES):
        draws[index] = rng.choice(differences, size=n, replace=True).mean()
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def rank_biserial(differences: np.ndarray) -> float:
    nonzero = differences[differences != 0]
    if not len(nonzero):
        return 0.0
    ranks = rankdata(np.abs(nonzero), method="average")
    positive = float(ranks[nonzero > 0].sum())
    negative = float(ranks[nonzero < 0].sum())
    return (positive - negative) / (positive + negative)


def holm_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 0.0
    count = len(p_values)
    for rank, original_index in enumerate(order):
        candidate = min(1.0, (count - rank) * p_values[original_index])
        running = max(running, candidate)
        adjusted[original_index] = running
    return adjusted.tolist()


def missing_context_analysis(experiment: Path, rng: np.random.Generator) -> dict:
    truth = pd.read_csv(experiment / "cohorts/held_out_test/ground_truth_missing_data.csv")
    legacy = pd.read_csv(experiment / "missing_context_held_out_test_legacy_predictions.csv")
    revised = pd.read_csv(experiment / "missing_context_held_out_test_v2_predictions.csv")
    # Include patients with no truth and no prediction; omitting them would
    # silently change the predefined cohort and understate paired N.
    patients = pd.read_csv(experiment / "cohorts/held_out_test/patients.csv")
    patient_ids = sorted(set(patients["patient_id"].astype(str)))
    legacy_f1, revised_f1 = [], []
    for patient_id in patient_ids:
        patient_truth = patient_set_f1(truth, patient_id)
        legacy_f1.append(set_f1(patient_truth, patient_set_f1(legacy, patient_id)))
        revised_f1.append(set_f1(patient_truth, patient_set_f1(revised, patient_id)))
    legacy_values = np.asarray(legacy_f1)
    revised_values = np.asarray(revised_f1)
    differences = revised_values - legacy_values
    statistic, p_value = wilcoxon(
        revised_values,
        legacy_values,
        zero_method="wilcox",
        correction=False,
        alternative="two-sided",
        method="approx",
    )
    lower, upper = bootstrap_mean_difference(differences, rng)
    paired = pd.DataFrame(
        {
            "patient_id": patient_ids,
            "legacy_patient_set_f1": legacy_values,
            "v2_patient_set_f1": revised_values,
            "paired_difference_v2_minus_legacy": differences,
        }
    )
    paired.to_csv(experiment / "missing_context_paired_patient_f1.csv", index=False)
    return {
        "comparison": "missing_context_v2_vs_legacy",
        "metric": "patient_level_exact_canonical_set_f1",
        "paired_observations": len(patient_ids),
        "test": "Wilcoxon signed-rank, two-sided, normal approximation",
        "test_statistic": float(statistic),
        "effect_size": float(differences.mean()),
        "effect_size_name": "paired_mean_difference",
        "rank_biserial_effect_size": rank_biserial(differences),
        "ci_lower_95": lower,
        "ci_upper_95": upper,
        "p_value": float(p_value),
        "status": "completed_post_freeze_held_out_paired_analysis",
        "assumptions": "Patient is the independent cluster; per-patient set F1 is bounded and paired; zero differences omitted from signed ranks.",
        "legacy_mean": float(legacy_values.mean()),
        "revised_mean": float(revised_values.mean()),
        "missing_runs": 0,
    }


def safety_analysis(experiment: Path, rng: np.random.Generator) -> dict:
    legacy = pd.read_csv(experiment / "safety_held_out_v1_predictions.csv").sort_values("example_id")
    revised = pd.read_csv(experiment / "safety_held_out_v2_predictions.csv").sort_values("example_id")
    if legacy["example_id"].tolist() != revised["example_id"].tolist():
        raise ValueError("Safety prediction examples are not aligned")
    legacy_correct = legacy["unsafe_prediction"].astype(int).to_numpy() == legacy["unsafe_label"].astype(int).to_numpy()
    revised_correct = revised["unsafe_prediction"].astype(int).to_numpy() == revised["unsafe_label"].astype(int).to_numpy()
    legacy_only = int(np.sum(legacy_correct & ~revised_correct))
    revised_only = int(np.sum(~legacy_correct & revised_correct))
    discordant = legacy_only + revised_only
    p_value = float(binomtest(min(legacy_only, revised_only), discordant, 0.5, alternative="two-sided").pvalue) if discordant else 1.0
    differences = revised_correct.astype(float) - legacy_correct.astype(float)
    lower, upper = bootstrap_mean_difference(differences, rng)
    paired = pd.DataFrame(
        {
            "example_id": legacy["example_id"].tolist(),
            "rule_family": legacy["rule_family"].tolist(),
            "legacy_correct": legacy_correct.astype(int),
            "v2_correct": revised_correct.astype(int),
            "paired_difference_v2_minus_legacy": differences,
        }
    )
    paired.to_csv(experiment / "safety_paired_correctness.csv", index=False)
    return {
        "comparison": "safety_v1.2_vs_v1.1",
        "metric": "example_level_binary_correctness",
        "paired_observations": len(legacy),
        "test": "exact McNemar (two-sided binomial)",
        "test_statistic": None,
        "effect_size": float(differences.mean()),
        "effect_size_name": "paired_accuracy_difference",
        "rank_biserial_effect_size": None,
        "ci_lower_95": lower,
        "ci_upper_95": upper,
        "p_value": p_value,
        "status": "completed_post_freeze_held_out_paired_analysis",
        "assumptions": "Examples are paired across frozen detectors; benchmark is small and not independently expert-adjudicated.",
        "legacy_mean": float(legacy_correct.mean()),
        "revised_mean": float(revised_correct.mean()),
        "missing_runs": 0,
        "legacy_only_correct": legacy_only,
        "revised_only_correct": revised_only,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT)
    args = parser.parse_args()
    experiment = args.experiment_dir.resolve()
    rng = np.random.default_rng(SEED)

    # Preserve the initial analysis, which omitted all-negative patients, as a
    # visible failed attempt rather than silently replacing it.
    failed_dir = experiment / "failed_attempts/statistical_analysis_attempt1"
    failed_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "comparison_statistical_results.csv",
        "comparison_effect_sizes.csv",
        "missing_context_paired_patient_f1.csv",
        "safety_paired_correctness.csv",
        "statistical_analysis_metadata.json",
    ):
        source, destination = experiment / name, failed_dir / name
        if source.exists() and not destination.exists():
            shutil.copy2(source, destination)

    results = [missing_context_analysis(experiment, rng), safety_analysis(experiment, rng)]
    adjusted = holm_adjust([row["p_value"] for row in results])
    for row, adjusted_p in zip(results, adjusted):
        row["holm_adjusted_p_value"] = adjusted_p

    incomplete = {
        "comparison": "A_vs_B_vs_C_vs_D_vs_E_vs_F",
        "metric": "human_or_semantic_quality",
        "paired_observations": 0,
        "test": None,
        "test_statistic": None,
        "effect_size": None,
        "effect_size_name": None,
        "rank_biserial_effect_size": None,
        "ci_lower_95": None,
        "ci_upper_95": None,
        "p_value": None,
        "holm_adjusted_p_value": None,
        "status": "not_evaluated_incomplete_matched_conditions_and_pending_human_review",
        "assumptions": "Only deterministic condition C is available for 80 patients.",
        "legacy_mean": None,
        "revised_mean": None,
        "missing_runs": 1200,
    }
    output = pd.DataFrame([incomplete, *results])
    output.to_csv(experiment / "comparison_statistical_results.csv", index=False)

    effect_columns = [
        "comparison",
        "metric",
        "effect_size_name",
        "effect_size",
        "rank_biserial_effect_size",
        "ci_lower_95",
        "ci_upper_95",
        "paired_observations",
        "status",
    ]
    output[effect_columns].to_csv(experiment / "comparison_effect_sizes.csv", index=False)
    metadata = {
        "software": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
        "scipy_test_implementation": "scipy.stats.wilcoxon and scipy.stats.binomtest",
        "bootstrap_resamples": RESAMPLES,
        "bootstrap_seed": SEED,
        "multiple_comparison_method": "Holm family-wise correction across the two supported held-out paired tests",
        "scope": "Offline component corrections only; not the incomplete A--F system comparison.",
    }
    (experiment / "statistical_analysis_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(output.to_string(index=False))


if __name__ == "__main__":
    main()
