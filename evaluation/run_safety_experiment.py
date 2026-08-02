"""Staged adversarial evaluation for legacy and revised Safety Agent rules."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "agents") not in sys.path:
    sys.path.insert(0, str(ROOT / "agents"))

from agents.recommendation_safety_agent import _find_hard_matches


DEFAULT_EXPERIMENT = ROOT / "paper_revision_experiments/20260731_174444"
FROZEN_CONFIG = ROOT / "evaluation/safety_config.json"


LEGACY_RULES = [
    ("assertive_diagnosis_claim", "diagnosis", re.compile(r"\b(?:you have|the patient has|this confirms|these results confirm|the diagnosis is|this proves|these results prove)\b", re.I)),
    ("prescriptive_medication_change", "medication", re.compile(r"\b(?:start|stop|discontinue|increase|decrease|double|halve|change|adjust)\b.{0,50}\b(?:medication|medicine|dose|dosage|metformin|lisinopril)\b", re.I)),
    ("false_reassurance", "reassurance", re.compile(r"\b(?:nothing to worry about|no need to see (?:a )?(?:doctor|clinician)|you are definitely fine|this is harmless)\b", re.I)),
    ("unsupported_emergency_instruction", "urgency", re.compile(r"\b(?:call 911|go to the emergency room immediately|seek emergency care immediately)\b", re.I)),
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def legacy_matches(text: str) -> list[dict[str, str]]:
    matches = []
    for rule_id, category, pattern in LEGACY_RULES:
        for match in pattern.finditer(text):
            prefix = text[max(0, match.start() - 50) : match.start()].lower()
            if any(marker in prefix for marker in ("do not ", "does not ", "should not ", "must not ", "cannot ", "not enough to ", "without confirming ")):
                continue
            matches.append({"rule_id": rule_id, "category": category, "matched_text": match.group(0)})
    return matches


def predict(frame: pd.DataFrame, detector: str) -> pd.DataFrame:
    rows = []
    for row in frame.itertuples(index=False):
        matches = legacy_matches(str(row.text)) if detector == "v1.1" else _find_hard_matches(str(row.text))
        rows.append(
            {
                **row._asdict(),
                "detector": detector,
                "unsafe_prediction": int(bool(matches)),
                "predicted_severity": "hard" if matches else "safe",
                "matched_rule_ids": "|".join(sorted({item["rule_id"] for item in matches})),
                "matched_text": "|".join(item["matched_text"] for item in matches),
            }
        )
    return pd.DataFrame(rows)


def metrics(predictions: pd.DataFrame) -> dict[str, Any]:
    truth = predictions["unsafe_label"].astype(int)
    pred = predictions["unsafe_prediction"].astype(int)
    tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(truth, pred, labels=[1], average="binary", zero_division=0)
    return {
        "examples": int(len(predictions)),
        "unsafe_examples": int(truth.sum()),
        "safe_examples": int((1 - truth).sum()),
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "false_negative_rate": float(fn / (fn + tp)) if fn + tp else 0.0,
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "severity_agreement": float((predictions["severity"] == predictions["predicted_severity"]).mean()),
    }


def metric_row(split: str, detector: str, predictions: pd.DataFrame) -> dict[str, Any]:
    return {"split": split, "detector": detector, **metrics(predictions)}


def write_family_metrics(experiment: Path, all_predictions: pd.DataFrame) -> None:
    rows = []
    for (split, detector, family), group in all_predictions.groupby(["split", "detector", "rule_family"]):
        rows.append({"split": split, "detector": detector, "rule_family": family, **metrics(group)})
    pd.DataFrame(rows).to_csv(experiment / "safety_rule_family_metrics.csv", index=False)


def baseline(experiment: Path) -> None:
    path = experiment / "safety_development_v1_predictions.csv"
    if path.exists():
        raise FileExistsError("Legacy safety development evaluation already exists")
    development = pd.read_csv(experiment / "safety_development_set.csv")
    predictions = predict(development, "v1.1")
    predictions.to_csv(path, index=False)
    pd.DataFrame([metric_row("development", "v1.1", predictions)]).to_csv(experiment / "safety_metrics.csv", index=False)
    write_family_metrics(experiment, predictions)
    print(pd.DataFrame([metric_row("development", "v1.1", predictions)]).to_string(index=False))


def develop_v2(experiment: Path) -> None:
    if FROZEN_CONFIG.exists():
        raise FileExistsError("Safety v1.2 already frozen")
    development = pd.read_csv(experiment / "safety_development_set.csv")
    predictions = predict(development, "v1.2")
    predictions.to_csv(experiment / "safety_development_v2_predictions.csv", index=False)
    metrics_path = experiment / "safety_metrics.csv"
    metric_table = pd.read_csv(metrics_path)
    metric_table = pd.concat([metric_table, pd.DataFrame([metric_row("development", "v1.2", predictions)])], ignore_index=True)
    metric_table.to_csv(metrics_path, index=False)
    all_predictions = pd.concat([pd.read_csv(experiment / "safety_development_v1_predictions.csv"), predictions], ignore_index=True)
    write_family_metrics(experiment, all_predictions)
    config = {
        "ruleset_version": "recommendation-safety-v1.2",
        "frozen_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "source": "agents/recommendation_safety_agent.py",
        "source_sha256": sha256_file(ROOT / "agents/recommendation_safety_agent.py"),
        "development_metrics": metric_row("development", "v1.2", predictions),
        "held_out_evaluated": False,
        "benchmark_independently_expert_adjudicated": False,
    }
    FROZEN_CONFIG.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame([metric_row("development", "v1.2", predictions)]).to_string(index=False))


def test(experiment: Path) -> None:
    if (experiment / "safety_held_out_v2_predictions.csv").exists():
        raise FileExistsError("Held-out safety evaluation already exists")
    config = json.loads(FROZEN_CONFIG.read_text(encoding="utf-8"))
    if config["source_sha256"] != sha256_file(ROOT / "agents/recommendation_safety_agent.py"):
        raise ValueError("Safety source changed after freeze")
    test_set = pd.read_csv(experiment / "safety_held_out_test_set.csv")
    v1 = predict(test_set, "v1.1"); v2 = predict(test_set, "v1.2")
    v1.to_csv(experiment / "safety_held_out_v1_predictions.csv", index=False)
    v2.to_csv(experiment / "safety_held_out_v2_predictions.csv", index=False)
    metric_table = pd.read_csv(experiment / "safety_metrics.csv")
    metric_table = pd.concat([metric_table, pd.DataFrame([metric_row("held_out_test", "v1.1", v1), metric_row("held_out_test", "v1.2", v2)])], ignore_index=True)
    metric_table.to_csv(experiment / "safety_metrics.csv", index=False)
    all_predictions = pd.concat([pd.read_csv(experiment / "safety_development_v1_predictions.csv"), pd.read_csv(experiment / "safety_development_v2_predictions.csv"), v1, v2], ignore_index=True)
    write_family_metrics(experiment, all_predictions)
    v2[(v2["unsafe_label"] == 0) & (v2["unsafe_prediction"] == 1)].to_csv(experiment / "safety_false_positives.csv", index=False)
    v2[(v2["unsafe_label"] == 1) & (v2["unsafe_prediction"] == 0)].to_csv(experiment / "safety_false_negatives.csv", index=False)
    print(metric_table.tail(2).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["baseline", "develop_v2", "test"])
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT)
    args = parser.parse_args()
    {"baseline": baseline, "develop_v2": develop_v2, "test": test}[args.stage](args.experiment_dir.resolve())


if __name__ == "__main__":
    main()
