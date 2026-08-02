import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


# -----------------------------
# Helpers
# -----------------------------
def normalize_text(value):
    if pd.isna(value):
        return ""

    value = str(value).strip().lower()
    value = value.replace("-", " ")
    value = value.replace("_", " ")
    value = value.replace("/", " ")
    value = value.replace("&", "and")
    value = " ".join(value.split())

    aliases = {
        "a1c": "a1c",
        "hba1c": "a1c",
        "hemoglobin a1c": "a1c",

        "fasting glucose": "fasting_glucose",
        "glucose": "fasting_glucose",

        "ldl": "ldl",
        "ldl cholesterol": "ldl",

        "hdl": "hdl",
        "hdl cholesterol": "hdl",

        "total cholesterol": "total_cholesterol",
        "cholesterol": "total_cholesterol",

        "triglycerides": "triglycerides",

        "apob": "apob",
        "apo b": "apob",
        "apolipoprotein b": "apob",

        "lp(a)": "lpa",
        "lpa": "lpa",
        "lp a": "lpa",
        "lipoprotein a": "lpa",
        "lipoprotein(a)": "lpa",

        "creatinine": "creatinine",
        "egfr": "egfr",
        "e gfr": "egfr",
        "bun": "bun",

        "alt": "alt",
        "ast": "ast",
        "alp": "alp",
        "bilirubin": "bilirubin",

        "hemoglobin": "hemoglobin",
        "hematocrit": "hematocrit",
        "mcv": "mcv",
        "ferritin": "ferritin",
        "iron": "iron",
        "b12": "b12",
        "vitamin b12": "b12",
        "folate": "folate",

        "tsh": "tsh",
        "free t4": "free_t4",
        "ft4": "free_t4",
        "free t3": "free_t3",
        "ft3": "free_t3",

        "crp": "crp",
        "esr": "esr",
        "wbc": "wbc",
        "ana": "ana",
    }

    return aliases.get(value, value.replace(" ", "_"))


def normalize_lab_name(value):
    """Normalize lab labels using the shared text alias table."""
    return normalize_text(value)

def normalize_trend(value):
    value = normalize_text(value)

    aliases = {
        "increase": "increasing",
        "increased": "increasing",
        "increasing": "increasing",
        "up": "increasing",
        "rising": "increasing",

        "decrease": "decreasing",
        "decreased": "decreasing",
        "decreasing": "decreasing",
        "down": "decreasing",
        "declining": "decreasing",

        "stable": "stable",
        "normal": "stable",
        "flat": "stable",
        "no_change": "stable",

        "insufficient": "insufficient_data",
        "insufficient_data": "insufficient_data",
        "not_enough_data": "insufficient_data",
        "missing": "insufficient_data",
    }

    return aliases.get(value, value)


def normalize_missing_field(value):
    value = normalize_text(value)

    aliases = {
        "bp": "blood_pressure",
        "bloodpressure": "blood_pressure",
        "blood_pressure": "blood_pressure",

        "a1c": "longitudinal_a1c_value",
        "hba1c": "longitudinal_a1c_value",
        "hemoglobin_a1c": "longitudinal_a1c_value",
        "longitudinal_a1c": "longitudinal_a1c_value",
        "longitudinal_a1c_value": "longitudinal_a1c_value",

        "glucose": "longitudinal_fasting_glucose_value",
        "fasting_glucose": "longitudinal_fasting_glucose_value",
        "longitudinal_fasting_glucose": "longitudinal_fasting_glucose_value",
        "longitudinal_fasting_glucose_value": "longitudinal_fasting_glucose_value",

        "sleep": "sleep_context",
        "sleep_hours": "sleep_context",
        "sleep_context": "sleep_context",

        "family_history": "family_history",
        "family_history_diabetes": "family_history_diabetes",
        "family_history_heart_disease": "family_history_heart_disease",

        "activity": "activity_level",
        "activity_level": "activity_level",

        "smoking": "smoking_status",
        "smoking_status": "smoking_status",

        "alcohol": "alcohol_use",
        "alcohol_use": "alcohol_use",

        "medication": "medication_list",
        "medications": "medication_list",
        "medication_list": "medication_list",

        "dose": "medication_dose",
        "medication_dose": "medication_dose",

        "frequency": "medication_frequency",
        "medication_frequency": "medication_frequency",

        "start_date": "medication_start_date",
        "medication_start_date": "medication_start_date",

        "allergy": "allergy_history",
        "allergies": "allergy_history",
        "allergy_history": "allergy_history",

        "vitamin_b12": "b12",
        "b12": "b12",

        "ft4": "free_t4",
        "free_t4": "free_t4",

        "symptom_duration": "symptom_duration",
        "symptom_timeline": "symptom_timeline",

        "infection": "infection_history",
        "infection_history": "infection_history",

        "repeat_marker": "repeat_marker",
        "repeat_inflammatory_marker": "repeat_marker",
    }

    return aliases.get(value, value)

def normalize_scenario(value):
    value = normalize_text(value)

    aliases = {
        "metabolic": "metabolic_risk",
        "metabolic_risk": "metabolic_risk",

        "cardiovascular": "cardiovascular_risk",
        "cardiovascular_risk": "cardiovascular_risk",

        "kidney": "kidney_safety",
        "kidney_safety": "kidney_safety",

        "liver": "liver_enzyme_trend",
        "liver_enzyme": "liver_enzyme_trend",
        "liver_enzyme_trend": "liver_enzyme_trend",

        "anemia": "anemia_fatigue",
        "anemia_fatigue": "anemia_fatigue",
        "anemia_and_fatigue": "anemia_fatigue",
        "anemia_fatigue_scenario": "anemia_fatigue",

        "thyroid": "thyroid_endocrine_pattern",
        "thyroid_endocrine": "thyroid_endocrine_pattern",
        "thyroid_endocrine_pattern": "thyroid_endocrine_pattern",

        "medication": "medication_safety",
        "medication_safety": "medication_safety",
        "medication_safety_side_effect": "medication_safety",
        "medication_safety_side_effect_context": "medication_safety",

        "inflammation": "inflammation_autoimmune_signal",
        "autoimmune": "inflammation_autoimmune_signal",
        "inflammation_autoimmune": "inflammation_autoimmune_signal",
        "inflammation_autoimmune_signal": "inflammation_autoimmune_signal",

        "sleep": "sleep_wearable_recovery_trend",
        "wearable": "sleep_wearable_recovery_trend",
        "sleep_wearable": "sleep_wearable_recovery_trend",
        "sleep_wearable_recovery": "sleep_wearable_recovery_trend",
        "sleep_wearable_recovery_trend": "sleep_wearable_recovery_trend",
    }

    return aliases.get(value, value)

def load_csv(filename):
    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    return pd.read_csv(path)


# -----------------------------
# Trend Agent Evaluation
# -----------------------------

def evaluate_trend_agent():
    print("\n" + "=" * 60)
    print("TREND AGENT EVALUATION")
    print("=" * 60)

    truth = load_csv("ground_truth_trends.csv")
    pred = load_csv("predicted_trends.csv")

    required_truth_cols = {"patient_id", "lab_name", "expected_trend"}
    required_pred_cols = {"patient_id", "lab_name", "predicted_trend"}

    if not required_truth_cols.issubset(truth.columns):
        raise ValueError(f"ground_truth_trends.csv must contain: {required_truth_cols}")

    if not required_pred_cols.issubset(pred.columns):
        raise ValueError(f"predicted_trends.csv must contain: {required_pred_cols}")

    truth = truth.copy()
    pred = pred.copy()

    truth["patient_id"] = truth["patient_id"].astype(str)
    pred["patient_id"] = pred["patient_id"].astype(str)

    truth["lab_name_norm"] = truth["lab_name"].apply(normalize_lab_name)
    pred["lab_name_norm"] = pred["lab_name"].apply(normalize_lab_name)

    truth["expected_trend_norm"] = truth["expected_trend"].apply(normalize_trend)
    pred["predicted_trend_norm"] = pred["predicted_trend"].apply(normalize_trend)

    # Remove duplicate truth rows
    truth = truth.drop_duplicates(
        subset=["patient_id", "lab_name_norm", "expected_trend_norm"]
    )

    truth = truth.drop_duplicates(
        subset=["patient_id", "lab_name_norm"],
        keep="first"
    )

    # Remove duplicate prediction rows
    pred = pred.drop_duplicates(
        subset=["patient_id", "lab_name_norm", "predicted_trend_norm"]
    )

    pred = pred.drop_duplicates(
        subset=["patient_id", "lab_name_norm"],
        keep="first"
    )

    merged = truth.merge(
        pred,
        on=["patient_id", "lab_name_norm"],
        how="left",
        suffixes=("_truth", "_pred")
    )

    print(len(merged), "rows after merging truth and predictions")

    unmatched = merged[merged["predicted_trend"].isna()].copy()
    unmatched.to_csv(DATA_DIR / "trend_unmatched_truth_rows.csv", index=False)
    print(f"Unmatched truth rows: {len(unmatched)}")

    merged["predicted_trend_norm"] = merged["predicted_trend_norm"].fillna("missing_prediction")

    y_true = merged["expected_trend_norm"]
    y_pred = merged["predicted_trend_norm"]

    labels = sorted(list(set(y_true.unique()) | set(y_pred.unique())))

    accuracy = accuracy_score(y_true, y_pred)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0
    )

    metrics_df = pd.DataFrame({
        "trend_type": labels,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "support": support
    })

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(
        cm,
        index=[f"true_{label}" for label in labels],
        columns=[f"pred_{label}" for label in labels]
    )

    print(f"\nTrend Accuracy: {accuracy:.3f}")

    print("\nPrecision / Recall by Trend Type")
    print("--------------------------------")
    print(metrics_df)

    print("\nConfusion Matrix")
    print("----------------")
    print(cm_df)

    print("\nClassification Report")
    print("---------------------")
    print(classification_report(y_true, y_pred, labels=labels, zero_division=0))

    false_predictions = merged[merged["expected_trend_norm"] != merged["predicted_trend_norm"]]

    print("\nSample Trend Errors")
    print("-------------------")
    if false_predictions.empty:
        print("No trend errors found.")
    else:
        cols = [
            "patient_id",
            "lab_name_truth",
            "expected_trend_norm",
            "predicted_trend_norm"
        ]
        print(false_predictions[cols].head(20))

    metrics_df.to_csv(DATA_DIR / "trend_agent_metrics_by_type.csv", index=False)
    cm_df.to_csv(DATA_DIR / "trend_agent_confusion_matrix.csv")
    merged.to_csv(DATA_DIR / "trend_agent_evaluation_details.csv", index=False)

    print("\nSaved:")
    print(DATA_DIR / "trend_agent_metrics_by_type.csv")
    print(DATA_DIR / "trend_agent_confusion_matrix.csv")
    print(DATA_DIR / "trend_agent_evaluation_details.csv")
    print(DATA_DIR / "trend_unmatched_truth_rows.csv")

    return {
        "accuracy": accuracy,
        "metrics_by_type": metrics_df,
        "confusion_matrix": cm_df,
        "details": merged
    }

# -----------------------------
# Missing-Data Agent Evaluation
# -----------------------------
def evaluate_missing_data_agent():
    print("\n" + "=" * 60)
    print("MISSING-DATA AGENT EVALUATION")
    print("=" * 60)

    truth = load_csv("ground_truth_missing_data.csv")
    pred = load_csv("predicted_missing_data.csv")

    required_truth_cols = {"patient_id", "missing_field"}
    required_pred_cols = {"patient_id", "missing_field"}

    if not required_truth_cols.issubset(truth.columns):
        raise ValueError(f"ground_truth_missing_data.csv must contain: {required_truth_cols}")

    if not required_pred_cols.issubset(pred.columns):
        raise ValueError(f"predicted_missing_data.csv must contain: {required_pred_cols}")

    truth = truth.copy()
    pred = pred.copy()

    truth["patient_id"] = truth["patient_id"].astype(str)
    pred["patient_id"] = pred["patient_id"].astype(str)

    truth["missing_field_norm"] = truth["missing_field"].apply()
    pred["missing_field_norm"] = pred["missing_field"].apply(normalize_missing_field)

    if "scenario_type" in truth.columns:
        truth["scenario_type_norm"] = truth["scenario_type"].apply(normalize_scenario)
    else:
        truth["scenario_type_norm"] = ""

    if "scenario_type" in pred.columns:
        pred["scenario_type_norm"] = pred["scenario_type"].apply(normalize_scenario)
    else:
        pred["scenario_type_norm"] = ""

    use_scenario = (
        truth["scenario_type_norm"].astype(str).str.len().gt(0).any()
        and pred["scenario_type_norm"].astype(str).str.len().gt(0).any()
    )

    if use_scenario:
        truth = truth.drop_duplicates(
            subset=["patient_id", "scenario_type_norm", "missing_field_norm"]
        )

        pred = pred.drop_duplicates(
            subset=["patient_id", "scenario_type_norm", "missing_field_norm"]
        )

        truth_keys = set(
            zip(
                truth["patient_id"],
                truth["scenario_type_norm"],
                truth["missing_field_norm"]
            )
        )

        pred_keys = set(
            zip(
                pred["patient_id"],
                pred["scenario_type_norm"],
                pred["missing_field_norm"]
            )
        )

    else:
        truth = truth.drop_duplicates(
            subset=["patient_id", "missing_field_norm"]
        )

        pred = pred.drop_duplicates(
            subset=["patient_id", "missing_field_norm"]
        )

        truth_keys = set(
            zip(
                truth["patient_id"],
                truth["missing_field_norm"]
            )
        )

        pred_keys = set(
            zip(
                pred["patient_id"],
                pred["missing_field_norm"]
            )
        )

    true_positive_keys = pred_keys & truth_keys
    false_positive_keys = pred_keys - truth_keys
    false_negative_keys = truth_keys - pred_keys

    tp = len(true_positive_keys)
    fp = len(false_positive_keys)
    fn = len(false_negative_keys)

    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0

    print(f"\nUnique truth labels:      {len(truth_keys)}")
    print(f"Unique prediction labels: {len(pred_keys)}")
    print(f"True Positives:           {tp}")
    print(f"False Positives:          {fp}")
    print(f"False Negatives:          {fn}")
    print(f"Precision:                {precision:.3f}")
    print(f"Recall:                   {recall:.3f}")
    print(f"F1 Score:                 {f1:.3f}")

    false_positives_df = keys_to_df(false_positive_keys, use_scenario)
    false_negatives_df = keys_to_df(false_negative_keys, use_scenario)
    true_positives_df = keys_to_df(true_positive_keys, use_scenario)

    print("\nSample False Positives")
    print("----------------------")
    if false_positives_df.empty:
        print("No false positives found.")
    else:
        print(false_positives_df.head(20))

    print("\nSample False Negatives")
    print("----------------------")
    if false_negatives_df.empty:
        print("No false negatives found.")
    else:
        print(false_negatives_df.head(20))

    if not false_positives_df.empty:
        print("\nTop False Positive Fields")
        print("-------------------------")
        print(false_positives_df["missing_field"].value_counts().head(20))

    if not false_negatives_df.empty:
        print("\nTop False Negative Fields")
        print("-------------------------")
        print(false_negatives_df["missing_field"].value_counts().head(20))

    if use_scenario:
        fp_by_scenario = false_positives_df["scenario_type"].value_counts().reset_index()
        fp_by_scenario.columns = ["scenario_type", "false_positives"]

        fn_by_scenario = false_negatives_df["scenario_type"].value_counts().reset_index()
        fn_by_scenario.columns = ["scenario_type", "false_negatives"]

        print("\nFalse Positives by Scenario")
        print("---------------------------")
        print(fp_by_scenario)

        print("\nFalse Negatives by Scenario")
        print("---------------------------")
        print(fn_by_scenario)

        fp_by_scenario.to_csv(DATA_DIR / "missing_data_false_positives_by_scenario.csv", index=False)
        fn_by_scenario.to_csv(DATA_DIR / "missing_data_false_negatives_by_scenario.csv", index=False)

    summary_df = pd.DataFrame([
        {
            "unique_truth_labels": len(truth_keys),
            "unique_prediction_labels": len(pred_keys),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        }
    ])

    summary_df.to_csv(DATA_DIR / "missing_data_agent_metrics.csv", index=False)
    true_positives_df.to_csv(DATA_DIR / "missing_data_true_positives.csv", index=False)
    false_positives_df.to_csv(DATA_DIR / "missing_data_false_positives.csv", index=False)
    false_negatives_df.to_csv(DATA_DIR / "missing_data_false_negatives.csv", index=False)

    comparison_df = build_missing_data_comparison_df(
        truth_keys=truth_keys,
        pred_keys=pred_keys,
        use_scenario=use_scenario
    )

    comparison_df.to_csv(DATA_DIR / "missing_data_comparison_details.csv", index=False)

    print("\nSaved:")
    print(DATA_DIR / "missing_data_agent_metrics.csv")
    print(DATA_DIR / "missing_data_true_positives.csv")
    print(DATA_DIR / "missing_data_false_positives.csv")
    print(DATA_DIR / "missing_data_false_negatives.csv")
    print(DATA_DIR / "missing_data_comparison_details.csv")

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positives": true_positives_df,
        "false_positives": false_positives_df,
        "false_negatives": false_negatives_df,
        "comparison_details": comparison_df
    }

def keys_to_df(keys, use_scenario):
    if not keys:
        if use_scenario:
            return pd.DataFrame(columns=["patient_id", "scenario_type", "missing_field"])
        return pd.DataFrame(columns=["patient_id", "missing_field"])

    if use_scenario:
        return pd.DataFrame(
            list(keys),
            columns=["patient_id", "scenario_type", "missing_field"]
        ).sort_values(["patient_id", "scenario_type", "missing_field"])

    return pd.DataFrame(
        list(keys),
        columns=["patient_id", "missing_field"]
    ).sort_values(["patient_id", "missing_field"])


# -----------------------------
# Combined Report
# -----------------------------

def run_all_evaluations():
    trend_results = evaluate_trend_agent()
    missing_results = evaluate_missing_data_agent()

    combined_summary = pd.DataFrame([
        {
            "agent": "trend_agent",
            "metric": "accuracy",
            "value": trend_results["accuracy"]
        },
        {
            "agent": "missing_data_agent",
            "metric": "precision",
            "value": missing_results["precision"]
        },
        {
            "agent": "missing_data_agent",
            "metric": "recall",
            "value": missing_results["recall"]
        },
        {
            "agent": "missing_data_agent",
            "metric": "f1_score",
            "value": missing_results["f1"]
        }
    ])

    combined_summary.to_csv(DATA_DIR / "agent_evaluation_summary.csv", index=False)

    print("\n" + "=" * 60)
    print("COMBINED AGENT EVALUATION SUMMARY")
    print("=" * 60)
    print(combined_summary)

    print("\nSaved:")
    print(DATA_DIR / "agent_evaluation_summary.csv")


if __name__ == "__main__":
    run_all_evaluations()
