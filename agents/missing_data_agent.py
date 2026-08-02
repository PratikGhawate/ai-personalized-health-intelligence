import json
import sys

import pandas as pd
from pathlib import Path
from typing import Dict, List, Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA_DIR = ROOT / "data"
MISSING_CONTEXT_CONFIG_PATH = ROOT / "evaluation" / "missing_context_config.json"


MISSING_TOKENS = {
    "",
    " ",
    "missing",
    "Missing",
    "MISSING",
    "unknown",
    "Unknown",
    "UNKNOWN",
    "none",
    "None",
    "NA",
    "N/A",
    "nan",
    "NaN",
    "NULL",
    "null",
}


# --------------------------------------------------
# Normalization Helpers
# --------------------------------------------------

def is_missing(value: Any) -> bool:
    """
    Returns True if a value should be treated as missing.
    Handles None, NaN, blank strings, 'missing', 'unknown', etc.
    """
    if pd.isna(value):
        return True

    if isinstance(value, str):
        return value.strip() in MISSING_TOKENS

    return False


def normalize_text(value: Any) -> str:
    if pd.isna(value):
        return ""

    value = str(value).strip().lower()
    value = value.replace("/", " ")
    value = value.replace("-", " ")
    value = value.replace("&", "and")
    value = "_".join(value.split())

    return value


def normalize_scenario(value: Any) -> str:
    """
    Normalizes scenario names so different formats still match the rules.
    """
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

        "thyroid": "thyroid_endocrine_pattern",
        "thyroid_endocrine": "thyroid_endocrine_pattern",
        "thyroid_endocrine_pattern": "thyroid_endocrine_pattern",

        "medication": "medication_safety",
        "medication_safety": "medication_safety",
        "medication_safety_side_effect_context": "medication_safety",
        "medication_safety_side_effect": "medication_safety",

        "inflammation": "inflammation_autoimmune_signal",
        "autoimmune": "inflammation_autoimmune_signal",
        "inflammation_autoimmune": "inflammation_autoimmune_signal",
        "inflammation_autoimmune_signal": "inflammation_autoimmune_signal",

        "sleep": "sleep_wearable_recovery_trend",
        "wearable": "sleep_wearable_recovery_trend",
        "sleep_wearable": "sleep_wearable_recovery_trend",
        "sleep_wearable_recovery_trend": "sleep_wearable_recovery_trend",
    }

    return aliases.get(value, value)


def normalize_missing_field(value: Any) -> str:
    """
    Normalizes missing-field names so agent output matches ground truth better.
    """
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


# --------------------------------------------------
# Table Helpers
# --------------------------------------------------

def has_non_missing_value(df: pd.DataFrame, column: str) -> bool:
    """
    Checks whether a column exists and has at least one non-missing value.
    """
    if df.empty or column not in df.columns:
        return False

    return df[column].apply(lambda x: not is_missing(x)).any()


def get_lab_name_col(labs_df: pd.DataFrame) -> str | None:
    if "canonical_lab_name" in labs_df.columns:
        return "canonical_lab_name"
    if "lab_name" in labs_df.columns:
        return "lab_name"
    return None


def get_lab_value_col(labs_df: pd.DataFrame) -> str | None:
    if "lab_value" in labs_df.columns:
        return "lab_value"
    if "value" in labs_df.columns:
        return "value"
    return None


def has_lab(labs_df: pd.DataFrame, lab_keywords: List[str]) -> bool:
    """
    Checks whether patient has at least one non-missing lab matching keywords.
    Supports your labs.csv columns:
    - canonical_lab_name
    - lab_value
    """
    if labs_df.empty:
        return False

    lab_name_col = get_lab_name_col(labs_df)
    value_col = get_lab_value_col(labs_df)

    if lab_name_col is None or value_col is None:
        return False

    temp = labs_df.copy()
    temp["lab_name_norm"] = temp[lab_name_col].astype(str).str.lower()

    matched = temp[
        temp["lab_name_norm"].apply(
            lambda name: any(keyword.lower() in name for keyword in lab_keywords)
        )
    ]

    if matched.empty:
        return False

    return matched[value_col].apply(lambda x: not is_missing(x)).any()


def count_lab_measurements(labs_df: pd.DataFrame, lab_keywords: List[str]) -> int:
    """
    Counts non-missing lab measurements for longitudinal checks.
    Supports your labs.csv columns:
    - canonical_lab_name
    - lab_value
    """
    if labs_df.empty:
        return 0

    lab_name_col = get_lab_name_col(labs_df)
    value_col = get_lab_value_col(labs_df)

    if lab_name_col is None or value_col is None:
        return 0

    temp = labs_df.copy()
    temp["lab_name_norm"] = temp[lab_name_col].astype(str).str.lower()

    matched = temp[
        temp["lab_name_norm"].apply(
            lambda name: any(keyword.lower() in name for keyword in lab_keywords)
        )
    ]

    if matched.empty:
        return 0

    return matched[value_col].apply(lambda x: not is_missing(x)).sum()


def has_condition(history_df: pd.DataFrame, condition_keywords: List[str]) -> bool:
    """
    Checks whether patient has a medical history condition.
    """
    if history_df.empty or "condition_name" not in history_df.columns:
        return False

    temp = history_df.copy()
    temp["condition_norm"] = temp["condition_name"].astype(str).str.lower()

    if "status" in temp.columns:
        temp = temp[
            ~temp["status"]
            .astype(str)
            .str.lower()
            .isin(["missing", "unknown", "none", "nan"])
        ]

    return temp["condition_norm"].apply(
        lambda name: any(keyword.lower() in name for keyword in condition_keywords)
    ).any()


def has_family_history(family_df: pd.DataFrame, condition_keywords: List[str]) -> bool:
    """
    Checks whether family history includes a condition.
    """
    if family_df.empty or "condition_name" not in family_df.columns:
        return False

    temp = family_df.copy()
    temp["condition_norm"] = temp["condition_name"].astype(str).str.lower()

    if "status" in temp.columns:
        temp = temp[
            ~temp["status"]
            .astype(str)
            .str.lower()
            .isin(["missing", "unknown", "none", "nan"])
        ]

    return temp["condition_norm"].apply(
        lambda name: any(keyword.lower() in name for keyword in condition_keywords)
    ).any()


def has_symptom(symptoms_df: pd.DataFrame, symptom_keywords: List[str]) -> bool:
    """
    Checks whether patient has a relevant symptom.
    """
    if symptoms_df.empty or "symptom_name" not in symptoms_df.columns:
        return False

    temp = symptoms_df.copy()
    temp["symptom_norm"] = temp["symptom_name"].astype(str).str.lower()

    return temp["symptom_norm"].apply(
        lambda name: any(keyword.lower() in name for keyword in symptom_keywords)
    ).any()


def has_medication(meds_df: pd.DataFrame) -> bool:
    """
    Checks whether medication list exists.
    """
    if meds_df.empty or "medication_name" not in meds_df.columns:
        return False

    return meds_df["medication_name"].apply(lambda x: not is_missing(x)).any()


def medication_field_missing(meds_df: pd.DataFrame, field: str) -> bool:
    """
    Checks whether a medication field like dose, frequency, or start_date is missing.
    Returns True if at least one medication has that field missing.
    """
    if meds_df.empty:
        return True

    if field not in meds_df.columns:
        return True

    return meds_df[field].apply(is_missing).any()


# --------------------------------------------------
# Missing-Data Agent
# --------------------------------------------------

class MissingDataAgent:
    """
    CareGraph Missing-Data Agent.

    Goal:
    Detect clinically relevant missing context for each synthetic patient scenario.

    This agent does not diagnose or recommend treatment.
    It only flags absent data needed for safer clinician-supervised interpretation.
    """

    def __init__(self):
        self.rules = {
            "metabolic_risk": [
                {
                    "field": "blood_pressure",
                    "reason": "Blood pressure helps interpret metabolic and cardiovascular risk context.",
                    "priority": "high",
                },
                {
                    "field": "family_history_diabetes",
                    "reason": "Family history helps interpret inherited metabolic risk.",
                    "priority": "high",
                },
                {
                    "field": "activity_level",
                    "reason": "Activity level helps interpret glucose and A1c trends.",
                    "priority": "medium",
                },
                {
                    "field": "sleep_context",
                    "reason": "Sleep context helps interpret fatigue, metabolic risk, and glucose trends.",
                    "priority": "medium",
                },
                {
                    "field": "longitudinal_a1c_value",
                    "reason": "Longitudinal A1c values are needed to evaluate blood sugar trend over time.",
                    "priority": "high",
                },
                {
                    "field": "longitudinal_fasting_glucose_value",
                    "reason": "Longitudinal fasting glucose values provide additional metabolic trend context.",
                    "priority": "medium",
                },
            ],

            "cardiovascular_risk": [
                {
                    "field": "blood_pressure",
                    "reason": "Blood pressure is essential cardiovascular risk context.",
                    "priority": "high",
                },
                {
                    "field": "family_history_heart_disease",
                    "reason": "Family history helps interpret inherited cardiovascular risk.",
                    "priority": "high",
                },
                {
                    "field": "smoking_status",
                    "reason": "Smoking status is a major cardiovascular risk factor.",
                    "priority": "high",
                },
                {
                    "field": "ldl",
                    "reason": "LDL history is needed for cholesterol trend interpretation.",
                    "priority": "high",
                },
                {
                    "field": "triglycerides",
                    "reason": "Triglycerides help interpret metabolic and cardiovascular risk context.",
                    "priority": "medium",
                },
                {
                    "field": "apob",
                    "reason": "ApoB may provide additional cardiovascular risk context when available.",
                    "priority": "low",
                },
                {
                    "field": "lpa",
                    "reason": "Lp(a) may provide additional inherited cardiovascular risk context when available.",
                    "priority": "low",
                },
            ],

            "kidney_safety": [
                {
                    "field": "creatinine",
                    "reason": "Creatinine is needed to estimate kidney function.",
                    "priority": "high",
                },
                {
                    "field": "egfr",
                    "reason": "eGFR is a key kidney function marker.",
                    "priority": "high",
                },
                {
                    "field": "blood_pressure",
                    "reason": "Blood pressure is important for kidney health interpretation.",
                    "priority": "high",
                },
                {
                    "field": "diabetes_history",
                    "reason": "Diabetes history affects kidney risk interpretation.",
                    "priority": "high",
                },
                {
                    "field": "medication_list",
                    "reason": "Medication list is needed because some medications require kidney function review.",
                    "priority": "high",
                },
            ],

            "liver_enzyme_trend": [
                {
                    "field": "alt",
                    "reason": "ALT is needed to evaluate liver enzyme trend.",
                    "priority": "high",
                },
                {
                    "field": "ast",
                    "reason": "AST is needed to evaluate liver or muscle-related enzyme trend.",
                    "priority": "high",
                },
                {
                    "field": "alcohol_use",
                    "reason": "Alcohol use helps interpret liver enzyme abnormalities.",
                    "priority": "high",
                },
                {
                    "field": "supplement_history",
                    "reason": "Supplement history may affect liver enzyme interpretation.",
                    "priority": "medium",
                },
                {
                    "field": "medication_list",
                    "reason": "Medication history helps interpret liver enzyme changes.",
                    "priority": "high",
                },
            ],

            "anemia_fatigue": [
                {
                    "field": "hemoglobin",
                    "reason": "Hemoglobin is needed to evaluate anemia-related patterns.",
                    "priority": "high",
                },
                {
                    "field": "ferritin",
                    "reason": "Ferritin helps interpret iron stores in fatigue or anemia context.",
                    "priority": "high",
                },
                {
                    "field": "b12",
                    "reason": "B12 helps interpret fatigue, anemia, and neurologic symptoms.",
                    "priority": "medium",
                },
                {
                    "field": "symptom_duration",
                    "reason": "Symptom duration helps determine whether fatigue is persistent or recent.",
                    "priority": "medium",
                },
            ],

            "thyroid_endocrine_pattern": [
                {
                    "field": "tsh",
                    "reason": "TSH is the main screening marker for thyroid function.",
                    "priority": "high",
                },
                {
                    "field": "free_t4",
                    "reason": "Free T4 helps interpret abnormal or changing TSH.",
                    "priority": "high",
                },
                {
                    "field": "symptom_timeline",
                    "reason": "Symptom timeline helps connect thyroid labs with fatigue, weight change, or palpitations.",
                    "priority": "medium",
                },
                {
                    "field": "medication_or_supplement_history",
                    "reason": "Some medications or supplements can affect thyroid lab interpretation.",
                    "priority": "medium",
                },
            ],

            "medication_safety": [
                {
                    "field": "medication_list",
                    "reason": "Medication list is required for medication safety review.",
                    "priority": "high",
                },
                {
                    "field": "medication_dose",
                    "reason": "Dose is required for safe medication context review.",
                    "priority": "high",
                },
                {
                    "field": "medication_frequency",
                    "reason": "Frequency is required for safe medication context review.",
                    "priority": "high",
                },
                {
                    "field": "medication_start_date",
                    "reason": "Start date helps connect medications with symptoms or lab changes.",
                    "priority": "medium",
                },
                {
                    "field": "allergy_history",
                    "reason": "Allergy history is important for medication safety review.",
                    "priority": "high",
                },
            ],

            "inflammation_autoimmune_signal": [
                {
                    "field": "crp",
                    "reason": "CRP helps evaluate general inflammation context.",
                    "priority": "medium",
                },
                {
                    "field": "esr",
                    "reason": "ESR helps evaluate inflammatory or autoimmune context.",
                    "priority": "medium",
                },
                {
                    "field": "symptom_duration",
                    "reason": "Symptom duration helps interpret inflammatory symptoms.",
                    "priority": "medium",
                },
                {
                    "field": "infection_history",
                    "reason": "Infection history helps avoid overinterpreting inflammatory markers.",
                    "priority": "high",
                },
                {
                    "field": "repeat_marker",
                    "reason": "Repeat inflammatory markers help determine whether elevation is persistent.",
                    "priority": "medium",
                },
            ],

            "sleep_wearable_recovery_trend": [
                {
                    "field": "wearable_baseline",
                    "reason": "Baseline wearable data is needed to interpret changes over time.",
                    "priority": "medium",
                },
                {
                    "field": "sleep_context",
                    "reason": "Sleep context helps interpret fatigue and wearable recovery trends.",
                    "priority": "medium",
                },
                {
                    "field": "resting_heart_rate",
                    "reason": "Resting heart rate trend helps interpret recovery or stress patterns.",
                    "priority": "medium",
                },
                {
                    "field": "symptom_context",
                    "reason": "Symptoms are needed before interpreting wearable trends clinically.",
                    "priority": "high",
                },
            ],
        }

    def is_field_present(
        self,
        field: str,
        patient_data: Dict[str, pd.DataFrame],
    ) -> bool:
        labs = patient_data["labs"]
        vitals = patient_data["vitals"]
        lifestyle = patient_data["lifestyle"]
        family = patient_data["family_history"]
        history = patient_data["medical_history"]
        meds = patient_data["medications"]
        symptoms = patient_data["symptoms"]
        wearables = patient_data["wearables"]

        # Vitals
        if field == "blood_pressure":
            return (
                has_non_missing_value(vitals, "systolic_bp")
                and has_non_missing_value(vitals, "diastolic_bp")
            )

        if field == "resting_heart_rate":
            return (
                has_non_missing_value(wearables, "resting_heart_rate")
                or has_non_missing_value(vitals, "resting_hr")
            )

        # Lifestyle
        if field == "activity_level":
            return has_non_missing_value(lifestyle, "activity_level")

        if field == "smoking_status":
            return has_non_missing_value(lifestyle, "smoking_status")

        if field == "alcohol_use":
            return has_non_missing_value(lifestyle, "alcohol_use")

        if field == "sleep_context":
            return (
                has_non_missing_value(lifestyle, "sleep_hours")
                or has_non_missing_value(wearables, "sleep_hours")
                or has_symptom(symptoms, ["sleep", "insomnia", "poor sleep"])
            )

        # Family history
        if field == "family_history_diabetes":
            return has_family_history(family, ["diabetes"])

        if field == "family_history_heart_disease":
            return has_family_history(family, ["heart", "cardiac", "cardiovascular"])

        # Medical history
        if field == "diabetes_history":
            return has_condition(history, ["diabetes", "prediabetes"])

        if field == "infection_history":
            return has_condition(history, ["infection"]) or has_symptom(symptoms, ["fever"])

        # Symptoms
        if field == "symptom_duration":
            return has_non_missing_value(symptoms, "duration_days")

        if field == "symptom_timeline":
            return has_non_missing_value(symptoms, "onset_date")

        if field == "symptom_context":
            return not symptoms.empty and has_non_missing_value(symptoms, "symptom_name")

        # Medication
        if field == "medication_list":
            return has_medication(meds)

        if field == "medication_dose":
            return has_medication(meds) and not medication_field_missing(meds, "dose")

        if field == "medication_frequency":
            return has_medication(meds) and not medication_field_missing(meds, "frequency")

        if field == "medication_start_date":
            return has_medication(meds) and not medication_field_missing(meds, "start_date")

        if field == "allergy_history":
            for col in ["allergies", "allergy", "allergy_history"]:
                if col in meds.columns:
                    return has_non_missing_value(meds, col)
            return False

        if field == "supplement_history":
            if "supplement_history" in lifestyle.columns:
                return has_non_missing_value(lifestyle, "supplement_history")

            if "medication_type" in meds.columns:
                supplement_rows = meds[
                    meds["medication_type"]
                    .astype(str)
                    .str.lower()
                    .str.contains("supplement", na=False)
                ]
                return not supplement_rows.empty

            return False

        if field == "medication_or_supplement_history":
            return has_medication(meds) or self.is_field_present("supplement_history", patient_data)

        # Longitudinal lab context
        if field == "longitudinal_a1c_value":
            return count_lab_measurements(labs, ["a1c", "hba1c", "hemoglobin a1c"]) >= 2

        if field == "longitudinal_fasting_glucose_value":
            return count_lab_measurements(labs, ["glucose", "fasting glucose"]) >= 2

        if field == "repeat_marker":
            return count_lab_measurements(labs, ["crp", "esr"]) >= 2

        if field == "wearable_baseline":
            return len(wearables) >= 2

        # Lab existence
        lab_map = {
            "ldl": ["ldl"],
            "hdl": ["hdl"],
            "total_cholesterol": ["total cholesterol", "cholesterol"],
            "triglycerides": ["triglycerides"],
            "apob": ["apob", "apo b"],
            "lpa": ["lp(a)", "lpa", "lipoprotein a"],

            "creatinine": ["creatinine"],
            "egfr": ["egfr"],
            "bun": ["bun"],

            "alt": ["alt"],
            "ast": ["ast"],
            "alp": ["alp"],
            "bilirubin": ["bilirubin"],

            "hemoglobin": ["hemoglobin"],
            "hematocrit": ["hematocrit"],
            "mcv": ["mcv"],
            "ferritin": ["ferritin"],
            "iron": ["iron"],
            "b12": ["b12", "vitamin b12"],
            "folate": ["folate"],

            "tsh": ["tsh"],
            "free_t4": ["free t4", "ft4"],

            "crp": ["crp"],
            "esr": ["esr"],
            "wbc": ["wbc"],
            "ana": ["ana"],
        }

        if field in lab_map:
            return has_lab(labs, lab_map[field])

        return False

    def predict_for_patient(
        self,
        patient_id: str,
        scenario_type: str,
        patient_data: Dict[str, pd.DataFrame],
    ) -> List[Dict[str, Any]]:

        scenario_type = normalize_scenario(scenario_type)

        if scenario_type not in self.rules:
            print(
                f"Warning: No rules found for scenario_type={scenario_type}, patient_id={patient_id}"
            )
            return []

        predictions = []

        for rule in self.rules[scenario_type]:
            field = normalize_missing_field(rule["field"])

            if not self.is_field_present(field, patient_data):
                predictions.append(
                    {
                        "patient_id": str(patient_id),
                        "scenario_type": scenario_type,
                        "missing_field": field,
                        "reason": rule["reason"],
                        "priority": rule["priority"],
                    }
                )

        return predictions


# --------------------------------------------------
# Runner / Evaluation
# --------------------------------------------------

def load_data(data_dir: Path) -> Dict[str, pd.DataFrame]:
    files = {
        "patients": "patients.csv",
        "labs": "labs.csv",
        "vitals": "vitals.csv",
        "lifestyle": "lifestyle.csv",
        "family_history": "family_history.csv",
        "medical_history": "medical_history.csv",
        "medications": "medications.csv",
        "symptoms": "symptoms.csv",
        "wearables": "wearables.csv",
        "ground_truth_missing_data": "ground_truth_missing_data.csv",
    }

    data = {}

    for key, filename in files.items():
        path = data_dir / filename

        if path.exists():
            df = pd.read_csv(path)

            if "patient_id" in df.columns:
                df["patient_id"] = df["patient_id"].astype(str)

            if "scenario_type" in df.columns:
                df["scenario_type"] = df["scenario_type"].apply(normalize_scenario)

            if "missing_field" in df.columns:
                df["missing_field"] = df["missing_field"].apply(normalize_missing_field)

            data[key] = df
        else:
            data[key] = pd.DataFrame()

    return data


def get_patient_subset(df: pd.DataFrame, patient_id: str) -> pd.DataFrame:
    if df.empty or "patient_id" not in df.columns:
        return pd.DataFrame()

    return df[df["patient_id"].astype(str) == str(patient_id)].copy()


def run_missing_data_agent_legacy(data_dir: Path) -> pd.DataFrame:
    data = load_data(data_dir)

    patients = data["patients"]

    if patients.empty:
        raise ValueError("patients.csv is missing or empty.")

    if "patient_id" not in patients.columns:
        raise ValueError("patients.csv must contain patient_id.")

    if "scenario_type" not in patients.columns:
        raise ValueError("patients.csv must contain scenario_type.")

    print("\nScenario counts in patients.csv")
    print("-------------------------------")
    print(patients["scenario_type"].value_counts(dropna=False))

    agent = MissingDataAgent()
    all_predictions = []

    for _, row in patients.iterrows():
        patient_id = str(row["patient_id"])
        scenario_type = row["scenario_type"]

        patient_data = {
            "labs": get_patient_subset(data["labs"], patient_id),
            "vitals": get_patient_subset(data["vitals"], patient_id),
            "lifestyle": get_patient_subset(data["lifestyle"], patient_id),
            "family_history": get_patient_subset(data["family_history"], patient_id),
            "medical_history": get_patient_subset(data["medical_history"], patient_id),
            "medications": get_patient_subset(data["medications"], patient_id),
            "symptoms": get_patient_subset(data["symptoms"], patient_id),
            "wearables": get_patient_subset(data["wearables"], patient_id),
        }

        predictions = agent.predict_for_patient(
            patient_id=patient_id,
            scenario_type=scenario_type,
            patient_data=patient_data,
        )

        all_predictions.extend(predictions)

    predictions_df = pd.DataFrame(all_predictions)

    if predictions_df.empty:
        predictions_df = pd.DataFrame(
            columns=[
                "patient_id",
                "scenario_type",
                "missing_field",
                "reason",
                "priority",
            ]
        )

    predictions_df["patient_id"] = predictions_df["patient_id"].astype(str)
    predictions_df["scenario_type"] = predictions_df["scenario_type"].apply(normalize_scenario)
    predictions_df["missing_field"] = predictions_df["missing_field"].apply(normalize_missing_field)

    output_path = data_dir / "predicted_missing_data.csv"
    predictions_df.to_csv(output_path, index=False)

    print(f"\nSaved predictions to: {output_path}")
    print(f"Predicted missing-data rows: {len(predictions_df)}")

    if not predictions_df.empty:
        print("\nPrediction counts by scenario")
        print("-----------------------------")
        print(predictions_df["scenario_type"].value_counts(dropna=False))

        print("\nSample predictions")
        print("------------------")
        print(predictions_df.head(20))

    return predictions_df


def run_missing_data_agent(data_dir: Path) -> pd.DataFrame:
    """Run the frozen stateful detector while retaining the legacy evaluator."""
    if not MISSING_CONTEXT_CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Frozen missing-context config not found: {MISSING_CONTEXT_CONFIG_PATH}"
        )
    config = json.loads(MISSING_CONTEXT_CONFIG_PATH.read_text(encoding="utf-8"))
    from evaluation.missing_context_v2 import (
        CANONICAL_MAPPING_VERSION,
        VERSION,
        predict,
    )

    if config.get("config_version") != VERSION:
        raise ValueError("Frozen missing-context detector version mismatch")
    if config.get("canonical_mapping_version") != CANONICAL_MAPPING_VERSION:
        raise ValueError("Frozen missing-context canonical mapping mismatch")
    predictions_df, states_df = predict(data_dir)
    output_path = data_dir / "predicted_missing_data.csv"
    state_path = data_dir / "predicted_missing_context_states.csv"
    predictions_df.to_csv(output_path, index=False)
    states_df.to_csv(state_path, index=False)
    print(f"Saved predictions to: {output_path}")
    print(f"Saved context states to: {state_path}")
    print(f"Detector: {VERSION}; predictions: {len(predictions_df)}")
    return predictions_df


def evaluate_missing_data(data_dir: Path, predictions_df: pd.DataFrame) -> None:
    truth_path = data_dir / "ground_truth_missing_data.csv"

    if not truth_path.exists():
        print("No ground_truth_missing_data.csv found. Skipping evaluation.")
        return

    truth = pd.read_csv(truth_path)

    required_cols = {"patient_id", "missing_field"}

    if not required_cols.issubset(truth.columns):
        print("ground_truth_missing_data.csv must contain patient_id and missing_field.")
        return

    truth["patient_id"] = truth["patient_id"].astype(str)
    truth["missing_field"] = truth["missing_field"].apply(normalize_missing_field)

    if "scenario_type" in truth.columns:
        truth["scenario_type"] = truth["scenario_type"].apply(normalize_scenario)
    else:
        truth["scenario_type"] = ""

    predictions_df = predictions_df.copy()
    predictions_df["patient_id"] = predictions_df["patient_id"].astype(str)
    predictions_df["missing_field"] = predictions_df["missing_field"].apply(normalize_missing_field)

    if "scenario_type" in predictions_df.columns:
        predictions_df["scenario_type"] = predictions_df["scenario_type"].apply(normalize_scenario)
    else:
        predictions_df["scenario_type"] = ""

    use_scenario = (
        truth["scenario_type"].astype(str).str.len().gt(0).any()
        and predictions_df["scenario_type"].astype(str).str.len().gt(0).any()
    )

    if use_scenario:
        pred_pairs = set(
            zip(
                predictions_df["patient_id"],
                predictions_df["scenario_type"],
                predictions_df["missing_field"],
            )
        )

        truth_pairs = set(
            zip(
                truth["patient_id"],
                truth["scenario_type"],
                truth["missing_field"],
            )
        )
    else:
        pred_pairs = set(
            zip(
                predictions_df["patient_id"],
                predictions_df["missing_field"],
            )
        )

        truth_pairs = set(
            zip(
                truth["patient_id"],
                truth["missing_field"],
            )
        )

    true_positives = len(pred_pairs & truth_pairs)
    false_positives = len(pred_pairs - truth_pairs)
    false_negatives = len(truth_pairs - pred_pairs)

    precision = (
        true_positives / (true_positives + false_positives)
        if (true_positives + false_positives)
        else 0
    )

    recall = (
        true_positives / (true_positives + false_negatives)
        if (true_positives + false_negatives)
        else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0
    )

    print("\nMissing-Data Agent Evaluation")
    print("-----------------------------")
    print(f"Truth rows:       {len(truth_pairs)}")
    print(f"Prediction rows:  {len(pred_pairs)}")
    print(f"True positives:   {true_positives}")
    print(f"False positives:  {false_positives}")
    print(f"False negatives:  {false_negatives}")
    print(f"Precision:        {precision:.3f}")
    print(f"Recall:           {recall:.3f}")
    print(f"F1 Score:         {f1:.3f}")

    false_positive_pairs = pred_pairs - truth_pairs
    false_negative_pairs = truth_pairs - pred_pairs

    false_positive_df = pairs_to_df(false_positive_pairs, use_scenario)
    false_negative_df = pairs_to_df(false_negative_pairs, use_scenario)

    false_positive_df.to_csv(data_dir / "missing_data_false_positives.csv", index=False)
    false_negative_df.to_csv(data_dir / "missing_data_false_negatives.csv", index=False)

    metrics_df = pd.DataFrame(
        [
            {
                "true_positives": true_positives,
                "false_positives": false_positives,
                "false_negatives": false_negatives,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
            }
        ]
    )

    metrics_df.to_csv(data_dir / "missing_data_agent_metrics.csv", index=False)

    print("\nSaved:")
    print(data_dir / "missing_data_agent_metrics.csv")
    print(data_dir / "missing_data_false_positives.csv")
    print(data_dir / "missing_data_false_negatives.csv")

    print("\nSample False Positives")
    print("----------------------")
    if false_positive_df.empty:
        print("No false positives.")
    else:
        print(false_positive_df.head(20))

    print("\nSample False Negatives")
    print("----------------------")
    if false_negative_df.empty:
        print("No false negatives.")
    else:
        print(false_negative_df.head(20))


def pairs_to_df(pairs, use_scenario: bool) -> pd.DataFrame:
    if not pairs:
        if use_scenario:
            return pd.DataFrame(columns=["patient_id", "scenario_type", "missing_field"])
        return pd.DataFrame(columns=["patient_id", "missing_field"])

    if use_scenario:
        return pd.DataFrame(
            list(pairs),
            columns=["patient_id", "scenario_type", "missing_field"],
        ).sort_values(["patient_id", "scenario_type", "missing_field"])

    return pd.DataFrame(
        list(pairs),
        columns=["patient_id", "missing_field"],
    ).sort_values(["patient_id", "missing_field"])


if __name__ == "__main__":
    predictions = run_missing_data_agent(DATA_DIR)
    evaluate_missing_data(DATA_DIR, predictions)
