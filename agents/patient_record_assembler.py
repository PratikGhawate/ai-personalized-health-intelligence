import json
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = DATA_DIR / "assembled_records"


# --------------------------------------------------
# Normalization helpers
# --------------------------------------------------

def normalize_text(value: Any) -> str:
    if pd.isna(value):
        return ""

    value = str(value).strip().lower()
    value = value.replace("/", " ")
    value = value.replace("-", " ")
    value = value.replace("_", " ")
    value = value.replace("&", "and")
    value = " ".join(value.split())
    value = value.replace(" ", "_")

    return value


def normalize_scenario(value: Any) -> str:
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


def clean_value(value: Any) -> Any:
    """
    Makes values JSON-safe and removes pandas/numpy NaN objects.
    """
    if pd.isna(value):
        return None

    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass

    return value


def dataframe_to_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Converts a patient-specific DataFrame into a list of clean dictionaries.
    """
    if df.empty:
        return []

    cleaned = df.copy()

    for col in cleaned.columns:
        cleaned[col] = cleaned[col].apply(clean_value)

    return cleaned.to_dict(orient="records")


# --------------------------------------------------
# Loading
# --------------------------------------------------

def load_csv_if_exists(filename: str) -> pd.DataFrame:
    path = DATA_DIR / filename

    if not path.exists():
        print(f"Warning: {filename} not found. Using empty DataFrame.")
        return pd.DataFrame()

    df = pd.read_csv(path)

    if "patient_id" in df.columns:
        df["patient_id"] = df["patient_id"].astype(str)

    if "scenario_type" in df.columns:
        df["scenario_type"] = df["scenario_type"].apply(normalize_scenario)

    return df


def load_all_data() -> Dict[str, pd.DataFrame]:
    data = {
        "patients": load_csv_if_exists("patients.csv"),
        "encounters": load_csv_if_exists("encounters.csv"),
        "labs": load_csv_if_exists("labs.csv"),
        "medications": load_csv_if_exists("medications.csv"),
        "symptoms": load_csv_if_exists("symptoms.csv"),
        "vitals": load_csv_if_exists("vitals.csv"),
        "lifestyle": load_csv_if_exists("lifestyle.csv"),
        "family_history": load_csv_if_exists("family_history.csv"),
        "medical_history": load_csv_if_exists("medical_history.csv"),
        "wearables": load_csv_if_exists("wearables.csv"),
        "trends": load_csv_if_exists("predicted_trends.csv"),
        "missing_context": load_csv_if_exists("predicted_missing_data.csv"),
    }

    return data


# --------------------------------------------------
# Patient slicing
# --------------------------------------------------

def get_patient_rows(df: pd.DataFrame, patient_id: str) -> pd.DataFrame:
    if df.empty or "patient_id" not in df.columns:
        return pd.DataFrame()

    return df[df["patient_id"].astype(str) == str(patient_id)].copy()


def sort_patient_tables(patient_data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """
    Sorts key tables so downstream agents receive data in a clean temporal order.
    """

    if not patient_data["encounters"].empty and "encounter_date" in patient_data["encounters"].columns:
        patient_data["encounters"]["encounter_date"] = pd.to_datetime(
            patient_data["encounters"]["encounter_date"],
            errors="coerce"
        )
        patient_data["encounters"] = patient_data["encounters"].sort_values("encounter_date")

    if not patient_data["labs"].empty and "lab_date" in patient_data["labs"].columns:
        patient_data["labs"]["lab_date"] = pd.to_datetime(
            patient_data["labs"]["lab_date"],
            errors="coerce"
        )
        sort_cols = ["lab_date"]

        if "canonical_lab_name" in patient_data["labs"].columns:
            sort_cols = ["canonical_lab_name", "lab_date"]
        elif "lab_name" in patient_data["labs"].columns:
            sort_cols = ["lab_name", "lab_date"]

        patient_data["labs"] = patient_data["labs"].sort_values(sort_cols)

    if not patient_data["medications"].empty and "start_date" in patient_data["medications"].columns:
        patient_data["medications"]["start_date"] = pd.to_datetime(
            patient_data["medications"]["start_date"],
            errors="coerce"
        )
        patient_data["medications"] = patient_data["medications"].sort_values("start_date")

    if not patient_data["symptoms"].empty and "onset_date" in patient_data["symptoms"].columns:
        patient_data["symptoms"]["onset_date"] = pd.to_datetime(
            patient_data["symptoms"]["onset_date"],
            errors="coerce"
        )
        patient_data["symptoms"] = patient_data["symptoms"].sort_values("onset_date")

    if not patient_data["vitals"].empty:
        date_col = None
        for candidate in ["date", "vital_date", "measurement_date"]:
            if candidate in patient_data["vitals"].columns:
                date_col = candidate
                break

        if date_col:
            patient_data["vitals"][date_col] = pd.to_datetime(
                patient_data["vitals"][date_col],
                errors="coerce"
            )
            patient_data["vitals"] = patient_data["vitals"].sort_values(date_col)

    if not patient_data["wearables"].empty:
        date_col = None
        for candidate in ["date", "wearable_date", "measurement_date"]:
            if candidate in patient_data["wearables"].columns:
                date_col = candidate
                break

        if date_col:
            patient_data["wearables"][date_col] = pd.to_datetime(
                patient_data["wearables"][date_col],
                errors="coerce"
            )
            patient_data["wearables"] = patient_data["wearables"].sort_values(date_col)

    return patient_data


# --------------------------------------------------
# Record assembly
# --------------------------------------------------

def build_patient_record(patient_id: str, data: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    patients = data["patients"]

    patient_row = get_patient_rows(patients, patient_id)

    if patient_row.empty:
        raise ValueError(f"Patient {patient_id} not found in patients.csv")

    profile = patient_row.iloc[0].to_dict()
    profile = {key: clean_value(value) for key, value in profile.items()}

    scenario_type = normalize_scenario(profile.get("scenario_type", ""))

    patient_data = {
        "encounters": get_patient_rows(data["encounters"], patient_id),
        "labs": get_patient_rows(data["labs"], patient_id),
        "medications": get_patient_rows(data["medications"], patient_id),
        "symptoms": get_patient_rows(data["symptoms"], patient_id),
        "vitals": get_patient_rows(data["vitals"], patient_id),
        "lifestyle": get_patient_rows(data["lifestyle"], patient_id),
        "family_history": get_patient_rows(data["family_history"], patient_id),
        "medical_history": get_patient_rows(data["medical_history"], patient_id),
        "wearables": get_patient_rows(data["wearables"], patient_id),
        "trends": get_patient_rows(data["trends"], patient_id),
        "missing_context": get_patient_rows(data["missing_context"], patient_id),
    }

    patient_data = sort_patient_tables(patient_data)

    patient_record = {
        "patient_id": str(patient_id),
        "scenario_type": scenario_type,
        "profile": profile,
        "encounters": dataframe_to_records(patient_data["encounters"]),
        "labs": dataframe_to_records(patient_data["labs"]),
        "trends": dataframe_to_records(patient_data["trends"]),
        "missing_context": dataframe_to_records(patient_data["missing_context"]),
        "symptoms": dataframe_to_records(patient_data["symptoms"]),
        "medications": dataframe_to_records(patient_data["medications"]),
        "vitals": dataframe_to_records(patient_data["vitals"]),
        "lifestyle": dataframe_to_records(patient_data["lifestyle"]),
        "family_history": dataframe_to_records(patient_data["family_history"]),
        "medical_history": dataframe_to_records(patient_data["medical_history"]),
        "wearables": dataframe_to_records(patient_data["wearables"]),
        "record_summary": {
            "num_encounters": len(patient_data["encounters"]),
            "num_labs": len(patient_data["labs"]),
            "num_trends": len(patient_data["trends"]),
            "num_missing_context_flags": len(patient_data["missing_context"]),
            "num_symptoms": len(patient_data["symptoms"]),
            "num_medications": len(patient_data["medications"]),
            "num_vitals": len(patient_data["vitals"]),
            "num_wearable_rows": len(patient_data["wearables"]),
        }
    }

    return patient_record


def build_all_patient_records(data: Dict[str, pd.DataFrame]) -> List[Dict[str, Any]]:
    patients = data["patients"]

    if patients.empty:
        raise ValueError("patients.csv is missing or empty.")

    if "patient_id" not in patients.columns:
        raise ValueError("patients.csv must contain patient_id.")

    patient_ids = patients["patient_id"].astype(str).unique().tolist()

    records = []

    for patient_id in patient_ids:
        record = build_patient_record(patient_id, data)
        records.append(record)

    return records


# --------------------------------------------------
# Output
# --------------------------------------------------

def save_jsonl(records: List[Dict[str, Any]], output_path: Path) -> None:
    with open(output_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, default=str) + "\n")


def save_individual_json(records: List[Dict[str, Any]], output_dir: Path) -> None:
    individual_dir = output_dir / "individual_patients"
    individual_dir.mkdir(parents=True, exist_ok=True)

    for record in records:
        patient_id = record["patient_id"]
        output_path = individual_dir / f"{patient_id}.json"

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2, default=str)


def save_summary_csv(records: List[Dict[str, Any]], output_path: Path) -> None:
    rows = []

    for record in records:
        row = {
            "patient_id": record["patient_id"],
            "scenario_type": record["scenario_type"],
            "num_encounters": record["record_summary"]["num_encounters"],
            "num_labs": record["record_summary"]["num_labs"],
            "num_trends": record["record_summary"]["num_trends"],
            "num_missing_context_flags": record["record_summary"]["num_missing_context_flags"],
            "num_symptoms": record["record_summary"]["num_symptoms"],
            "num_medications": record["record_summary"]["num_medications"],
            "num_vitals": record["record_summary"]["num_vitals"],
            "num_wearable_rows": record["record_summary"]["num_wearable_rows"],
        }

        rows.append(row)

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(output_path, index=False)


def print_sample_record(records: List[Dict[str, Any]], patient_id: str | None = None) -> None:
    if not records:
        print("No patient records assembled.")
        return

    sample = None

    if patient_id:
        for record in records:
            if record["patient_id"] == patient_id:
                sample = record
                break

    if sample is None:
        sample = records[0]

    compact_sample = {
        "patient_id": sample["patient_id"],
        "scenario_type": sample["scenario_type"],
        "record_summary": sample["record_summary"],
        "sample_labs": sample["labs"][:3],
        "sample_trends": sample["trends"][:3],
        "sample_missing_context": sample["missing_context"][:3],
        "sample_symptoms": sample["symptoms"][:3],
        "sample_medications": sample["medications"][:3],
    }

    print("\nSample assembled patient record")
    print("--------------------------------")
    print(json.dumps(compact_sample, indent=2, default=str))


def run_patient_record_assembler(sample_patient_id: str | None = None) -> List[Dict[str, Any]]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data = load_all_data()
    records = build_all_patient_records(data)

    jsonl_path = OUTPUT_DIR / "patient_records.jsonl"
    summary_path = OUTPUT_DIR / "patient_record_summary.csv"

    save_jsonl(records, jsonl_path)
    save_individual_json(records, OUTPUT_DIR)
    save_summary_csv(records, summary_path)

    print("\nPatient Record Assembler")
    print("------------------------")
    print(f"Total patient records assembled: {len(records)}")
    print(f"Saved JSONL: {jsonl_path}")
    print(f"Saved individual JSON files: {OUTPUT_DIR / 'individual_patients'}")
    print(f"Saved summary CSV: {summary_path}")

    print_sample_record(records, sample_patient_id)

    return records


if __name__ == "__main__":
    run_patient_record_assembler()
