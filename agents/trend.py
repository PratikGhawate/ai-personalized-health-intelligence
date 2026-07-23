import pandas as pd
from pathlib import Path


DATA_DIR = Path("/Users/pratik/Desktop/O1/personalized care/data")


def normalize_lab_name(value):
    if pd.isna(value):
        return ""

    value = str(value).strip().lower()
    value = value.replace("-", " ")
    value = value.replace("_", " ")
    value = " ".join(value.split())

    aliases = {
        "a1c": "A1c",
        "hba1c": "A1c",
        "hemoglobin a1c": "A1c",

        "fasting glucose": "Fasting glucose",
        "glucose": "Fasting glucose",

        "ldl": "LDL",
        "ldl cholesterol": "LDL",

        "hdl": "HDL",
        "hdl cholesterol": "HDL",

        "total cholesterol": "Total cholesterol",
        "cholesterol": "Total cholesterol",

        "triglycerides": "Triglycerides",

        # Added support for ApoB
        "apob": "ApoB",
        "apo b": "ApoB",
        "apo-b": "ApoB",
        "apolipoprotein b": "ApoB",

        # Added support for Lp(a)
        "lp(a)": "Lp(a)",
        "lpa": "Lp(a)",
        "lp a": "Lp(a)",
        "lipoprotein a": "Lp(a)",
        "lipoprotein(a)": "Lp(a)",

        "creatinine": "Creatinine",
        "egfr": "eGFR",
        "e gfr": "eGFR",
        "bun": "BUN",

        "alt": "ALT",
        "ast": "AST",
        "alp": "ALP",
        "bilirubin": "Bilirubin",

        "hemoglobin": "Hemoglobin",
        "hematocrit": "Hematocrit",
        "mcv": "MCV",
        "ferritin": "Ferritin",
        "iron": "Iron",
        "b12": "B12",
        "vitamin b12": "B12",
        "folate": "Folate",

        "tsh": "TSH",
        "free t4": "Free T4",
        "ft4": "Free T4",
        "free t3": "Free T3",
        "ft3": "Free T3",

        "crp": "CRP",
        "esr": "ESR",
        "wbc": "WBC",
        "ana": "ANA",
    }

    return aliases.get(value, value.title())

def detect_trend(values, tolerance=0.08):
    """
    Detects longitudinal trend from numeric lab values.

    tolerance=0.08 means:
    - change greater than +8% = increasing
    - change less than -8% = decreasing
    - within ±8% = stable

    This reduces false increasing/decreasing labels caused by small noise.
    """
    values = pd.to_numeric(values, errors="coerce")
    values = [v for v in values if pd.notna(v)]

    if len(values) < 2:
        return "insufficient_data"

    first = values[0]
    last = values[-1]

    if first == 0:
        return "insufficient_data"

    percent_change = (last - first) / abs(first)

    if percent_change > tolerance:
        return "increasing"
    elif percent_change < -tolerance:
        return "decreasing"
    else:
        return "stable"

def run_trend_agent():
    labs_path = DATA_DIR / "labs.csv"
    labs = pd.read_csv(labs_path)

    required_cols = {
        "patient_id",
        "lab_date",
        "canonical_lab_name",
        "lab_value",
    }

    missing_cols = required_cols - set(labs.columns)
    if missing_cols:
        raise ValueError(f"labs.csv is missing columns: {missing_cols}")

    labs["patient_id"] = labs["patient_id"].astype(str)
    labs["lab_date"] = pd.to_datetime(labs["lab_date"], errors="coerce")

    # Use canonical lab name first because your CSV has it
    labs["lab_name"] = labs["canonical_lab_name"].apply(normalize_lab_name)

    # Convert lab values safely
    labs["lab_value"] = pd.to_numeric(labs["lab_value"], errors="coerce")

    # Sort before trend detection
    labs = labs.sort_values(["patient_id", "lab_name", "lab_date"])

    trend_results = (
        labs.groupby(["patient_id", "lab_name"])["lab_value"]
        .apply(lambda x: detect_trend(x, tolerance=0.08))
        .reset_index(name="predicted_trend")
    )

    output_path = DATA_DIR / "predicted_trends.csv"
    trend_results.to_csv(output_path, index=False)

    print(f"Saved: {output_path}")
    print(f"Rows: {len(trend_results)}")
    print(trend_results.head(20))

    return trend_results


if __name__ == "__main__":
    run_trend_agent()