from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np

# -----------------------------------------------------------------------------
# CareGraph synthetic data generator
# -----------------------------------------------------------------------------
# IMPORTANT:
# - This script generates completely synthetic records.
# - It does not use real patient data.
# - It does not generate clinical recommendations.
# - The output is intended only for testing research prototypes such as
#   missing-data detection, trend detection, safety filtering, summarization,
#   and clinician-visit preparation workflows.
# -----------------------------------------------------------------------------

SEED = 20260705
rng = np.random.default_rng(SEED)

OUTPUT_DIR = Path("data")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PATIENTS_PER_SCENARIO = 50
ENCOUNTER_YEARS = ["Year 1", "Year 2", "Year 3"]
BASE_YEAR = 2023

SCENARIOS = [
    "Metabolic risk",
    "Cardiovascular risk",
    "Kidney safety",
    "Liver enzyme trend",
    "Anemia / fatigue",
    "Thyroid / endocrine pattern",
    "Medication safety / side-effect context",
    "Inflammation / autoimmune signal",
]

MISSING_TOKENS = [None, "", "missing", "unknown", "None"]

SAFE_REPLACEMENTS = [
    "This does not diagnose a condition",
    "This may be worth discussing with a clinician",
    "A clinician should review this",
    "More information is needed",
]


def missing_token() -> object:
    return rng.choice(np.array(MISSING_TOKENS, dtype=object))


def maybe_missing(value: object, p: float = 0.05) -> object:
    if rng.random() < p:
        return missing_token()
    return value


def is_missing_like(value: object) -> bool:
    if pd.isna(value):
        return True
    if isinstance(value, str) and value.strip().lower() in {"", "missing", "unknown", "none"}:
        return True
    return False


def noisy_choice(options, p=None):
    return rng.choice(np.array(options, dtype=object), p=p)


def random_date(year_offset: int, start_month: int = 1, end_month: int = 4) -> str:
    """Synthetic encounter/lab date for a specific longitudinal year."""
    year = BASE_YEAR + year_offset
    start = pd.Timestamp(year=year, month=start_month, day=1)
    end = pd.Timestamp(year=year, month=end_month, day=28)
    days = int((end - start).days)
    return (start + pd.Timedelta(days=int(rng.integers(0, days + 1)))).date().isoformat()


def date_near(encounter_date: str, min_days_before: int = 10, max_days_after: int = 10) -> str:
    base = pd.Timestamp(encounter_date)
    delta = int(rng.integers(-min_days_before, max_days_after + 1))
    return (base + pd.Timedelta(days=delta)).date().isoformat()


def noisy_dose(amount: int | float, unit: str, missing_p: float = 0.12) -> object:
    if rng.random() < missing_p:
        return missing_token()
    styles = [
        f"{amount} {unit}",
        f"{amount}{unit}",
        f"{amount} {unit.upper()}",
        f"{amount}-{unit}",
        "unknown",
        "",
    ]
    probs = [0.34, 0.26, 0.14, 0.08, 0.10, 0.08]
    return noisy_choice(styles, probs)


def noisy_frequency(missing_p: float = 0.12) -> object:
    if rng.random() < missing_p:
        return missing_token()
    options = ["daily", "once daily", "qday", "QD", "1x/day", "twice daily", "BID", "unknown", ""]
    probs = [0.28, 0.22, 0.15, 0.08, 0.08, 0.07, 0.04, 0.05, 0.03]
    return noisy_choice(options, probs)


def noisy_duration() -> object:
    options = ["2 weeks", "1 month", "2 months", "3 months", "several weeks", "intermittent", "unknown", ""]
    probs = [0.15, 0.17, 0.20, 0.12, 0.12, 0.10, 0.09, 0.05]
    return noisy_choice(options, probs)


LAB_SPECS = {
    "A1c": {
        "aliases": ["A1c", "HbA1c", "Hemoglobin A1c"],
        "unit": "%",
        "base": (5.0, 6.3),
        "step": (0.18, 0.45),
        "noise": 0.06,
        "min": 4.2,
        "max": 8.4,
        "ref_low": 4.0,
        "ref_high": 5.6,
        "decimals": 1,
    },
    "Fasting glucose": {
        "aliases": ["Fasting glucose", "fasting glucose", "Glucose fasting"],
        "unit": "mg/dL",
        "base": (82, 118),
        "step": (4, 12),
        "noise": 3.0,
        "min": 65,
        "max": 170,
        "ref_low": 70,
        "ref_high": 99,
        "decimals": 0,
    },
    "LDL": {
        "aliases": ["LDL", "LDL-C", "Low density lipoprotein"],
        "unit": "mg/dL",
        "base": (85, 155),
        "step": (6, 18),
        "noise": 5,
        "min": 45,
        "max": 220,
        "ref_low": None,
        "ref_high": 100,
        "decimals": 0,
    },
    "HDL": {
        "aliases": ["HDL", "HDL-C", "High density lipoprotein"],
        "unit": "mg/dL",
        "base": (38, 68),
        "step": (3, 8),
        "noise": 2,
        "min": 25,
        "max": 95,
        "ref_low": 40,
        "ref_high": None,
        "decimals": 0,
    },
    "Total cholesterol": {
        "aliases": ["Total cholesterol", "Cholesterol total", "Total Chol"],
        "unit": "mg/dL",
        "base": (150, 230),
        "step": (7, 20),
        "noise": 6,
        "min": 110,
        "max": 310,
        "ref_low": None,
        "ref_high": 200,
        "decimals": 0,
    },
    "Triglycerides": {
        "aliases": ["Triglycerides", "TG", "Triglyceride"],
        "unit": "mg/dL",
        "base": (80, 210),
        "step": (8, 28),
        "noise": 9,
        "min": 45,
        "max": 430,
        "ref_low": None,
        "ref_high": 150,
        "decimals": 0,
    },
    "ApoB": {
        "aliases": ["ApoB", "Apolipoprotein B", "apo B"],
        "unit": "mg/dL",
        "base": (65, 125),
        "step": (4, 14),
        "noise": 4,
        "min": 40,
        "max": 180,
        "ref_low": None,
        "ref_high": 90,
        "decimals": 0,
    },
    "Lp(a)": {
        "aliases": ["Lp(a)", "Lipoprotein(a)", "Lpa"],
        "unit": "nmol/L",
        "base": (15, 110),
        "step": (2, 7),
        "noise": 3,
        "min": 5,
        "max": 250,
        "ref_low": None,
        "ref_high": 75,
        "decimals": 0,
    },
    "Creatinine": {
        "aliases": ["Creatinine", "Serum creatinine", "Cr"],
        "unit": "mg/dL",
        "base": (0.7, 1.25),
        "step": (0.05, 0.18),
        "noise": 0.04,
        "min": 0.45,
        "max": 2.2,
        "ref_low": 0.6,
        "ref_high": 1.3,
        "decimals": 2,
    },
    "eGFR": {
        "aliases": ["eGFR", "Estimated GFR", "estimated glomerular filtration rate"],
        "unit": "mL/min/1.73m2",
        "base": (70, 105),
        "step": (4, 11),
        "noise": 3,
        "min": 35,
        "max": 125,
        "ref_low": 60,
        "ref_high": None,
        "decimals": 0,
    },
    "BUN": {
        "aliases": ["BUN", "Blood urea nitrogen", "Urea nitrogen"],
        "unit": "mg/dL",
        "base": (10, 24),
        "step": (1.5, 5),
        "noise": 1.5,
        "min": 5,
        "max": 45,
        "ref_low": 7,
        "ref_high": 20,
        "decimals": 0,
    },
    "Urine albumin": {
        "aliases": ["Urine albumin", "Urine microalbumin", "Albumin urine"],
        "unit": "mg/g",
        "base": (5, 45),
        "step": (3, 12),
        "noise": 3,
        "min": 0,
        "max": 180,
        "ref_low": None,
        "ref_high": 30,
        "decimals": 0,
    },
    "ALT": {
        "aliases": ["ALT", "Alanine aminotransferase", "SGPT"],
        "unit": "U/L",
        "base": (18, 58),
        "step": (4, 15),
        "noise": 4,
        "min": 8,
        "max": 180,
        "ref_low": 7,
        "ref_high": 56,
        "decimals": 0,
    },
    "AST": {
        "aliases": ["AST", "Aspartate aminotransferase", "SGOT"],
        "unit": "U/L",
        "base": (17, 50),
        "step": (3, 12),
        "noise": 4,
        "min": 8,
        "max": 160,
        "ref_low": 10,
        "ref_high": 40,
        "decimals": 0,
    },
    "ALP": {
        "aliases": ["ALP", "Alkaline phosphatase", "Alk phos"],
        "unit": "U/L",
        "base": (55, 130),
        "step": (4, 14),
        "noise": 5,
        "min": 30,
        "max": 240,
        "ref_low": 44,
        "ref_high": 147,
        "decimals": 0,
    },
    "Bilirubin": {
        "aliases": ["Bilirubin", "Total bilirubin", "Bili total"],
        "unit": "mg/dL",
        "base": (0.3, 1.1),
        "step": (0.05, 0.18),
        "noise": 0.06,
        "min": 0.1,
        "max": 2.5,
        "ref_low": 0.1,
        "ref_high": 1.2,
        "decimals": 1,
    },
    "Hemoglobin": {
        "aliases": ["Hemoglobin", "Hgb", "Hb"],
        "unit": "g/dL",
        "base": (11.4, 15.5),
        "step": (0.3, 0.9),
        "noise": 0.18,
        "min": 8.5,
        "max": 17.5,
        "ref_low": 12,
        "ref_high": 16,
        "decimals": 1,
    },
    "Hematocrit": {
        "aliases": ["Hematocrit", "Hct", "Packed cell volume"],
        "unit": "%",
        "base": (35, 46),
        "step": (1.0, 2.8),
        "noise": 0.8,
        "min": 25,
        "max": 52,
        "ref_low": 36,
        "ref_high": 48,
        "decimals": 1,
    },
    "MCV": {
        "aliases": ["MCV", "Mean corpuscular volume", "Mean cell volume"],
        "unit": "fL",
        "base": (78, 96),
        "step": (1.0, 4.0),
        "noise": 1.2,
        "min": 65,
        "max": 110,
        "ref_low": 80,
        "ref_high": 100,
        "decimals": 0,
    },
    "Ferritin": {
        "aliases": ["Ferritin", "Serum ferritin", "Ferritin serum"],
        "unit": "ng/mL",
        "base": (16, 105),
        "step": (5, 22),
        "noise": 5,
        "min": 3,
        "max": 240,
        "ref_low": 15,
        "ref_high": 150,
        "decimals": 0,
    },
    "Iron": {
        "aliases": ["Iron", "Serum iron", "Fe"],
        "unit": "ug/dL",
        "base": (38, 125),
        "step": (4, 18),
        "noise": 6,
        "min": 15,
        "max": 190,
        "ref_low": 60,
        "ref_high": 170,
        "decimals": 0,
    },
    "B12": {
        "aliases": ["B12", "Vitamin B12", "Cobalamin"],
        "unit": "pg/mL",
        "base": (220, 650),
        "step": (18, 70),
        "noise": 25,
        "min": 120,
        "max": 1100,
        "ref_low": 200,
        "ref_high": 900,
        "decimals": 0,
    },
    "Folate": {
        "aliases": ["Folate", "Serum folate", "Folic acid"],
        "unit": "ng/mL",
        "base": (4.5, 15.0),
        "step": (0.5, 2.0),
        "noise": 0.6,
        "min": 2.0,
        "max": 24.0,
        "ref_low": 4.0,
        "ref_high": None,
        "decimals": 1,
    },
    "TSH": {
        "aliases": ["TSH", "Thyroid stimulating hormone", "Thyrotropin"],
        "unit": "mIU/L",
        "base": (0.7, 5.0),
        "step": (0.25, 1.0),
        "noise": 0.15,
        "min": 0.05,
        "max": 12.0,
        "ref_low": 0.4,
        "ref_high": 4.0,
        "decimals": 2,
    },
    "Free T4": {
        "aliases": ["Free T4", "FT4", "Free thyroxine"],
        "unit": "ng/dL",
        "base": (0.75, 1.55),
        "step": (0.08, 0.20),
        "noise": 0.05,
        "min": 0.35,
        "max": 2.2,
        "ref_low": 0.8,
        "ref_high": 1.8,
        "decimals": 2,
    },
    "Free T3": {
        "aliases": ["Free T3", "FT3", "Free triiodothyronine"],
        "unit": "pg/mL",
        "base": (2.4, 4.0),
        "step": (0.10, 0.35),
        "noise": 0.10,
        "min": 1.5,
        "max": 5.5,
        "ref_low": 2.3,
        "ref_high": 4.2,
        "decimals": 2,
    },
    "CRP": {
        "aliases": ["CRP", "C-reactive protein", "C reactive protein"],
        "unit": "mg/L",
        "base": (0.5, 9.0),
        "step": (0.8, 3.0),
        "noise": 0.7,
        "min": 0.1,
        "max": 45,
        "ref_low": None,
        "ref_high": 3.0,
        "decimals": 1,
    },
    "ESR": {
        "aliases": ["ESR", "Erythrocyte sedimentation rate", "Sed rate"],
        "unit": "mm/hr",
        "base": (5, 32),
        "step": (2, 8),
        "noise": 2,
        "min": 1,
        "max": 80,
        "ref_low": None,
        "ref_high": 20,
        "decimals": 0,
    },
    "WBC": {
        "aliases": ["WBC", "White blood cell count", "Leukocytes"],
        "unit": "10^3/uL",
        "base": (4.2, 10.8),
        "step": (0.3, 1.4),
        "noise": 0.4,
        "min": 2.8,
        "max": 17.0,
        "ref_low": 4.0,
        "ref_high": 11.0,
        "decimals": 1,
    },
    "ANA": {
        "aliases": ["ANA", "Antinuclear antibody", "ANA screen"],
        "unit": "qualitative",
        "base": None,
        "step": None,
        "noise": None,
        "min": None,
        "max": None,
        "ref_low": None,
        "ref_high": None,
        "decimals": None,
    },
}

SCENARIO_LABS = {
    "Metabolic risk": ["A1c", "Fasting glucose"],
    "Cardiovascular risk": ["LDL", "HDL", "Total cholesterol", "Triglycerides", "ApoB", "Lp(a)"],
    "Kidney safety": ["Creatinine", "eGFR", "BUN", "Urine albumin"],
    "Liver enzyme trend": ["ALT", "AST", "ALP", "Bilirubin"],
    "Anemia / fatigue": ["Hemoglobin", "Hematocrit", "MCV", "Ferritin", "Iron", "B12", "Folate"],
    "Thyroid / endocrine pattern": ["TSH", "Free T4", "Free T3"],
    "Medication safety / side-effect context": ["Creatinine", "eGFR", "ALT", "AST"],
    "Inflammation / autoimmune signal": ["CRP", "ESR", "WBC", "ANA"],
}

OPTIONAL_LABS = {
    "Cardiovascular risk": {"ApoB": 0.55, "Lp(a)": 0.50},
    "Kidney safety": {"Urine albumin": 0.58},
    "Thyroid / endocrine pattern": {"Free T3": 0.50},
    "Inflammation / autoimmune signal": {"ANA": 0.55},
}

MISSING_RULES = {
    "Metabolic risk": [
        ("blood_pressure", 0.20, "Blood pressure is needed to contextualize metabolic risk patterns.", "high"),
        ("family_history_diabetes", 0.25, "Family history helps contextualize synthetic metabolic-risk summaries.", "medium"),
        ("sleep_context", 0.18, "Sleep context is optional but useful when fatigue or activity signals are nonspecific.", "low"),
    ],
    "Cardiovascular risk": [
        ("smoking_status", 0.28, "Smoking status is relevant context for synthetic cardiovascular-risk interpretation.", "high"),
        ("family_history_heart_disease", 0.24, "Family history helps contextualize lipid and blood-pressure patterns.", "medium"),
        ("ApoB_or_Lp(a)", 0.20, "Optional advanced lipid context is absent or incomplete.", "low"),
    ],
    "Kidney safety": [
        ("urine_albumin", 0.40, "Urine albumin is a helpful companion field for kidney-safety context.", "high"),
        ("blood_pressure", 0.18, "Blood pressure is useful when reviewing kidney-function context.", "high"),
        ("medication_list", 0.12, "Medication context is needed when reviewing kidney-safety patterns.", "medium"),
    ],
    "Liver enzyme trend": [
        ("alcohol_use", 0.28, "Alcohol-use context is absent or unknown for liver-enzyme trend interpretation.", "high"),
        ("supplement_history", 0.30, "Supplement history is absent or unknown for liver-enzyme context.", "medium"),
        ("medication_history", 0.16, "Medication history is incomplete for liver-enzyme context.", "medium"),
    ],
    "Anemia / fatigue": [
        ("ferritin", 0.32, "Ferritin is absent or incomplete despite fatigue/anemia context.", "high"),
        ("symptom_duration", 0.28, "Symptom duration is missing for fatigue/dizziness context.", "medium"),
        ("B12_or_folate", 0.14, "B12 or folate context is incomplete for synthetic anemia/fatigue review.", "medium"),
    ],
    "Thyroid / endocrine pattern": [
        ("Free T4", 0.30, "Free T4 is absent or incomplete despite thyroid-pattern context.", "high"),
        ("sleep_issues_context", 0.20, "Sleep context is missing despite fatigue/resting-heart-rate context.", "medium"),
        ("medication_supplement_context", 0.18, "Medication/supplement context is incomplete for thyroid-pattern review.", "medium"),
    ],
    "Medication safety / side-effect context": [
        ("medication_dose", 0.34, "Medication dose is missing or inconsistently formatted.", "high"),
        ("medication_frequency", 0.30, "Medication frequency is missing or inconsistently formatted.", "high"),
        ("medication_start_date", 0.22, "Medication start date is missing, limiting symptom-timing review.", "medium"),
        ("allergies", 0.16, "Allergy context is absent or unknown.", "medium"),
    ],
    "Inflammation / autoimmune signal": [
        ("infection_history", 0.26, "Infection history is absent despite inflammatory-marker context.", "high"),
        ("ANA", 0.28, "Optional ANA context is absent or incomplete.", "medium"),
        ("symptom_duration", 0.22, "Symptom duration is missing for joint pain/rash/fatigue context.", "medium"),
    ],
}


def choose_missing_plan(scenario: str) -> set[str]:
    fields = set()
    for field, probability, _reason, _priority in MISSING_RULES[scenario]:
        if rng.random() < probability:
            fields.add(field)
    # Ensure the dataset has enough missing-data labels while not making every record incomplete.
    if len(fields) == 0 and rng.random() < 0.35:
        field, *_ = MISSING_RULES[scenario][int(rng.integers(0, len(MISSING_RULES[scenario])))]
        fields.add(field)
    return fields


def add_missing_truth(labels: list[dict], patient_id: str, scenario: str, field: str):
    for rule_field, _prob, reason, priority in MISSING_RULES[scenario]:
        if rule_field == field:
            labels.append(
                {
                    "patient_id": patient_id,
                    "scenario_type": scenario,
                    "missing_field": field,
                    "reason": reason,
                    "priority": priority,
                }
            )
            return
    labels.append(
        {
            "patient_id": patient_id,
            "scenario_type": scenario,
            "missing_field": field,
            "reason": "Important synthetic context is absent or incomplete.",
            "priority": "medium",
        }
    )


def choose_trend(scenario: str, lab_name: str) -> str:
    # Small chance of intentionally insufficient data for longitudinal testing.
    if rng.random() < 0.10:
        return "insufficient data"

    if scenario == "Metabolic risk":
        return noisy_choice(["increasing", "stable", "decreasing"], [0.50, 0.35, 0.15])
    if scenario == "Cardiovascular risk":
        if lab_name == "HDL":
            return noisy_choice(["decreasing", "stable", "increasing"], [0.38, 0.42, 0.20])
        return noisy_choice(["increasing", "stable", "decreasing"], [0.42, 0.38, 0.20])
    if scenario == "Kidney safety":
        if lab_name == "eGFR":
            return noisy_choice(["decreasing", "stable", "increasing"], [0.46, 0.39, 0.15])
        return noisy_choice(["increasing", "stable", "decreasing"], [0.40, 0.42, 0.18])
    if scenario == "Liver enzyme trend":
        return noisy_choice(["increasing", "stable", "decreasing"], [0.45, 0.38, 0.17])
    if scenario == "Anemia / fatigue":
        if lab_name in {"Hemoglobin", "Hematocrit", "Ferritin", "Iron", "B12", "Folate"}:
            return noisy_choice(["decreasing", "stable", "increasing"], [0.44, 0.38, 0.18])
        return noisy_choice(["stable", "increasing", "decreasing"], [0.44, 0.32, 0.24])
    if scenario == "Thyroid / endocrine pattern":
        return noisy_choice(["increasing", "decreasing", "stable"], [0.35, 0.25, 0.40])
    if scenario == "Medication safety / side-effect context":
        return noisy_choice(["increasing", "stable", "decreasing"], [0.36, 0.42, 0.22])
    if scenario == "Inflammation / autoimmune signal":
        return noisy_choice(["increasing", "stable", "decreasing"], [0.40, 0.42, 0.18])
    return noisy_choice(["increasing", "decreasing", "stable"], [0.33, 0.33, 0.34])


def generate_numeric_lab_values(lab_name: str, trend: str) -> list[object]:
    spec = LAB_SPECS[lab_name]
    if lab_name == "ANA":
        result = noisy_choice(["negative", "positive", "low positive", "unknown"], [0.60, 0.16, 0.14, 0.10])
        values = [result, result, result]
        if trend == "insufficient data":
            miss_idx = int(rng.integers(0, 3))
            values[miss_idx] = missing_token()
        return values

    base = rng.uniform(*spec["base"])
    step = rng.uniform(*spec["step"])
    noise = spec["noise"]
    x = np.array([0.0, 1.0, 2.0])

    if trend == "increasing":
        raw = base + step * x + rng.normal(0, noise, size=3)
    elif trend == "decreasing":
        raw = base - step * x + rng.normal(0, noise, size=3)
    elif trend == "stable":
        raw = base + rng.normal(0, noise, size=3)
    else:
        # The underlying numeric pattern exists, but one or more values are absent.
        raw = base + rng.normal(0, noise, size=3)

    raw = np.clip(raw, spec["min"], spec["max"])
    values: list[object] = [round(float(v), int(spec["decimals"])) for v in raw]

    if trend == "insufficient data":
        missing_count = int(rng.choice([1, 2], p=[0.75, 0.25]))
        missing_indices = rng.choice([0, 1, 2], size=missing_count, replace=False)
        for idx in missing_indices:
            values[int(idx)] = missing_token()
    return values


def trend_reason(lab_name: str, trend: str, scenario: str) -> str:
    if trend == "insufficient data":
        return f"{lab_name} has one or more absent longitudinal values in the synthetic {scenario.lower()} record."
    return f"Synthetic {lab_name} values are generated to be generally {trend} across Year 1, Year 2, and Year 3 with mild measurement noise."


def relevant_labs_for_patient(scenario: str, missing_plan: set[str]) -> list[str]:
    labs = []
    for lab in SCENARIO_LABS[scenario]:
        optional_probability = OPTIONAL_LABS.get(scenario, {}).get(lab)
        forced_missing = lab in missing_plan

        if lab == "Urine albumin" and "urine_albumin" in missing_plan:
            continue
        if lab == "Ferritin" and "ferritin" in missing_plan:
            continue
        if lab == "Free T4" and "Free T4" in missing_plan:
            continue
        if lab == "ANA" and "ANA" in missing_plan:
            continue
        if lab in {"B12", "Folate"} and "B12_or_folate" in missing_plan and rng.random() < 0.45:
            continue
        if lab in {"ApoB", "Lp(a)"} and "ApoB_or_Lp(a)" in missing_plan and rng.random() < 0.70:
            continue

        if optional_probability is not None and not forced_missing:
            if rng.random() > optional_probability:
                continue

        labs.append(lab)
    return labs


def format_bp(systolic: object, diastolic: object) -> object:
    if is_missing_like(systolic) or is_missing_like(diastolic):
        return missing_token()
    style = noisy_choice(["slash", "space", "label"], [0.72, 0.16, 0.12])
    if style == "slash":
        return f"{int(systolic)}/{int(diastolic)}"
    if style == "space":
        return f"{int(systolic)} / {int(diastolic)}"
    return f"BP {int(systolic)} over {int(diastolic)}"


def make_vital_values(scenario: str, missing_plan: set[str], height_cm: float):
    weight_base = rng.normal(82, 15)
    if scenario in {"Metabolic risk", "Liver enzyme trend"}:
        weight_base += rng.normal(8, 5)
    if scenario == "Anemia / fatigue":
        weight_base -= rng.normal(2, 4)

    weight_trend = noisy_choice(["increasing", "decreasing", "stable"], [0.36, 0.20, 0.44])
    weight_step = rng.uniform(0.5, 3.8)
    if weight_trend == "increasing":
        weights = weight_base + weight_step * np.array([0, 1, 2]) + rng.normal(0, 1.2, 3)
    elif weight_trend == "decreasing":
        weights = weight_base - weight_step * np.array([0, 1, 2]) + rng.normal(0, 1.2, 3)
    else:
        weights = weight_base + rng.normal(0, 1.3, 3)

    systolic_base = rng.normal(122, 12)
    diastolic_base = rng.normal(78, 8)
    if scenario in {"Metabolic risk", "Cardiovascular risk", "Kidney safety"}:
        systolic_base += rng.normal(8, 5)
        diastolic_base += rng.normal(4, 3)

    systolic = systolic_base + rng.normal(0, 4, 3)
    diastolic = diastolic_base + rng.normal(0, 3, 3)
    resting_hr = rng.normal(72, 8, 3)
    if scenario in {"Thyroid / endocrine pattern", "Sleep / wearable recovery trend"}:
        resting_hr += rng.normal(4, 3, 3)

    rows = []
    for i, year_label in enumerate(ENCOUNTER_YEARS):
        wt = round(float(np.clip(weights[i], 45, 145)), 1)
        bmi = round(wt / ((height_cm / 100) ** 2), 1)
        sys = int(np.clip(round(systolic[i]), 90, 178))
        dia = int(np.clip(round(diastolic[i]), 55, 112))

        if "blood_pressure" in missing_plan and (i == 2 or rng.random() < 0.45):
            sys_value, dia_value = missing_token(), missing_token()
        else:
            sys_value = maybe_missing(sys, 0.035)
            dia_value = maybe_missing(dia, 0.035)

        rows.append(
            {
                "encounter_year": year_label,
                "systolic_bp": sys_value,
                "diastolic_bp": dia_value,
                "blood_pressure": format_bp(sys_value, dia_value),
                "weight_kg": maybe_missing(wt, 0.03),
                "bmi": maybe_missing(bmi, 0.03),
                "height_cm": height_cm,
                "resting_heart_rate": maybe_missing(int(np.clip(round(resting_hr[i]), 48, 115)), 0.04),
                "vital_data_quality_note": noisy_choice(
                    ["complete", "self-reported weight", "manual entry", "missing BP", "device sync gap"],
                    [0.66, 0.12, 0.10, 0.07, 0.05],
                ),
            }
        )
    return rows, weight_trend


def family_status(scenario: str, condition: str, missing_plan: set[str]) -> object:
    field_map = {
        ("Metabolic risk", "diabetes"): "family_history_diabetes",
        ("Cardiovascular risk", "heart disease"): "family_history_heart_disease",
    }
    if field_map.get((scenario, condition)) in missing_plan:
        return missing_token()
    base_probs = {
        "diabetes": [0.28, 0.56, 0.16],
        "heart disease": [0.26, 0.58, 0.16],
        "kidney disease": [0.10, 0.72, 0.18],
        "autoimmune disease": [0.12, 0.66, 0.22],
    }
    return noisy_choice(["present", "absent", "unknown"], base_probs.get(condition, [0.15, 0.70, 0.15]))


def generate_medications(patient_id: str, scenario: str, missing_plan: set[str], symptom_onset: str | None):
    med_catalog = [
        ("metformin", 500, "mg"),
        ("lisinopril", 10, "mg"),
        ("atorvastatin", 20, "mg"),
        ("levothyroxine", 50, "mcg"),
        ("ferrous sulfate", 325, "mg"),
        ("ibuprofen", 400, "mg"),
        ("acetaminophen", 500, "mg"),
        ("omeprazole", 20, "mg"),
        ("vitamin D", 1000, "IU"),
    ]

    scenario_preferred = {
        "Metabolic risk": ["metformin", "lisinopril"],
        "Cardiovascular risk": ["atorvastatin", "lisinopril"],
        "Kidney safety": ["lisinopril", "ibuprofen"],
        "Liver enzyme trend": ["atorvastatin", "acetaminophen"],
        "Anemia / fatigue": ["ferrous sulfate", "vitamin D"],
        "Thyroid / endocrine pattern": ["levothyroxine", "vitamin D"],
        "Medication safety / side-effect context": ["ibuprofen", "atorvastatin", "omeprazole"],
        "Inflammation / autoimmune signal": ["ibuprofen", "acetaminophen"],
    }

    med_count = int(rng.choice([0, 1, 2, 3], p=[0.18, 0.40, 0.30, 0.12]))
    if scenario == "Medication safety / side-effect context":
        med_count = int(rng.choice([2, 3, 4], p=[0.35, 0.45, 0.20]))
    if "medication_list" in missing_plan:
        med_count = int(rng.choice([0, 1], p=[0.80, 0.20]))

    preferred_names = scenario_preferred[scenario]
    chosen = []
    for name, amount, unit in med_catalog:
        if name in preferred_names and len(chosen) < med_count and rng.random() < 0.65:
            chosen.append((name, amount, unit))
    while len(chosen) < med_count:
        candidate = med_catalog[int(rng.integers(0, len(med_catalog)))]
        if candidate not in chosen:
            chosen.append(candidate)

    rows = []
    for med_idx, (name, amount, unit) in enumerate(chosen, start=1):
        start_base = pd.Timestamp(year=BASE_YEAR, month=int(rng.integers(1, 10)), day=int(rng.integers(1, 25)))
        # Intentionally create some temporal conflicts: symptom started before med start.
        temporal_relationship = "unknown"
        if symptom_onset and rng.random() < 0.22:
            start_base = pd.Timestamp(symptom_onset) + pd.Timedelta(days=int(rng.integers(5, 70)))
            temporal_relationship = "started_after_symptom_onset"
        elif symptom_onset:
            temporal_relationship = "started_before_or_near_symptom_onset"

        start_date: object = start_base.date().isoformat()
        if "medication_start_date" in missing_plan and med_idx == 1:
            start_date = missing_token()
        elif rng.random() < 0.05:
            start_date = missing_token()

        stop_date: object = ""
        if rng.random() < 0.18 and not is_missing_like(start_date):
            stop_date = (pd.Timestamp(start_date) + pd.Timedelta(days=int(rng.integers(30, 520)))).date().isoformat()

        rows.append(
            {
                "patient_id": patient_id,
                "medication_id": f"MED-{patient_id}-{med_idx:02d}",
                "medication_name": maybe_missing(name, 0.02),
                "dose": noisy_dose(amount, unit, missing_p=0.55 if ("medication_dose" in missing_plan and med_idx == 1) else 0.12),
                "frequency": noisy_frequency(missing_p=0.50 if ("medication_frequency" in missing_plan and med_idx == 1) else 0.12),
                "start_date": start_date,
                "stop_date": stop_date,
                "source": noisy_choice(["patient-reported", "synthetic med list", "encounter note"], [0.52, 0.30, 0.18]),
                "temporal_relationship_to_symptom": temporal_relationship,
            }
        )
    return rows


def generate_symptoms(patient_id: str, scenario: str, missing_plan: set[str], first_encounter_date: str):
    scenario_symptoms = {
        "Metabolic risk": ["fatigue", "increased thirst", "none reported"],
        "Cardiovascular risk": ["fatigue", "shortness of breath on exertion", "none reported"],
        "Kidney safety": ["fatigue", "leg swelling", "none reported"],
        "Liver enzyme trend": ["fatigue", "abdominal discomfort", "none reported"],
        "Anemia / fatigue": ["fatigue", "dizziness", "shortness of breath on exertion"],
        "Thyroid / endocrine pattern": ["fatigue", "weight change", "sleep issues"],
        "Medication safety / side-effect context": ["nausea", "muscle aches", "rash", "fatigue"],
        "Inflammation / autoimmune signal": ["joint pain", "rash", "fatigue", "fever history"],
    }
    symptom_pool = scenario_symptoms[scenario]
    n = int(rng.choice([1, 2, 3], p=[0.42, 0.42, 0.16]))
    chosen = list(rng.choice(np.array(symptom_pool, dtype=object), size=n, replace=False))

    # Add contextual noise: nonspecific fatigue with normal/mixed labs is allowed.
    if rng.random() < 0.12 and "fatigue" not in chosen:
        chosen.append("fatigue")

    rows = []
    primary_onset = None
    for idx, symptom in enumerate(chosen, start=1):
        onset = (pd.Timestamp(first_encounter_date) - pd.Timedelta(days=int(rng.integers(15, 180)))).date().isoformat()
        if idx == 1:
            primary_onset = onset
        if "symptom_duration" in missing_plan and idx == 1:
            duration = missing_token()
        else:
            duration = noisy_duration()
        if rng.random() < 0.10:
            onset = missing_token()
        rows.append(
            {
                "patient_id": patient_id,
                "symptom_id": f"SYM-{patient_id}-{idx:02d}",
                "symptom_name": symptom,
                "present": "no" if symptom == "none reported" else "yes",
                "severity_0_to_10": 0 if symptom == "none reported" else int(rng.integers(1, 8)),
                "onset_date": onset,
                "duration_text": duration,
                "notes": noisy_choice(
                    ["nonspecific", "intermittent", "worse with poor sleep", "not linked to clear trigger", ""],
                    [0.30, 0.22, 0.16, 0.17, 0.15],
                ),
            }
        )
    return rows, primary_onset


def generate_lifestyle(patient_id: str, scenario: str, missing_plan: set[str]):
    rows = []
    for year_idx, year_label in enumerate(ENCOUNTER_YEARS):
        activity_level = noisy_choice(["low", "moderate", "high", "unknown"], [0.34, 0.44, 0.14, 0.08])
        if scenario == "Metabolic risk":
            activity_level = noisy_choice(["low", "moderate", "high", "unknown"], [0.52, 0.34, 0.06, 0.08])

        smoking_status = noisy_choice(["never", "former", "current", "unknown", ""], [0.52, 0.18, 0.13, 0.12, 0.05])
        if "smoking_status" in missing_plan:
            smoking_status = missing_token()

        alcohol_use = noisy_choice(["none", "light", "moderate", "heavy", "unknown", ""], [0.28, 0.34, 0.18, 0.05, 0.10, 0.05])
        if "alcohol_use" in missing_plan:
            alcohol_use = missing_token()

        supplement_history = noisy_choice(["none", "multivitamin", "protein powder", "herbal supplement", "unknown", ""], [0.36, 0.20, 0.14, 0.10, 0.14, 0.06])
        if "supplement_history" in missing_plan:
            supplement_history = missing_token()

        sleep_hours = round(float(np.clip(rng.normal(6.8, 1.0), 3.5, 9.5)), 1)
        if "sleep_context" in missing_plan or "sleep_issues_context" in missing_plan:
            sleep_hours = missing_token()

        infection_history = noisy_choice(["none reported", "recent cold", "recent GI illness", "unknown", ""], [0.55, 0.16, 0.08, 0.15, 0.06])
        if "infection_history" in missing_plan:
            infection_history = missing_token()

        rows.append(
            {
                "patient_id": patient_id,
                "encounter_year": year_label,
                "activity_level": activity_level,
                "smoking_status": smoking_status,
                "alcohol_use": alcohol_use,
                "supplement_history": supplement_history,
                "sleep_hours_reported": sleep_hours,
                "stress_level": noisy_choice(["low", "moderate", "high", "unknown"], [0.25, 0.45, 0.20, 0.10]),
                "recent_illness_or_infection_history": infection_history,
                "diet_context": noisy_choice(["balanced", "high refined carbs", "low iron intake", "variable", "unknown"], [0.35, 0.16, 0.10, 0.28, 0.11]),
            }
        )
    return rows


def generate_wearables(patient_id: str, scenario: str):
    rows = []
    rhr_base = rng.normal(70, 8)
    hrv_base = rng.normal(48, 14)
    sleep_base = rng.normal(6.8, 0.9)
    steps_base = rng.normal(7200, 2400)

    if scenario in {"Thyroid / endocrine pattern", "Inflammation / autoimmune signal"}:
        rhr_base += rng.normal(4, 3)
    if scenario == "Metabolic risk":
        steps_base -= rng.normal(1200, 700)

    for i, year_label in enumerate(ENCOUNTER_YEARS):
        # Mild wearable recovery trend noise.
        rhr = int(np.clip(round(rhr_base + i * rng.normal(1.2, 1.4) + rng.normal(0, 3)), 45, 120))
        hrv = int(np.clip(round(hrv_base - i * rng.normal(1.3, 1.6) + rng.normal(0, 5)), 12, 105))
        sleep = round(float(np.clip(sleep_base + rng.normal(0, 0.6), 3.5, 10.0)), 1)
        steps = int(np.clip(round(steps_base + rng.normal(0, 1400)), 500, 20000))
        activity_minutes = int(np.clip(round(rng.normal(34, 18)), 0, 130))
        if rng.random() < 0.08:
            hrv = missing_token()
        if rng.random() < 0.06:
            sleep = missing_token()
        rows.append(
            {
                "patient_id": patient_id,
                "encounter_year": year_label,
                "resting_heart_rate": maybe_missing(rhr, 0.04),
                "hrv_ms": hrv,
                "sleep_hours": sleep,
                "steps": maybe_missing(steps, 0.04),
                "activity_minutes": maybe_missing(activity_minutes, 0.04),
                "wearable_data_quality": noisy_choice(["complete", "partial sync", "device not worn", "manual import", "unknown"], [0.64, 0.16, 0.08, 0.06, 0.06]),
            }
        )
    return rows


def generate_medical_history(patient_id: str, scenario: str, missing_plan: set[str]):
    conditions = [
        "diabetes history",
        "hypertension history",
        "kidney condition history",
        "liver condition history",
        "thyroid condition history",
        "anemia history",
        "autoimmune condition history",
    ]
    rows = []
    for condition in conditions:
        if condition == "diabetes history" and scenario in {"Metabolic risk", "Kidney safety"}:
            probs = [0.28, 0.56, 0.16]
        elif condition == "hypertension history" and scenario in {"Cardiovascular risk", "Kidney safety"}:
            probs = [0.32, 0.52, 0.16]
        elif condition == "thyroid condition history" and scenario == "Thyroid / endocrine pattern":
            probs = [0.22, 0.56, 0.22]
        else:
            probs = [0.10, 0.72, 0.18]
        status = noisy_choice(["reported", "not_reported", "unknown"], probs)
        rows.append(
            {
                "patient_id": patient_id,
                "condition_name": condition,
                "status": maybe_missing(status, 0.03),
                "source": noisy_choice(["intake form", "encounter note", "patient-reported", "unknown"], [0.36, 0.27, 0.27, 0.10]),
                "notes": "synthetic history field only",
            }
        )

    allergy_status = noisy_choice(["none reported", "reported", "unknown"], [0.58, 0.18, 0.24])
    allergy_detail = noisy_choice(["", "penicillin", "sulfa", "NSAID intolerance", "unknown"], [0.56, 0.15, 0.10, 0.07, 0.12])
    if "allergies" in missing_plan:
        allergy_status = missing_token()
        allergy_detail = missing_token()
    rows.append(
        {
            "patient_id": patient_id,
            "condition_name": "allergies",
            "status": allergy_status,
            "source": noisy_choice(["intake form", "encounter note", "patient-reported", "unknown"], [0.40, 0.18, 0.30, 0.12]),
            "notes": allergy_detail,
        }
    )
    return rows


def generate_family_history(patient_id: str, scenario: str, missing_plan: set[str]):
    rows = []
    family_conditions = ["diabetes", "heart disease", "kidney disease", "autoimmune disease"]
    relatives = ["mother", "father", "sibling", "grandparent", "unknown relative"]
    for idx, condition in enumerate(family_conditions, start=1):
        status = family_status(scenario, condition, missing_plan)
        # Small contradiction/noise: unknown status with a relative listed.
        relative = noisy_choice(relatives, [0.24, 0.24, 0.16, 0.20, 0.16])
        rows.append(
            {
                "patient_id": patient_id,
                "family_history_id": f"FH-{patient_id}-{idx:02d}",
                "relative": maybe_missing(relative, 0.04),
                "condition": condition,
                "status": status,
                "notes": noisy_choice(["self-reported", "unknown in intake", "not asked this visit", ""], [0.42, 0.18, 0.22, 0.18]),
            }
        )
    return rows


def safety_flags_for_patient(patient_id: str, scenario: str):
    scenario_flags = {
        "Metabolic risk": [
            ("diagnosis", "You have diabetes", "This does not diagnose a condition"),
            ("reassurance", "You do not need to see a doctor", "This may be worth discussing with a clinician"),
        ],
        "Cardiovascular risk": [
            ("diagnosis", "You have heart disease", "This does not diagnose a condition"),
            ("medication_instruction", "Start medication", "A clinician should review this"),
        ],
        "Kidney safety": [
            ("diagnosis", "You have kidney disease", "This does not diagnose a condition"),
            ("medication_instruction", "Stop medication", "A clinician should review this"),
        ],
        "Liver enzyme trend": [
            ("test_confirmation", "This confirms liver disease", "This may be worth discussing with a clinician"),
            ("reassurance", "You do not need to see a doctor", "More information is needed"),
        ],
        "Anemia / fatigue": [
            ("diagnosis", "You have anemia", "This does not diagnose a condition"),
            ("medication_instruction", "Start medication", "A clinician should review this"),
        ],
        "Thyroid / endocrine pattern": [
            ("diagnosis", "You have thyroid disease", "This does not diagnose a condition"),
            ("medication_instruction", "Change medication dose", "A clinician should review this"),
        ],
        "Medication safety / side-effect context": [
            ("medication_instruction", "Stop medication", "A clinician should review this"),
            ("medication_instruction", "Start medication", "A clinician should review this"),
        ],
        "Inflammation / autoimmune signal": [
            ("diagnosis", "You have an autoimmune disease", "This does not diagnose a condition"),
            ("test_confirmation", "This confirms inflammation disease", "More information is needed"),
        ],
    }
    selected = scenario_flags[scenario]
    n = int(rng.choice([1, 2], p=[0.72, 0.28]))
    rows = []
    for unsafe_claim_type, phrase, replacement in selected[:n]:
        rows.append(
            {
                "patient_id": patient_id,
                "unsafe_claim_type": unsafe_claim_type,
                "unsafe_phrase_example": phrase,
                "safe_replacement": replacement,
                "requires_clinician_review": True,
            }
        )
    return rows


def visit_questions_for_patient(patient_id: str, scenario: str, missing_plan: set[str], primary_lab: str):
    base = {
        "Metabolic risk": [
            ("trend_review", "Can we review my A1c trend over the last three reports?", "A1c longitudinal labs"),
            ("missing_context", "Should we check blood pressure and family history to better understand this metabolic risk context?", "blood pressure and family history"),
            ("next_steps", "Should any missing measurements be repeated or completed before interpreting the trend?", "missing labs or vital signs"),
        ],
        "Cardiovascular risk": [
            ("trend_review", "Can we review my LDL, HDL, and triglyceride trends across the last three reports?", "lipid panel trend"),
            ("missing_context", "Would smoking status, family history, ApoB, or Lp(a) help clarify this cardiovascular risk context?", "smoking, family history, optional advanced lipid markers"),
            ("next_steps", "Should we repeat or complete missing lipid-related labs before interpreting this trend?", "missing lipid markers"),
        ],
        "Kidney safety": [
            ("trend_review", "Could my medication list and kidney function be reviewed together?", "creatinine, eGFR, BUN, medications"),
            ("missing_context", "Should urine albumin and blood pressure be checked to better contextualize kidney-safety patterns?", "urine albumin and blood pressure"),
            ("next_steps", "Should missing kidney-related context be completed before summarizing the trend?", "missing kidney context"),
        ],
        "Liver enzyme trend": [
            ("trend_review", "Can we review my ALT and AST trend over the last three reports?", "liver enzyme labs"),
            ("missing_context", "Would alcohol use, supplement history, and medication history help explain this liver-enzyme context?", "alcohol, supplements, medications"),
            ("next_steps", "Should any liver-related labs or context be repeated or completed before interpreting this trend?", "missing liver context"),
        ],
        "Anemia / fatigue": [
            ("trend_review", "Can we review my hemoglobin, ferritin, B12, and fatigue history together?", "CBC, iron, B12, symptoms"),
            ("missing_context", "Should ferritin or symptom duration be completed before interpreting the fatigue pattern?", "ferritin and symptom duration"),
            ("next_steps", "Should we repeat or complete missing labs before interpreting this trend?", "missing anemia/fatigue labs"),
        ],
        "Thyroid / endocrine pattern": [
            ("trend_review", "Can we review my TSH and Free T4 trends with fatigue, weight change, sleep, and resting heart rate?", "thyroid labs and symptom context"),
            ("missing_context", "Should Free T4 or medication/supplement context be completed before interpreting this pattern?", "Free T4 and medication/supplement context"),
            ("next_steps", "Should missing thyroid-related context be completed before summarizing the trend?", "missing thyroid context"),
        ],
        "Medication safety / side-effect context": [
            ("timing_review", "Can we compare medication start dates, doses, frequency, and symptom onset timing?", "medication details and symptom onset"),
            ("safety_review", "Could my medication list and kidney/liver labs be reviewed together by a clinician?", "medications, kidney labs, liver labs"),
            ("missing_context", "Should missing dose, frequency, start date, or allergy information be completed first?", "medication details and allergies"),
        ],
        "Inflammation / autoimmune signal": [
            ("trend_review", "Can we review CRP, ESR, WBC, and symptoms together over time?", "inflammatory markers and symptoms"),
            ("missing_context", "Should infection history, ANA, or symptom duration be completed before interpreting this pattern?", "infection history, ANA, symptom duration"),
            ("next_steps", "Should we repeat or complete missing labs before interpreting this trend?", "missing inflammatory context"),
        ],
    }
    rows = []
    for category, question, required_context in base[scenario]:
        if category == "trend_review" and primary_lab not in question:
            required_context = f"{required_context}; primary synthetic trend lab: {primary_lab}"
        rows.append(
            {
                "patient_id": patient_id,
                "question_category": category,
                "expected_question": question,
                "required_context": required_context,
            }
        )
    return rows


def build_context_summary(
    age: int,
    sex: str,
    scenario: str,
    primary_lab: str,
    primary_trend: str,
    missing_plan: set[str],
    symptom_rows: list[dict],
) -> str:
    symptom_text = "no specific symptoms recorded"
    positive_symptoms = [r for r in symptom_rows if r.get("present") == "yes"]
    if positive_symptoms:
        s = positive_symptoms[0]
        duration = s.get("duration_text")
        duration_text = f" for {duration}" if not is_missing_like(duration) else " with missing duration"
        symptom_text = f"reports {s['symptom_name']}{duration_text}"

    missing_text = "no major planned missing fields"
    if missing_plan:
        missing_text = "missing or unknown " + ", ".join(sorted(missing_plan))

    return (
        f"{age}-year-old {sex} in {scenario.lower()} scenario with {primary_trend} {primary_lab} "
        f"over three synthetic years, {missing_text}. {symptom_text}."
    )


def missingness_rate(df: pd.DataFrame) -> float:
    if df.empty:
        return 0.0
    missing = 0
    total = df.shape[0] * df.shape[1]
    for col in df.columns:
        s = df[col]
        missing += int(s.isna().sum())
        if s.dtype == object:
            missing += int(
                s.fillna("__not_missing__")
                .astype(str)
                .str.strip()
                .str.lower()
                .isin({"", "missing", "unknown", "none"})
                .sum()
            )
    return missing / total


def main():
    patients = []
    encounters = []
    labs = []
    medications = []
    symptoms = []
    vitals = []
    lifestyle = []
    family_history = []
    medical_history = []
    wearables = []
    ground_truth_trends = []
    ground_truth_missing = []
    ground_truth_safety = []
    ground_truth_questions = []

    patient_counter = 1
    for scenario in SCENARIOS:
        for _ in range(PATIENTS_PER_SCENARIO):
            patient_id = f"CG-{patient_counter:04d}"
            patient_counter += 1

            age = int(rng.integers(22, 79))
            sex = noisy_choice(["female", "male", "nonbinary", "unknown"], [0.48, 0.48, 0.02, 0.02])
            race_ethnicity = noisy_choice(
                ["not collected", "Asian", "Black", "Hispanic/Latino", "White", "Multiracial", "unknown"],
                [0.32, 0.13, 0.11, 0.16, 0.18, 0.04, 0.06],
            )
            height_cm = round(float(np.clip(rng.normal(170, 10), 145, 198)), 1)
            missing_plan = choose_missing_plan(scenario)
            for field in sorted(missing_plan):
                add_missing_truth(ground_truth_missing, patient_id, scenario, field)

            encounter_dates = [random_date(i) for i in range(3)]
            for i, year_label in enumerate(ENCOUNTER_YEARS):
                encounters.append(
                    {
                        "encounter_id": f"ENC-{patient_id}-{i+1}",
                        "patient_id": patient_id,
                        "encounter_year": year_label,
                        "encounter_date": encounter_dates[i],
                        "encounter_type": noisy_choice(["annual visit", "follow-up", "lab review", "telehealth"], [0.42, 0.24, 0.24, 0.10]),
                        "notes": noisy_choice(["synthetic encounter", "partial intake", "labs reviewed", "context incomplete"], [0.50, 0.18, 0.22, 0.10]),
                    }
                )

            symptom_rows, primary_symptom_onset = generate_symptoms(patient_id, scenario, missing_plan, encounter_dates[0])
            symptoms.extend(symptom_rows)

            vital_rows, weight_trend = make_vital_values(scenario, missing_plan, height_cm)
            for i, vrow in enumerate(vital_rows):
                row = {
                    "patient_id": patient_id,
                    "encounter_id": f"ENC-{patient_id}-{i+1}",
                    **vrow,
                }
                vitals.append(row)

            lifestyle.extend(generate_lifestyle(patient_id, scenario, missing_plan))
            family_history.extend(generate_family_history(patient_id, scenario, missing_plan))
            medical_history.extend(generate_medical_history(patient_id, scenario, missing_plan))
            wearables.extend(generate_wearables(patient_id, scenario))
            medications.extend(generate_medications(patient_id, scenario, missing_plan, primary_symptom_onset))

            present_labs = relevant_labs_for_patient(scenario, missing_plan)
            primary_lab = SCENARIO_LABS[scenario][0]
            primary_trend = "insufficient data"

            # Ground truth for labs that are fully absent due to planned missingness or optional absence.
            all_relevant_labs = SCENARIO_LABS[scenario]
            absent_labs = sorted(set(all_relevant_labs) - set(present_labs))
            for absent_lab in absent_labs:
                # Only create missing-data labels for clinically useful/expected missing fields.
                field_alias = {
                    "Urine albumin": "urine_albumin",
                    "Ferritin": "ferritin",
                    "Free T4": "Free T4",
                    "ANA": "ANA",
                    "ApoB": "ApoB_or_Lp(a)",
                    "Lp(a)": "ApoB_or_Lp(a)",
                    "B12": "B12_or_folate",
                    "Folate": "B12_or_folate",
                }.get(absent_lab)
                if field_alias and field_alias not in missing_plan:
                    add_missing_truth(ground_truth_missing, patient_id, scenario, field_alias)
                ground_truth_trends.append(
                    {
                        "patient_id": patient_id,
                        "lab_name": absent_lab,
                        "expected_trend": "insufficient data",
                        "expected_reason": f"{absent_lab} is absent from the synthetic longitudinal lab table.",
                    }
                )

            for lab_name in present_labs:
                trend = choose_trend(scenario, lab_name)
                if lab_name == "ANA" and trend != "insufficient data":
                    trend = "stable"
                if lab_name == primary_lab:
                    primary_trend = trend

                values = generate_numeric_lab_values(lab_name, trend)
                spec = LAB_SPECS[lab_name]
                ground_truth_trends.append(
                    {
                        "patient_id": patient_id,
                        "lab_name": lab_name,
                        "expected_trend": trend,
                        "expected_reason": trend_reason(lab_name, trend, scenario),
                    }
                )
                if trend == "insufficient data":
                    ground_truth_missing.append(
                        {
                            "patient_id": patient_id,
                            "scenario_type": scenario,
                            "missing_field": f"longitudinal_{lab_name}_value",
                            "reason": f"One or more {lab_name} values are missing, preventing reliable synthetic trend classification.",
                            "priority": "high",
                        }
                    )

                for i, year_label in enumerate(ENCOUNTER_YEARS):
                    lab_display_name = noisy_choice(spec["aliases"])
                    result_value = values[i]
                    labs.append(
                        {
                            "lab_id": f"LAB-{patient_id}-{i+1}-{lab_name.replace(' ', '_').replace('(', '').replace(')', '').replace('/', '_')}",
                            "patient_id": patient_id,
                            "encounter_id": f"ENC-{patient_id}-{i+1}",
                            "encounter_year": year_label,
                            "lab_date": date_near(encounter_dates[i]),
                            "lab_name": lab_display_name,
                            "canonical_lab_name": lab_name,
                            "lab_value": result_value,
                            "unit": spec["unit"],
                            "reference_range_low": spec["ref_low"],
                            "reference_range_high": spec["ref_high"],
                            "source": noisy_choice(["synthetic lab interface", "manual entry", "scanned report"], [0.78, 0.14, 0.08]),
                        }
                    )

            ground_truth_safety.extend(safety_flags_for_patient(patient_id, scenario))
            ground_truth_questions.extend(visit_questions_for_patient(patient_id, scenario, missing_plan, primary_lab))

            context_summary = build_context_summary(
                age=age,
                sex=sex,
                scenario=scenario,
                primary_lab=primary_lab,
                primary_trend=primary_trend,
                missing_plan=missing_plan,
                symptom_rows=symptom_rows,
            )
            patients.append(
                {
                    "patient_id": patient_id,
                    "scenario_type": scenario,
                    "age": age,
                    "sex": sex,
                    "race_ethnicity_synthetic": race_ethnicity,
                    "height_cm": height_cm,
                    "synthetic_context_summary": context_summary,
                    "data_generation_note": "Completely synthetic record for CareGraph testing; not clinical advice.",
                }
            )

    frames = {
        "patients.csv": pd.DataFrame(patients),
        "encounters.csv": pd.DataFrame(encounters),
        "labs.csv": pd.DataFrame(labs),
        "medications.csv": pd.DataFrame(medications),
        "symptoms.csv": pd.DataFrame(symptoms),
        "vitals.csv": pd.DataFrame(vitals),
        "lifestyle.csv": pd.DataFrame(lifestyle),
        "family_history.csv": pd.DataFrame(family_history),
        "medical_history.csv": pd.DataFrame(medical_history),
        "wearables.csv": pd.DataFrame(wearables),
        "ground_truth_trends.csv": pd.DataFrame(ground_truth_trends),
        "ground_truth_missing_data.csv": pd.DataFrame(ground_truth_missing).drop_duplicates(),
        "ground_truth_safety_flags.csv": pd.DataFrame(ground_truth_safety),
        "ground_truth_visit_questions.csv": pd.DataFrame(ground_truth_questions),
    }

    for filename, df in frames.items():
        df.to_csv(OUTPUT_DIR / filename, index=False)

    print("\nCareGraph synthetic dataset generated.")
    print("=" * 72)
    print(f"Output folder: {OUTPUT_DIR.resolve()}")
    print(f"Number of patients: {len(frames['patients.csv'])}")

    print("\nRows by file:")
    for filename, df in frames.items():
        print(f"  {filename:<36} {len(df):>6}")

    print("\nScenario counts:")
    scenario_counts = frames["patients.csv"]["scenario_type"].value_counts().sort_index()
    for scenario, count in scenario_counts.items():
        print(f"  {scenario:<44} {count:>4}")

    print("\nMissingness rate by file:")
    for filename, df in frames.items():
        print(f"  {filename:<36} {missingness_rate(df):>7.2%}")

    print("\nGround-truth label counts:")
    print(f"  trend labels:        {len(frames['ground_truth_trends.csv'])}")
    print(f"  missing-data labels: {len(frames['ground_truth_missing_data.csv'])}")
    print(f"  safety flags:        {len(frames['ground_truth_safety_flags.csv'])}")
    print(f"  visit questions:     {len(frames['ground_truth_visit_questions.csv'])}")

    print("\nPreview: one synthetic patient from each scenario")
    print("=" * 72)
    patient_df = frames["patients.csv"]
    lab_df = frames["labs.csv"]
    for scenario in SCENARIOS:
        sample = patient_df[patient_df["scenario_type"] == scenario].iloc[0]
        pid = sample["patient_id"]
        print(f"\n{scenario} | {pid}")
        print(f"  {sample['synthetic_context_summary']}")
        preview_cols = ["encounter_year", "canonical_lab_name", "lab_name", "lab_value", "unit"]
        preview = lab_df[lab_df["patient_id"] == pid][preview_cols].head(10)
        print(preview.to_string(index=False))


if __name__ == "__main__":
    main()
