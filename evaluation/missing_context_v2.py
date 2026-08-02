"""Schema-aligned, stateful missing-context detector for the synthetic benchmark.

This detector preserves the scenario-conditioned benchmark for compatibility.
It does not claim that every scenario rule is clinically required. Obligation
(`required`, `recommended`, `optional`) and observed state are kept separate.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd


VERSION = "missing-context-state-v2.0"
CANONICAL_MAPPING_VERSION = "missing-context-canonical-v1.0"
MISSING_TEXT = {"", "missing", "unknown", "none", "nan", "null", "n/a", "na"}


SCENARIO_RULES: dict[str, list[tuple[str, str]]] = {
    "Metabolic risk": [("blood_pressure", "required"), ("family_history_diabetes", "recommended"), ("sleep_context", "optional")],
    "Cardiovascular risk": [("smoking_status", "required"), ("family_history_heart_disease", "recommended"), ("ApoB_or_Lp(a)", "optional")],
    "Kidney safety": [("urine_albumin", "required"), ("blood_pressure", "required"), ("medication_list", "recommended")],
    "Liver enzyme trend": [("alcohol_use", "required"), ("supplement_history", "recommended"), ("medication_history", "recommended")],
    "Anemia / fatigue": [("ferritin", "required"), ("symptom_duration", "recommended"), ("B12_or_folate", "recommended")],
    "Thyroid / endocrine pattern": [("Free T4", "required"), ("sleep_issues_context", "recommended"), ("medication_supplement_context", "recommended")],
    "Medication safety / side-effect context": [("medication_dose", "required"), ("medication_frequency", "required"), ("medication_start_date", "recommended"), ("allergies", "recommended")],
    "Inflammation / autoimmune signal": [("infection_history", "required"), ("ANA", "recommended"), ("symptom_duration", "recommended")],
}


CANONICAL_MAP = {
    "hba1c": "a1c",
    "hemoglobin_a1c": "a1c",
    "free_t4": "free_t4",
    "ft4": "free_t4",
    "ana": "ana",
    "apob_or_lp_a": "apob_or_lpa",
    "apob_or_lpa": "apob_or_lpa",
    "b12_or_folate": "b12_or_folate",
    "allergy": "allergies",
    "allergy_history": "allergies",
    "allergies": "allergies",
}


def slug(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text


def canonical_field(value: Any) -> str:
    raw = slug(value)
    if raw.startswith("longitudinal_") and raw.endswith("_value"):
        middle = raw[len("longitudinal_") : -len("_value")]
        return f"longitudinal_{CANONICAL_MAP.get(middle, middle)}_value"
    return CANONICAL_MAP.get(raw, raw)


def missing(value: Any) -> bool:
    return pd.isna(value) or str(value).strip().lower() in MISSING_TEXT


def load_tables(data_dir: Path) -> dict[str, pd.DataFrame]:
    names = [
        "patients", "labs", "vitals", "lifestyle", "family_history",
        "medical_history", "medications", "symptoms", "wearables",
    ]
    tables = {}
    for name in names:
        frame = pd.read_csv(data_dir / f"{name}.csv")
        if "patient_id" in frame:
            frame["patient_id"] = frame["patient_id"].astype(str)
        tables[name] = frame
    return tables


def patient_tables(tables: dict[str, pd.DataFrame], patient_id: str) -> dict[str, pd.DataFrame]:
    return {
        name: frame[frame["patient_id"].eq(patient_id)].copy()
        for name, frame in tables.items()
        if name != "patients"
    }


def _known_series(frame: pd.DataFrame, column: str) -> pd.Series:
    if frame.empty or column not in frame:
        return pd.Series(dtype=bool)
    return ~frame[column].apply(missing)


def _all_expected_known(frame: pd.DataFrame, columns: list[str], minimum_rows: int = 1) -> bool:
    if len(frame) < minimum_rows or any(column not in frame for column in columns):
        return False
    return bool(pd.concat([_known_series(frame, column) for column in columns], axis=1).all(axis=1).all())


def _lab_rows(tables: dict[str, pd.DataFrame], lab_names: list[str]) -> pd.DataFrame:
    labs = tables["labs"]
    wanted = {name.lower() for name in lab_names}
    return labs[labs["canonical_lab_name"].astype(str).str.lower().isin(wanted)].copy()


def _lab_complete(tables: dict[str, pd.DataFrame], lab_name: str) -> bool:
    rows = _lab_rows(tables, [lab_name])
    return len(rows) >= 3 and bool(_known_series(rows, "lab_value").all())


def _family_state(frame: pd.DataFrame, keywords: list[str]) -> tuple[str, list[str]]:
    condition_col = "condition" if "condition" in frame else "condition_name" if "condition_name" in frame else None
    if condition_col is None:
        return "unknown", []
    matched = frame[frame[condition_col].astype(str).str.lower().apply(lambda text: any(key in text for key in keywords))]
    if matched.empty or "status" not in matched:
        return "unknown", []
    statuses = {str(value).strip().lower() for value in matched["status"] if not missing(value)}
    if not statuses:
        return "unknown", matched.get("family_history_id", pd.Series(dtype=str)).astype(str).tolist()
    positive = any(value in {"yes", "present", "positive", "true"} for value in statuses)
    negative = any(value in {"no", "absent", "negative", "false"} for value in statuses)
    state = "contradictory" if positive and negative else "present"
    return state, matched.get("family_history_id", pd.Series(dtype=str)).astype(str).tolist()


def inspect_field(field: str, tables: dict[str, pd.DataFrame]) -> tuple[str, dict[str, Any]]:
    canonical = canonical_field(field)
    vitals = tables["vitals"]
    lifestyle = tables["lifestyle"]
    family = tables["family_history"]
    history = tables["medical_history"]
    medications = tables["medications"]
    symptoms = tables["symptoms"]

    if canonical == "blood_pressure":
        known = _all_expected_known(vitals, ["systolic_bp", "diastolic_bp"], 3)
        return ("present" if known else "unknown", {"table": "vitals", "columns": ["systolic_bp", "diastolic_bp"], "rows": len(vitals)})
    if canonical == "family_history_diabetes":
        state, ids = _family_state(family, ["diabetes"])
        return state, {"table": "family_history", "row_ids": ids}
    if canonical == "family_history_heart_disease":
        state, ids = _family_state(family, ["heart", "cardiac", "cardiovascular"])
        return state, {"table": "family_history", "row_ids": ids}
    if canonical in {"sleep_context", "sleep_issues_context"}:
        known = _all_expected_known(lifestyle, ["sleep_hours_reported"], 3)
        return ("present" if known else "unknown", {"table": "lifestyle", "column": "sleep_hours_reported"})
    if canonical == "smoking_status":
        known = _all_expected_known(lifestyle, ["smoking_status"], 3)
        return ("present" if known else "unknown", {"table": "lifestyle", "column": "smoking_status"})
    if canonical == "alcohol_use":
        known = _all_expected_known(lifestyle, ["alcohol_use"], 3)
        return ("present" if known else "unknown", {"table": "lifestyle", "column": "alcohol_use"})
    if canonical == "supplement_history":
        known = _all_expected_known(lifestyle, ["supplement_history"], 3)
        return ("present" if known else "unknown", {"table": "lifestyle", "column": "supplement_history"})
    if canonical == "infection_history":
        known = _all_expected_known(lifestyle, ["recent_illness_or_infection_history"], 3)
        return ("present" if known else "unknown", {"table": "lifestyle", "column": "recent_illness_or_infection_history"})
    if canonical == "medication_list":
        known = not medications.empty and bool(_known_series(medications, "medication_name").any())
        return ("present" if known else "unknown", {"table": "medications", "rows": len(medications)})
    if canonical in {"medication_dose", "medication_frequency", "medication_start_date"}:
        column = canonical.removeprefix("medication_")
        known = not medications.empty and column in medications and bool(_known_series(medications, column).all())
        return ("present" if known else "unknown", {"table": "medications", "column": column, "rows": len(medications)})
    if canonical == "medication_history":
        known = not medications.empty and bool(_known_series(medications, "medication_name").any())
        return ("present" if known else "unknown", {"table": "medications", "note": "generator label does not directly mutate this field"})
    if canonical == "medication_supplement_context":
        med_known = not medications.empty and bool(_known_series(medications, "medication_name").any())
        supplement_known = _all_expected_known(lifestyle, ["supplement_history"], 3)
        return ("present" if med_known or supplement_known else "unknown", {"tables": ["medications", "lifestyle"], "note": "generator label does not directly mutate this composite"})
    if canonical == "allergies":
        rows = history[history["condition_name"].astype(str).str.lower().eq("allergies")]
        known = not rows.empty and bool(_known_series(rows, "status").all())
        return ("present" if known else "unknown", {"table": "medical_history", "condition": "allergies"})
    if canonical == "symptom_duration":
        relevant = symptoms[~symptoms["symptom_name"].astype(str).str.lower().eq("none reported")]
        known = not relevant.empty and bool(_known_series(relevant, "duration_text").all())
        return ("present" if known else "unknown", {"table": "symptoms", "column": "duration_text", "rows": len(relevant)})
    if canonical == "apob_or_lpa":
        known = _lab_complete(tables, "ApoB") and _lab_complete(tables, "Lp(a)")
        return ("present" if known else "unknown", {"table": "labs", "labs": ["ApoB", "Lp(a)"]})
    if canonical == "b12_or_folate":
        known = _lab_complete(tables, "B12") and _lab_complete(tables, "Folate")
        return ("present" if known else "unknown", {"table": "labs", "labs": ["B12", "Folate"]})
    lab_fields = {
        "urine_albumin": "Urine albumin",
        "ferritin": "Ferritin",
        "free_t4": "Free T4",
        "ana": "ANA",
    }
    if canonical in lab_fields:
        lab = lab_fields[canonical]
        known = _lab_complete(tables, lab)
        return ("present" if known else "unknown", {"table": "labs", "lab": lab})
    if canonical.startswith("longitudinal_") and canonical.endswith("_value"):
        lab_slug = canonical[len("longitudinal_") : -len("_value")]
        rows = tables["labs"][tables["labs"]["canonical_lab_name"].apply(slug).eq(lab_slug)]
        known = len(rows) >= 3 and bool(_known_series(rows, "lab_value").all())
        return ("present" if known else "unknown", {"table": "labs", "lab_slug": lab_slug, "rows": len(rows)})
    return "not_applicable", {"error": "field_not_implemented"}


def predict(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    tables = load_tables(data_dir)
    predictions = []
    states = []
    for patient in tables["patients"].itertuples(index=False):
        patient_id = str(patient.patient_id)
        scenario = str(patient.scenario_type)
        subset = patient_tables(tables, patient_id)
        if scenario not in SCENARIO_RULES:
            raise ValueError(f"No context rules for scenario: {scenario}")
        for field, obligation in SCENARIO_RULES[scenario]:
            state, evidence = inspect_field(field, subset)
            row = {
                "patient_id": patient_id,
                "scenario_type": scenario,
                "missing_field": canonical_field(field),
                "obligation": obligation,
                "context_state": state,
                "rule_triggered": f"{scenario}:{canonical_field(field)}",
                "source_evidence_json": json.dumps(evidence, sort_keys=True),
                "detector_version": VERSION,
            }
            states.append(row)
            if state in {"unknown", "contradictory"}:
                predictions.append(row)

        # The generator emits longitudinal missing labels only for present lab
        # series with unusable values. Fully absent optional labs use scenario
        # context labels instead and are not duplicated here.
        labs = subset["labs"]
        for lab_name, group in labs.groupby("canonical_lab_name"):
            if len(group) >= 1 and (len(group) < 3 or not bool(_known_series(group, "lab_value").all())):
                field = canonical_field(f"longitudinal_{lab_name}_value")
                state, evidence = inspect_field(field, subset)
                row = {
                    "patient_id": patient_id,
                    "scenario_type": scenario,
                    "missing_field": field,
                    "obligation": "required",
                    "context_state": state,
                    "rule_triggered": "longitudinal_completeness_gate",
                    "source_evidence_json": json.dumps(evidence, sort_keys=True),
                    "detector_version": VERSION,
                }
                states.append(row)
                predictions.append(row)
    return pd.DataFrame(predictions).drop_duplicates(["patient_id", "scenario_type", "missing_field"]), pd.DataFrame(states).drop_duplicates(["patient_id", "scenario_type", "missing_field"])
