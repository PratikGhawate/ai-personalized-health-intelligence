"""Resolve contradictory family-history missing-context flags after assembly.

This is intentionally a narrow post-assembly quality-control step. It does not
replace or retune the existing Missing-Data Agent, so the current scenario rules
and development metrics remain comparable.

The resolver corrects cases such as:
    condition = diabetes
    status = absent
    notes = unknown in intake

That combination is not a clean known-negative and should be represented as
``conflicting_or_uncertain`` rather than simply ``missing``.

By default the script safely rewrites ``patient_records.jsonl`` after creating a
backup. It can process all patients or one ``--patient-id``.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Tuple

from caregraph_common import ASSEMBLED_RECORDS_PATH, compact_utc_timestamp, safe_slug


ContextStatus = Literal[
    "confirmed_present",
    "confirmed_absent",
    "missing_or_unknown",
    "conflicting_or_uncertain",
    "not_applicable",
]

UNCERTAINTY_TERMS = (
    "unknown",
    "not asked",
    "unclear",
    "missing",
    "not available",
    "not reported",
)

FAMILY_HISTORY_REASON = "Family history helps interpret inherited metabolic risk."


def _normalise(value: Any) -> str:
    return str(value or "").strip().lower()


def _contains_uncertainty(value: Any) -> bool:
    text = _normalise(value)
    return any(term in text for term in UNCERTAINTY_TERMS)


def classify_family_history_rows(rows: Iterable[Dict[str, Any]]) -> ContextStatus:
    diabetes_rows = [
        row
        for row in rows
        if isinstance(row, dict)
        and safe_slug(row.get("condition")) in {"diabetes", "diabetes_mellitus"}
    ]

    if not diabetes_rows:
        return "missing_or_unknown"

    statuses = {_normalise(row.get("status")) for row in diabetes_rows}
    notes_uncertain = any(_contains_uncertainty(row.get("notes")) for row in diabetes_rows)

    has_present = bool(statuses & {"present", "yes", "positive", "reported"})
    has_absent = bool(statuses & {"absent", "no", "negative", "none"})
    has_unknown = bool(
        statuses
        & {
            "unknown",
            "missing",
            "not_reported",
            "not reported",
            "unclear",
            "",
        }
    )

    if has_present and has_absent:
        return "conflicting_or_uncertain"

    if (has_present or has_absent) and (has_unknown or notes_uncertain):
        return "conflicting_or_uncertain"

    if has_present:
        return "confirmed_present"

    if has_absent:
        return "confirmed_absent"

    return "missing_or_unknown"


def _family_history_flag_index(flags: List[Dict[str, Any]]) -> Optional[int]:
    for index, flag in enumerate(flags):
        if not isinstance(flag, dict):
            continue
        field = safe_slug(flag.get("missing_field") or flag.get("field"))
        if field == "family_history_diabetes":
            return index
    return None


def _build_uncertain_flag(patient_id: str, scenario_type: str) -> Dict[str, Any]:
    return {
        "patient_id": patient_id,
        "scenario_type": scenario_type,
        "missing_field": "family_history_diabetes",
        "context_status": "conflicting_or_uncertain",
        "reason": (
            "Family-history entries for diabetes contain contradictory or "
            "uncertain information and should be confirmed."
        ),
        "why_it_matters": (
            "Clarifying whether diabetes is present in the family history may "
            "help a clinician interpret inherited or shared metabolic-risk context."
        ),
        "suggested_action": (
            "Confirm the family history of diabetes with the patient or source record."
        ),
        "priority": "high",
    }


def _build_missing_flag(patient_id: str, scenario_type: str) -> Dict[str, Any]:
    return {
        "patient_id": patient_id,
        "scenario_type": scenario_type,
        "missing_field": "family_history_diabetes",
        "context_status": "missing_or_unknown",
        "reason": FAMILY_HISTORY_REASON,
        "why_it_matters": (
            "Relevant family history may help a clinician understand inherited "
            "or shared risk context."
        ),
        "suggested_action": (
            "Add or confirm family history of diabetes if that information is available."
        ),
        "priority": "high",
    }


def resolve_record(record: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    patient_id = str(record.get("patient_id") or "")
    scenario_type = str(record.get("scenario_type") or "")

    # The current correction is scenario-specific. Do not introduce a new
    # family-history requirement into unrelated scenarios.
    if scenario_type != "metabolic_risk":
        return record, None

    status = classify_family_history_rows(record.get("family_history") or [])
    flags = [
        dict(flag)
        for flag in record.get("missing_context") or []
        if isinstance(flag, dict)
    ]
    index = _family_history_flag_index(flags)
    previous_flag = flags[index] if index is not None else None

    if status in {"confirmed_present", "confirmed_absent"}:
        if index is not None:
            flags.pop(index)
        action = "removed_false_missing_flag" if previous_flag else "no_change"

    elif status == "conflicting_or_uncertain":
        replacement = _build_uncertain_flag(patient_id, scenario_type)
        if index is None:
            flags.append(replacement)
        else:
            flags[index] = replacement
        action = "marked_conflicting_or_uncertain"

    else:
        replacement = _build_missing_flag(patient_id, scenario_type)
        if index is None:
            flags.append(replacement)
            action = "added_missing_or_unknown_flag"
        else:
            flags[index] = {**flags[index], **replacement}
            action = "normalised_missing_or_unknown_flag"

    record["missing_context"] = flags
    record.setdefault("data_quality_resolution", {})
    record["data_quality_resolution"]["family_history_diabetes"] = {
        "status": status,
        "action": action,
    }

    change = {
        "patient_id": patient_id,
        "scenario_type": scenario_type,
        "classified_status": status,
        "action": action,
        "previous_flag": previous_flag,
        "current_flag": (
            next(
                (
                    flag
                    for flag in flags
                    if safe_slug(flag.get("missing_field") or flag.get("field"))
                    == "family_history_diabetes"
                ),
                None,
            )
        ),
    }

    return record, change


def read_records(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Assembled patient file not found: {path}")

    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {path}: {exc}"
                ) from exc
            if isinstance(value, dict):
                records.append(value)
    return records


def write_records(path: Path, records: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False))
            file.write("\n")


def run_resolver(
    records_path: Path,
    patient_id: Optional[str],
    dry_run: bool,
) -> Dict[str, Any]:
    records = read_records(records_path)
    changes: List[Dict[str, Any]] = []
    updated_records: List[Dict[str, Any]] = []

    matched = False
    for record in records:
        current_patient_id = str(record.get("patient_id") or "")
        if patient_id and current_patient_id != patient_id:
            updated_records.append(record)
            continue

        matched = True
        updated, change = resolve_record(record)
        updated_records.append(updated)
        if change and change.get("action") != "no_change":
            changes.append(change)

    if patient_id and not matched:
        raise ValueError(f"Patient {patient_id} was not found in {records_path}.")

    backup_path: Optional[Path] = None
    if not dry_run:
        backup_path = records_path.with_name(
            f"{records_path.stem}.backup_{compact_utc_timestamp()}{records_path.suffix}"
        )
        shutil.copy2(records_path, backup_path)
        write_records(records_path, updated_records)

    result = {
        "records_path": str(records_path),
        "patient_id": patient_id,
        "dry_run": dry_run,
        "records_processed": sum(
            1
            for record in records
            if not patient_id or str(record.get("patient_id")) == patient_id
        ),
        "changes_count": len(changes),
        "changes": changes,
        "backup_path": str(backup_path) if backup_path else None,
    }

    print("\nCareGraph Missing-Context Conflict Resolver")
    print("-------------------------------------------")
    print(f"Records processed: {result['records_processed']}")
    print(f"Changes: {result['changes_count']}")
    print(f"Dry run: {dry_run}")
    if backup_path:
        print(f"Backup: {backup_path}")
    print(f"Updated file: {records_path}")

    for change in changes[:10]:
        print(
            f"- {change['patient_id']}: {change['classified_status']} "
            f"({change['action']})"
        )

    return result


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Resolve contradictory diabetes family-history flags in assembled "
            "CareGraph patient records."
        )
    )
    parser.add_argument(
        "--records-path",
        type=Path,
        default=ASSEMBLED_RECORDS_PATH,
    )
    parser.add_argument("--patient-id", default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report changes without modifying patient_records.jsonl.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    run_resolver(
        records_path=args.records_path,
        patient_id=args.patient_id,
        dry_run=args.dry_run,
    )
