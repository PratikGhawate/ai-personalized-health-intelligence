#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# ============================================================
# CONFIGURATION
# ============================================================

# Read credentials from the environment; never store them in source control.
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

MODEL = "gpt-5.6"
READING_LEVEL = "simple"

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MONOLITHIC_SCRIPT = (
    PROJECT_ROOT
    / "agents"
    / "monolithic_llm_baseline.py"
)

PATIENT_RECORDS_FILE = (
    PROJECT_ROOT
    / "data"
    / "assembled_records"
    / "patient_records.jsonl"
)

BASE_OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "baselines"
    / "monolithic_llm"
)

BATCH_ROOT = (
    PROJECT_ROOT
    / "data"
    / "baselines"
    / "monolithic_llm_batches"
)


# ============================================================
# MATCHED 56-PATIENT COHORT
# ============================================================

PATIENT_IDS = [
    # CG-0104 through CG-0110
    *[f"CG-{number:04d}" for number in range(104, 111)],

    # CG-0151 through CG-0160
    *[f"CG-{number:04d}" for number in range(151, 161)],

    # CG-0201 through CG-0210
    *[f"CG-{number:04d}" for number in range(201, 211)],

    # CG-0251 through CG-0260
    *[f"CG-{number:04d}" for number in range(251, 261)],

    # CG-0301 through CG-0310
    *[f"CG-{number:04d}" for number in range(301, 311)],

    # CG-0351 through CG-0353
    *[f"CG-{number:04d}" for number in range(351, 354)],

    # CG-0355 through CG-0360
    *[f"CG-{number:04d}" for number in range(355, 361)],
]


# ============================================================
# HELPERS
# ============================================================

def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def copy_if_present(source: Path, destination: Path) -> bool:
    if not source.exists():
        return False

    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return True


def create_zip(source_directory: Path, archive_path: Path) -> None:
    with zipfile.ZipFile(
        archive_path,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
    ) as archive:
        for path in source_directory.rglob("*"):
            if path.is_file():
                archive.write(
                    path,
                    arcname=path.relative_to(
                        source_directory.parent
                    ),
                )


def extract_usage(
    metadata: dict[str, Any],
) -> dict[str, Any]:
    usage = metadata.get("usage") or {}
    output_details = (
        usage.get("output_tokens_details") or {}
    )

    return {
        "input_tokens": usage.get("input_tokens", ""),
        "output_tokens": usage.get("output_tokens", ""),
        "reasoning_tokens": output_details.get(
            "reasoning_tokens",
            "",
        ),
        "total_tokens": usage.get("total_tokens", ""),
    }


# ============================================================
# VALIDATION
# ============================================================

def validate_configuration() -> None:
    if (
        not OPENAI_API_KEY
        or OPENAI_API_KEY
        == "PASTE_YOUR_OPENAI_API_KEY_HERE"
    ):
        raise RuntimeError("Set OPENAI_API_KEY in the environment before running this script.")

    if len(PATIENT_IDS) != 56:
        raise RuntimeError(
            f"Expected 56 patient IDs, found "
            f"{len(PATIENT_IDS)}."
        )

    if len(set(PATIENT_IDS)) != 56:
        raise RuntimeError(
            "The patient list contains duplicate IDs."
        )

    if not PROJECT_ROOT.exists():
        raise FileNotFoundError(
            f"Project directory not found: {PROJECT_ROOT}"
        )

    if not MONOLITHIC_SCRIPT.exists():
        raise FileNotFoundError(
            f"Monolithic script not found: "
            f"{MONOLITHIC_SCRIPT}"
        )

    if not PATIENT_RECORDS_FILE.exists():
        raise FileNotFoundError(
            f"Patient records file not found: "
            f"{PATIENT_RECORDS_FILE}"
        )


# ============================================================
# PATIENT RUN
# ============================================================

def run_patient(
    patient_id: str,
    batch_directory: Path,
    environment: dict[str, str],
) -> dict[str, Any]:
    patient_directory = (
        batch_directory
        / "patients"
        / patient_id
    )

    log_directory = batch_directory / "logs"
    log_path = log_directory / f"{patient_id}.log"

    patient_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    source_input = (
        BASE_OUTPUT_DIR
        / f"{patient_id}_monolithic_input.json"
    )

    source_output = (
        BASE_OUTPUT_DIR
        / f"{patient_id}_monolithic_baseline.json"
    )

    source_metadata = (
        BASE_OUTPUT_DIR
        / f"{patient_id}_monolithic_metadata.json"
    )

    # Preserve preexisting outputs before removing working copies.
    preexisting_directory = (
        patient_directory / "preexisting"
    )

    for source_file in (
        source_input,
        source_output,
        source_metadata,
    ):
        if source_file.exists():
            preexisting_directory.mkdir(
                parents=True,
                exist_ok=True,
            )

            shutil.copy2(
                source_file,
                preexisting_directory
                / source_file.name,
            )

    # Remove old working files so they cannot be mistaken
    # for results from the current run.
    for source_file in (
        source_input,
        source_output,
        source_metadata,
    ):
        source_file.unlink(missing_ok=True)

    command = [
        sys.executable,
        str(MONOLITHIC_SCRIPT),
        "--patient-id",
        patient_id,
        "--model",
        MODEL,
        "--reading-level",
        READING_LEVEL,
    ]

    print("=" * 60)
    print(f"Running monolithic baseline: {patient_id}")
    print("=" * 60)

    started_at = datetime.now(
        timezone.utc
    ).isoformat()

    with log_path.open(
        "w",
        encoding="utf-8",
    ) as log_file:
        process = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            env=environment,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )

    finished_at = datetime.now(
        timezone.utc
    ).isoformat()

    input_present = source_input.exists()
    output_present = source_output.exists()
    metadata_present = source_metadata.exists()

    completed = (
        process.returncode == 0
        and input_present
        and output_present
        and metadata_present
    )

    row: dict[str, Any] = {
        "patient_id": patient_id,
        "return_code": process.returncode,
        "status": (
            "completed"
            if completed
            else "failed"
        ),
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "input_present": input_present,
        "output_present": output_present,
        "metadata_present": metadata_present,
        "log_file": str(log_path),
        "error": "",
    }

    if completed:
        shutil.copy2(
            source_input,
            patient_directory
            / "monolithic_input.json",
        )

        shutil.copy2(
            source_output,
            patient_directory
            / "monolithic_baseline.json",
        )

        shutil.copy2(
            source_metadata,
            patient_directory
            / "monolithic_metadata.json",
        )

        print(f"Completed: {patient_id}")

    else:
        row["error"] = (
            "Nonzero return code or required output "
            "artifact missing."
        )

        print(f"Failed: {patient_id}")
        print(f"Inspect log: {log_path}")

    print()

    return row


# ============================================================
# MANIFEST
# ============================================================

def create_manifest(
    batch_directory: Path,
    status_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    manifest_rows: list[dict[str, Any]] = []

    for status_row in status_rows:
        patient_id = status_row["patient_id"]

        patient_directory = (
            batch_directory
            / "patients"
            / patient_id
        )

        input_path = (
            patient_directory
            / "monolithic_input.json"
        )

        output_path = (
            patient_directory
            / "monolithic_baseline.json"
        )

        metadata_path = (
            patient_directory
            / "monolithic_metadata.json"
        )

        row: dict[str, Any] = {
            "patient_id": patient_id,
            "status": status_row["status"],
            "valid_json": False,
            "patient_id_matches": False,
            "input_leakage_validation_passed": "",
            "model": "",
            "reading_level": "",
            "prompt_version": "",
            "prompt_sha256": "",
            "schema_version": "",
            "input_sha256": "",
            "duration_seconds": "",
            "input_tokens": "",
            "output_tokens": "",
            "reasoning_tokens": "",
            "total_tokens": "",
            "finding_count": "",
            "next_step_count": "",
            "question_count": "",
            "evidence_reference_count": "",
            "requires_safety_review": "",
            "error": status_row.get("error", ""),
        }

        if not all(
            path.exists()
            for path in (
                input_path,
                output_path,
                metadata_path,
            )
        ):
            if not row["error"]:
                row["error"] = (
                    "Missing one or more required artifacts."
                )

            manifest_rows.append(row)
            continue

        try:
            input_data = load_json(input_path)
            output_data = load_json(output_path)
            metadata = load_json(metadata_path)

            row["valid_json"] = True

            row["patient_id_matches"] = (
                input_data.get("patient_id")
                == patient_id
                and output_data.get("patient_id")
                == patient_id
                and metadata.get("patient_id")
                == patient_id
            )

            row[
                "input_leakage_validation_passed"
            ] = metadata.get(
                "input_leakage_validation_passed",
                "",
            )

            for field in (
                "model",
                "reading_level",
                "prompt_version",
                "prompt_sha256",
                "schema_version",
                "input_sha256",
                "duration_seconds",
                "finding_count",
                "next_step_count",
                "question_count",
                "evidence_reference_count",
                "requires_safety_review",
            ):
                row[field] = metadata.get(field, "")

            row.update(extract_usage(metadata))

            if not row["patient_id_matches"]:
                row["error"] = "Patient ID mismatch."

            elif (
                row[
                    "input_leakage_validation_passed"
                ]
                is not True
            ):
                row["error"] = (
                    "Input-leakage validation did not pass."
                )

        except Exception as error:
            row["error"] = (
                f"{type(error).__name__}: {error}"
            )

        manifest_rows.append(row)

    manifest_path = (
        batch_directory / "batch_manifest.csv"
    )

    with manifest_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(
                manifest_rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(manifest_rows)

    validated_rows = [
        row
        for row in manifest_rows
        if row["status"] == "completed"
        and row["valid_json"]
        and row["patient_id_matches"]
        and (
            row[
                "input_leakage_validation_passed"
            ]
            is True
        )
        and not row["error"]
    ]

    prompt_versions = Counter(
        row["prompt_version"]
        for row in validated_rows
        if row["prompt_version"]
    )

    prompt_hashes = Counter(
        row["prompt_sha256"]
        for row in validated_rows
        if row["prompt_sha256"]
    )

    schema_versions = Counter(
        row["schema_version"]
        for row in validated_rows
        if row["schema_version"]
    )

    models = Counter(
        row["model"]
        for row in validated_rows
        if row["model"]
    )

    summary = {
        "expected_patient_count": 56,
        "scheduled_patient_count": len(status_rows),
        "completed_process_count": sum(
            row["status"] == "completed"
            for row in status_rows
        ),
        "failed_process_count": sum(
            row["status"] == "failed"
            for row in status_rows
        ),
        "validated_completed_count": len(
            validated_rows
        ),
        "prompt_version_distribution": dict(
            prompt_versions
        ),
        "prompt_hash_distribution": dict(
            prompt_hashes
        ),
        "schema_version_distribution": dict(
            schema_versions
        ),
        "model_distribution": dict(models),
        "single_prompt_version": (
            len(prompt_versions) == 1
        ),
        "single_prompt_hash": (
            len(prompt_hashes) == 1
        ),
        "single_schema_version": (
            len(schema_versions) == 1
        ),
        "single_model": len(models) == 1,
        "ready_for_paired_analysis": (
            len(validated_rows) == 56
            and len(prompt_versions) == 1
            and len(prompt_hashes) == 1
            and len(schema_versions) == 1
            and len(models) == 1
        ),
    }

    summary_path = (
        batch_directory / "batch_summary.json"
    )

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=2,
        )

    return summary


# ============================================================
# MAIN
# ============================================================

def main() -> int:
    validate_configuration()

    run_id = utc_timestamp()

    batch_directory = (
        BATCH_ROOT
        / f"final_prompt_56_{run_id}"
    )

    BASE_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    batch_directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    (batch_directory / "patients").mkdir()
    (batch_directory / "logs").mkdir()

    expected_path = (
        batch_directory
        / "expected_patients.txt"
    )

    expected_path.write_text(
        "\n".join(PATIENT_IDS) + "\n",
        encoding="utf-8",
    )

    environment = os.environ.copy()
    environment["OPENAI_API_KEY"] = (
        OPENAI_API_KEY.strip()
    )
    environment["PYTHONUNBUFFERED"] = "1"

    status_rows: list[dict[str, Any]] = []

    try:
        for index, patient_id in enumerate(
            PATIENT_IDS,
            start=1,
        ):
            print(
                f"[{index}/56] Starting {patient_id}"
            )

            row = run_patient(
                patient_id=patient_id,
                batch_directory=batch_directory,
                environment=environment,
            )

            status_rows.append(row)

            # Update the status file after every patient so
            # partial progress is preserved if interrupted.
            status_path = (
                batch_directory
                / "batch_status.csv"
            )

            with status_path.open(
                "w",
                newline="",
                encoding="utf-8",
            ) as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=list(
                        status_rows[0].keys()
                    ),
                )

                writer.writeheader()
                writer.writerows(status_rows)

    except KeyboardInterrupt:
        print()
        print("Batch interrupted by user.")
        print(
            "Completed progress has been preserved."
        )

    summary = create_manifest(
        batch_directory=batch_directory,
        status_rows=status_rows,
    )

    archive_path = Path(
        f"{batch_directory}.zip"
    )

    create_zip(
        source_directory=batch_directory,
        archive_path=archive_path,
    )

    print()
    print("=" * 60)
    print("Monolithic batch finished")
    print("=" * 60)
    print(
        f"Scheduled: "
        f"{summary['scheduled_patient_count']}"
    )
    print(
        f"Completed processes: "
        f"{summary['completed_process_count']}"
    )
    print(
        f"Failed processes: "
        f"{summary['failed_process_count']}"
    )
    print(
        f"Validated outputs: "
        f"{summary['validated_completed_count']}"
    )
    print(
        f"Ready for paired analysis: "
        f"{summary['ready_for_paired_analysis']}"
    )
    print()
    print(f"Batch directory:\n{batch_directory}")
    print()
    print(f"ZIP:\n{archive_path}")

    return (
        0
        if summary["ready_for_paired_analysis"]
        else 1
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the fixed 56-patient monolithic comparison batch."
    )
    parser.parse_args()
    raise SystemExit(main())
