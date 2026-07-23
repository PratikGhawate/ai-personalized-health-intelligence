import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AGENTS_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"

PIPELINE_RUNS_DIR = DATA_DIR / "pipeline_runs"

PERSONALIZED_INSIGHTS_PATH = (
    DATA_DIR
    / "personalized_insights"
    / "personalized_insights.jsonl"
)

AI_SYNTHESIS_DIR = (
    DATA_DIR
    / "personalized_insights"
    / "ai_synthesis"
)

SAFETY_REVIEW_DIR = DATA_DIR / "safety_reviews"
PRESENTATION_DIR = DATA_DIR / "presentations"


# --------------------------------------------------
# Existing agent scripts
# --------------------------------------------------

SCRIPT_FILES = {
    "trend_agent": AGENTS_DIR / "trend_agent.py",
    "missing_data_agent": AGENTS_DIR / "missing_data_agent.py",
    "patient_record_assembler": AGENTS_DIR / "patient_record_assembler.py",
    "knowledge_graph_agent": AGENTS_DIR / "knowledge_graph_agent.py",
    "personalized_insight_agent": AGENTS_DIR / "personalized_insight_agent.py",
    "ai_synthesis": AGENTS_DIR / "ai_synthesis_engine.py",
    "recommendation_safety": AGENTS_DIR / "recommendation_safety_agent.py",
    "presentation_agent": AGENTS_DIR / "presentation_agent.py",
}


STAGE_ORDER = [
    "trend_agent",
    "missing_data_agent",
    "patient_record_assembler",
    "knowledge_graph_agent",
    "personalized_insight_agent",
    "ai_synthesis",
    "recommendation_safety",
    "presentation_agent",
]


DEFAULT_PATIENT_ID = "CG-0001"
DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.6")


# --------------------------------------------------
# Exceptions
# --------------------------------------------------

class PipelineStageError(RuntimeError):
    def __init__(
        self,
        stage_name: str,
        message: str,
    ):
        self.stage_name = stage_name
        super().__init__(message)


# --------------------------------------------------
# General helpers
# --------------------------------------------------

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_filename(value: str) -> str:
    return "".join(
        char
        if char.isalnum() or char in {"-", "_"}
        else "_"
        for char in str(value)
    )


def normalize_text(value: Any) -> str:
    if value is None:
        return ""

    value = str(value).strip().lower()
    value = value.replace("/", " ")
    value = value.replace("-", " ")
    value = value.replace("_", " ")
    value = value.replace("(", " ")
    value = value.replace(")", " ")
    value = " ".join(value.split())

    return value.replace(" ", "_")


def write_json(
    path: Path,
    content: Dict[str, Any],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            content,
            file,
            indent=2,
            default=str,
        )


def read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file was not found: {path}"
        )

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def load_patient_from_jsonl(
    path: Path,
    patient_id: str,
) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Required JSONL file was not found: {path}"
        )

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:
        for line_number, line in enumerate(
            file,
            start=1,
        ):
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number} "
                    f"of {path}."
                ) from exc

            if str(record.get("patient_id")) == str(patient_id):
                return record

    raise ValueError(
        f"Patient {patient_id} was not found in {path}."
    )


def output_files_exist(
    paths: List[Path],
) -> bool:
    return bool(paths) and all(
        path.exists()
        for path in paths
    )


def save_pipeline_report(
    report: Dict[str, Any],
    report_path: Path,
) -> None:
    write_json(
        report_path,
        report,
    )


def print_stage_header(
    stage_number: int,
    stage_name: str,
) -> None:
    print("\n" + "=" * 70)
    print(
        f"Stage {stage_number}: "
        f"{stage_name.replace('_', ' ').title()}"
    )
    print("=" * 70)


# --------------------------------------------------
# Subprocess stage execution
# --------------------------------------------------

def run_script_stage(
    stage_number: int,
    stage_name: str,
    script_path: Path,
    arguments: List[str],
    expected_outputs: List[Path],
    run_logs_dir: Path,
    report: Dict[str, Any],
    report_path: Path,
    resume: bool = False,
) -> Dict[str, Any]:
    print_stage_header(
        stage_number,
        stage_name,
    )

    stage_started = utc_now()
    timer_start = time.perf_counter()

    result = {
        "stage": stage_name,
        "started_at_utc": stage_started,
        "status": "running",
        "script": str(script_path),
        "expected_outputs": [
            str(path)
            for path in expected_outputs
        ],
    }

    if resume and output_files_exist(
        expected_outputs
    ):
        result.update(
            {
                "status": "skipped_existing",
                "finished_at_utc": utc_now(),
                "duration_seconds": 0,
                "message": (
                    "Stage skipped because all expected "
                    "outputs already exist."
                ),
            }
        )

        report["stages"].append(result)
        save_pipeline_report(
            report,
            report_path,
        )

        print(
            "Skipped: expected output files "
            "already exist."
        )

        return result

    if not script_path.exists():
        result.update(
            {
                "status": "failed",
                "finished_at_utc": utc_now(),
                "duration_seconds": 0,
                "error": (
                    f"Agent script not found: {script_path}"
                ),
            }
        )

        report["stages"].append(result)
        save_pipeline_report(
            report,
            report_path,
        )

        raise PipelineStageError(
            stage_name,
            result["error"],
        )

    command = [
        sys.executable,
        str(script_path),
        *arguments,
    ]

    result["command"] = command

    print(
        "Command:",
        " ".join(
            f'"{part}"'
            if " " in part
            else part
            for part in command
        ),
    )

    process = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
    )

    duration_seconds = round(
        time.perf_counter() - timer_start,
        3,
    )

    log_path = (
        run_logs_dir
        / f"{stage_number:02d}_{stage_name}.log"
    )

    log_content = [
        f"Stage: {stage_name}",
        f"Started: {stage_started}",
        f"Finished: {utc_now()}",
        f"Return code: {process.returncode}",
        "",
        "Command:",
        " ".join(command),
        "",
        "STDOUT:",
        process.stdout or "",
        "",
        "STDERR:",
        process.stderr or "",
    ]

    log_path.write_text(
        "\n".join(log_content),
        encoding="utf-8",
    )

    if process.stdout:
        print(process.stdout.rstrip())

    if process.stderr:
        print("\nAgent stderr:")
        print(process.stderr.rstrip())

    missing_outputs = [
        str(path)
        for path in expected_outputs
        if not path.exists()
    ]

    if process.returncode != 0:
        result.update(
            {
                "status": "failed",
                "finished_at_utc": utc_now(),
                "duration_seconds": duration_seconds,
                "return_code": process.returncode,
                "log_path": str(log_path),
                "missing_outputs": missing_outputs,
                "error": (
                    f"{stage_name} returned exit code "
                    f"{process.returncode}."
                ),
            }
        )

        report["stages"].append(result)
        save_pipeline_report(
            report,
            report_path,
        )

        raise PipelineStageError(
            stage_name,
            result["error"],
        )

    if missing_outputs:
        result.update(
            {
                "status": "failed",
                "finished_at_utc": utc_now(),
                "duration_seconds": duration_seconds,
                "return_code": process.returncode,
                "log_path": str(log_path),
                "missing_outputs": missing_outputs,
                "error": (
                    "Stage finished without creating all "
                    "expected output files."
                ),
            }
        )

        report["stages"].append(result)
        save_pipeline_report(
            report,
            report_path,
        )

        raise PipelineStageError(
            stage_name,
            (
                f"{result['error']} Missing: "
                f"{missing_outputs}"
            ),
        )

    result.update(
        {
            "status": "completed",
            "finished_at_utc": utc_now(),
            "duration_seconds": duration_seconds,
            "return_code": process.returncode,
            "log_path": str(log_path),
            "missing_outputs": [],
        }
    )

    report["stages"].append(result)
    save_pipeline_report(
        report,
        report_path,
    )

    print(
        f"Completed {stage_name} in "
        f"{duration_seconds} seconds."
    )

    return result


# --------------------------------------------------
# Deterministic fallback synthesis
# --------------------------------------------------

def create_deterministic_synthesis(
    patient_id: str,
) -> Path:
    """
    Creates an AI-synthesis-shaped JSON file using only
    deterministic Personalized Insight Agent outputs.

    This allows the Safety and Presentation Agents to
    run without calling an external AI API.
    """

    patient_insight = load_patient_from_jsonl(
        PERSONALIZED_INSIGHTS_PATH,
        patient_id,
    )

    findings = []
    steps = []
    evidence_references = []

    # Trend findings
    for index, trend in enumerate(
        patient_insight.get(
            "trend_explanations",
            [],
        )
    ):
        lab_name = (
            trend.get("normalized_lab_name")
            or trend.get("lab_name")
            or "unknown"
        )

        source_key = (
            f"trend:{index}:"
            f"{normalize_text(lab_name)}"
        )

        requires_review = bool(
            trend.get(
                "requires_clinician_review"
            )
        )

        confidence = normalize_text(
            trend.get("confidence")
        )

        if confidence not in {
            "high",
            "medium",
            "low",
        }:
            confidence = "low"

        if requires_review and confidence == "high":
            priority = "high"
        elif requires_review:
            priority = "medium"
        else:
            priority = "low"

        findings.append(
            {
                "finding_id": (
                    f"finding_{len(findings) + 1}"
                ),
                "title": (
                    f"{trend.get('lab_name', 'Laboratory')} "
                    "trend"
                ),
                "plain_language_explanation": (
                    trend.get("summary")
                    or "A longitudinal pattern was detected."
                ),
                "why_it_matters": (
                    trend.get("what_it_means")
                    or (
                        "The finding should be interpreted "
                        "with the broader available record."
                    )
                ),
                "priority": priority,
                "confidence": confidence,
                "evidence_source_keys": [
                    source_key
                ],
            }
        )

        evidence_references.append(
            {
                "source_key": source_key,
                "source_type": "trend",
                "source_summary": (
                    trend.get("evidence")
                    or trend.get("summary")
                    or "Deterministic trend evidence."
                ),
            }
        )

    # Missing-context findings
    for index, missing in enumerate(
        patient_insight.get(
            "missing_context",
            [],
        )
    ):
        if len(findings) >= 5:
            break

        field = normalize_text(
            missing.get("field", "unknown")
        )

        source_key = (
            f"missing_context:{index}:{field}"
        )

        priority = normalize_text(
            missing.get("priority")
        )

        if priority not in {
            "high",
            "medium",
            "low",
        }:
            priority = "medium"

        findings.append(
            {
                "finding_id": (
                    f"finding_{len(findings) + 1}"
                ),
                "title": (
                    "Missing "
                    + str(
                        missing.get(
                            "display_name",
                            field.replace("_", " ").title(),
                        )
                    )
                ),
                "plain_language_explanation": (
                    missing.get("reason")
                    or (
                        f"{field.replace('_', ' ')} "
                        "was not found in the available record."
                    )
                ),
                "why_it_matters": (
                    missing.get("why_it_matters")
                    or (
                        "This information may provide "
                        "additional interpretation context."
                    )
                ),
                "priority": priority,
                "confidence": "high",
                "evidence_source_keys": [
                    source_key
                ],
            }
        )

        evidence_references.append(
            {
                "source_key": source_key,
                "source_type": "missing_context",
                "source_summary": (
                    missing.get("why_it_matters")
                    or "Missing contextual information."
                ),
            }
        )

    # Deterministic recommendations
    for index, recommendation in enumerate(
        patient_insight.get(
            "personalized_recommendations",
            [],
        )
    ):
        category = normalize_text(
            recommendation.get(
                "category",
                "information_gathering",
            )
        )

        allowed_categories = {
            "information_gathering",
            "monitoring",
            "record_quality",
            "care_navigation",
            "clinician_discussion",
        }

        if category not in allowed_categories:
            continue

        source_key = (
            f"recommendation:{index}:{category}"
        )

        priority = normalize_text(
            recommendation.get("priority")
        )

        if priority not in {
            "high",
            "medium",
            "low",
        }:
            priority = "medium"

        steps.append(
            {
                "step_id": (
                    f"step_{len(steps) + 1}"
                ),
                "category": category,
                "suggestion": recommendation.get(
                    "recommendation",
                    "",
                ),
                "rationale": recommendation.get(
                    "rationale",
                    "",
                ),
                "priority": priority,
                "evidence_source_keys": [
                    source_key
                ],
            }
        )

        evidence_references.append(
            {
                "source_key": source_key,
                "source_type": "recommendation",
                "source_summary": recommendation.get(
                    "rationale",
                    "Deterministic recommendation evidence.",
                ),
            }
        )

    trend_count = len(
        patient_insight.get(
            "trend_explanations",
            [],
        )
    )

    missing_count = len(
        patient_insight.get(
            "missing_context",
            [],
        )
    )

    connections = []

    if trend_count and missing_count:
        connections.append(
            "The observed longitudinal patterns should be "
            "interpreted together with the missing contextual "
            "information identified in the available record."
        )

    questions = patient_insight.get(
        "doctor_questions",
        [],
    )

    synthesis = {
        "patient_id": patient_id,
        "plain_language_summary": (
            patient_insight.get(
                "health_summary",
                (
                    "CareGraph organized the available "
                    "patient information."
                ),
            )
        ),
        "priority_findings": findings[:5],
        "how_findings_connect": connections,
        "suggested_next_steps": steps[:8],
        "questions_for_clinician": questions[:8],
        "limits_and_uncertainty": [
            (
                "The available information does not "
                "establish a diagnosis."
            ),
            (
                "The result is limited to the records "
                "supplied to CareGraph."
            ),
            (
                "Qualified professional review may be "
                "appropriate for findings that could affect "
                "clinical decisions."
            ),
            (
                "Medication and treatment decisions require "
                "qualified professional review."
            ),
        ],
        "evidence_references": evidence_references,
        "requires_safety_review": True,
        "generation_mode": "deterministic_fallback",
    }

    AI_SYNTHESIS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        AI_SYNTHESIS_DIR
        / f"{patient_id}_ai_synthesis.json"
    )

    write_json(
        output_path,
        synthesis,
    )

    return output_path


def run_deterministic_synthesis_stage(
    stage_number: int,
    patient_id: str,
    run_logs_dir: Path,
    report: Dict[str, Any],
    report_path: Path,
    resume: bool,
) -> Dict[str, Any]:
    stage_name = "ai_synthesis"

    print_stage_header(
        stage_number,
        (
            "AI Synthesis "
            "(Deterministic Fallback)"
        ),
    )

    output_path = (
        AI_SYNTHESIS_DIR
        / f"{patient_id}_ai_synthesis.json"
    )

    if resume and output_path.exists():
        result = {
            "stage": stage_name,
            "status": "skipped_existing",
            "mode": "deterministic_fallback",
            "started_at_utc": utc_now(),
            "finished_at_utc": utc_now(),
            "duration_seconds": 0,
            "expected_outputs": [
                str(output_path)
            ],
        }

        report["stages"].append(result)
        save_pipeline_report(
            report,
            report_path,
        )

        print(
            "Skipped deterministic synthesis because "
            "the output already exists."
        )

        return result

    started = utc_now()
    timer_start = time.perf_counter()

    try:
        created_path = create_deterministic_synthesis(
            patient_id
        )

        duration = round(
            time.perf_counter() - timer_start,
            3,
        )

        log_path = (
            run_logs_dir
            / f"{stage_number:02d}_ai_synthesis.log"
        )

        log_path.write_text(
            (
                "Created deterministic fallback synthesis.\n"
                f"Patient: {patient_id}\n"
                f"Output: {created_path}\n"
            ),
            encoding="utf-8",
        )

        result = {
            "stage": stage_name,
            "status": "completed",
            "mode": "deterministic_fallback",
            "started_at_utc": started,
            "finished_at_utc": utc_now(),
            "duration_seconds": duration,
            "expected_outputs": [
                str(created_path)
            ],
            "log_path": str(log_path),
        }

        report["stages"].append(result)
        save_pipeline_report(
            report,
            report_path,
        )

        print(
            f"Created deterministic synthesis: "
            f"{created_path}"
        )

        return result

    except Exception as exc:
        result = {
            "stage": stage_name,
            "status": "failed",
            "mode": "deterministic_fallback",
            "started_at_utc": started,
            "finished_at_utc": utc_now(),
            "error": str(exc),
        }

        report["stages"].append(result)
        save_pipeline_report(
            report,
            report_path,
        )

        raise PipelineStageError(
            stage_name,
            str(exc),
        ) from exc


# --------------------------------------------------
# Stop-after helper
# --------------------------------------------------

def should_stop_after(
    requested_stage: Optional[str],
    current_stage: str,
) -> bool:
    return (
        requested_stage is not None
        and requested_stage == current_stage
    )


def mark_stopped_after_stage(
    report: Dict[str, Any],
    report_path: Path,
    stage_name: str,
) -> Dict[str, Any]:
    report["status"] = "stopped_after_stage"
    report["stopped_after"] = stage_name
    report["finished_at_utc"] = utc_now()

    save_pipeline_report(
        report,
        report_path,
    )

    print(
        f"\nPipeline stopped after "
        f"{stage_name} as requested."
    )
    print(f"Run report: {report_path}")

    return report


# --------------------------------------------------
# Main pipeline
# --------------------------------------------------

def run_caregraph_pipeline(
    patient_id: str,
    use_ai: bool,
    model: str,
    reading_level: str,
    resume: bool = False,
    stop_after: Optional[str] = None,
) -> Dict[str, Any]:
    run_timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%SZ")

    safe_patient_id = safe_filename(
        patient_id
    )

    run_id = (
        f"{safe_patient_id}_{run_timestamp}"
    )

    run_dir = (
        PIPELINE_RUNS_DIR
        / run_id
    )

    run_logs_dir = run_dir / "logs"

    run_logs_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = (
        run_dir
        / "pipeline_run.json"
    )

    report = {
        "run_id": run_id,
        "patient_id": patient_id,
        "status": "running",
        "started_at_utc": utc_now(),
        "use_ai": use_ai,
        "synthesis_mode": (
            "openai"
            if use_ai
            else "deterministic_fallback"
        ),
        "model": model if use_ai else None,
        "reading_level": (
            reading_level
            if use_ai
            else None
        ),
        "project_root": str(PROJECT_ROOT),
        "python_executable": sys.executable,
        "resume": resume,
        "stages": [],
    }

    save_pipeline_report(
        report,
        report_path,
    )

    print("\nCareGraph Final Pipeline")
    print("========================")
    print(f"Run ID: {run_id}")
    print(f"Patient: {patient_id}")
    print(
        "Synthesis mode:",
        "AI synthesis"
        if use_ai
        else "deterministic fallback",
    )
    print(f"Python: {sys.executable}")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Run report: {report_path}")

    try:
        # ------------------------------------------
        # Stage 1: Trend Agent
        # ------------------------------------------

        run_script_stage(
            stage_number=1,
            stage_name="trend_agent",
            script_path=SCRIPT_FILES[
                "trend_agent"
            ],
            arguments=[],
            expected_outputs=[
                DATA_DIR
                / "predicted_trends.csv"
            ],
            run_logs_dir=run_logs_dir,
            report=report,
            report_path=report_path,
            resume=resume,
        )

        if should_stop_after(
            stop_after,
            "trend_agent",
        ):
            return mark_stopped_after_stage(
                report,
                report_path,
                "trend_agent",
            )

        # ------------------------------------------
        # Stage 2: Missing-Data Agent
        # ------------------------------------------

        run_script_stage(
            stage_number=2,
            stage_name="missing_data_agent",
            script_path=SCRIPT_FILES[
                "missing_data_agent"
            ],
            arguments=[],
            expected_outputs=[
                DATA_DIR
                / "predicted_missing_data.csv"
            ],
            run_logs_dir=run_logs_dir,
            report=report,
            report_path=report_path,
            resume=resume,
        )

        if should_stop_after(
            stop_after,
            "missing_data_agent",
        ):
            return mark_stopped_after_stage(
                report,
                report_path,
                "missing_data_agent",
            )

        # ------------------------------------------
        # Stage 3: Patient Record Assembler
        # ------------------------------------------

        run_script_stage(
            stage_number=3,
            stage_name="patient_record_assembler",
            script_path=SCRIPT_FILES[
                "patient_record_assembler"
            ],
            arguments=[],
            expected_outputs=[
                DATA_DIR
                / "assembled_records"
                / "patient_records.jsonl",
                DATA_DIR
                / "assembled_records"
                / "patient_record_summary.csv",
            ],
            run_logs_dir=run_logs_dir,
            report=report,
            report_path=report_path,
            resume=resume,
        )

        # Confirm selected patient exists.
        load_patient_from_jsonl(
            DATA_DIR
            / "assembled_records"
            / "patient_records.jsonl",
            patient_id,
        )

        if should_stop_after(
            stop_after,
            "patient_record_assembler",
        ):
            return mark_stopped_after_stage(
                report,
                report_path,
                "patient_record_assembler",
            )

        # ------------------------------------------
        # Stage 4: Knowledge Graph Agent
        # ------------------------------------------

        run_script_stage(
            stage_number=4,
            stage_name="knowledge_graph_agent",
            script_path=SCRIPT_FILES[
                "knowledge_graph_agent"
            ],
            arguments=[],
            expected_outputs=[
                DATA_DIR
                / "patient_graph_edges.csv",
                DATA_DIR
                / "patient_graph_nodes.csv",
                DATA_DIR
                / "patient_graph_summary.csv",
            ],
            run_logs_dir=run_logs_dir,
            report=report,
            report_path=report_path,
            resume=resume,
        )

        if should_stop_after(
            stop_after,
            "knowledge_graph_agent",
        ):
            return mark_stopped_after_stage(
                report,
                report_path,
                "knowledge_graph_agent",
            )

        # ------------------------------------------
        # Stage 5: Personalized Insight Agent
        # ------------------------------------------

        run_script_stage(
            stage_number=5,
            stage_name="personalized_insight_agent",
            script_path=SCRIPT_FILES[
                "personalized_insight_agent"
            ],
            arguments=[],
            expected_outputs=[
                PERSONALIZED_INSIGHTS_PATH
            ],
            run_logs_dir=run_logs_dir,
            report=report,
            report_path=report_path,
            resume=resume,
        )

        # Confirm selected patient exists.
        load_patient_from_jsonl(
            PERSONALIZED_INSIGHTS_PATH,
            patient_id,
        )

        if should_stop_after(
            stop_after,
            "personalized_insight_agent",
        ):
            return mark_stopped_after_stage(
                report,
                report_path,
                "personalized_insight_agent",
            )

        # ------------------------------------------
        # Stage 6: AI or deterministic synthesis
        # ------------------------------------------

        ai_output_path = (
            AI_SYNTHESIS_DIR
            / f"{patient_id}_ai_synthesis.json"
        )

        if use_ai:
            if not os.getenv(
                "OPENAI_API_KEY"
            ):
                raise PipelineStageError(
                    "ai_synthesis",
                    (
                        "OPENAI_API_KEY is not set. "
                        "Set the key or run with --skip-ai."
                    ),
                )

            run_script_stage(
                stage_number=6,
                stage_name="ai_synthesis",
                script_path=SCRIPT_FILES[
                    "ai_synthesis"
                ],
                arguments=[
                    "--patient-id",
                    patient_id,
                    "--model",
                    model,
                    "--reading-level",
                    reading_level,
                ],
                expected_outputs=[
                    ai_output_path
                ],
                run_logs_dir=run_logs_dir,
                report=report,
                report_path=report_path,
                resume=resume,
            )

        else:
            run_deterministic_synthesis_stage(
                stage_number=6,
                patient_id=patient_id,
                run_logs_dir=run_logs_dir,
                report=report,
                report_path=report_path,
                resume=resume,
            )

        if should_stop_after(
            stop_after,
            "ai_synthesis",
        ):
            return mark_stopped_after_stage(
                report,
                report_path,
                "ai_synthesis",
            )

        # ------------------------------------------
        # Stage 7: Recommendation Safety Agent
        # ------------------------------------------

        safety_review_path = (
            SAFETY_REVIEW_DIR
            / f"{patient_id}_safety_review.json"
        )

        approved_insight_path = (
            SAFETY_REVIEW_DIR
            / f"{patient_id}_approved_insight.json"
        )

        run_script_stage(
            stage_number=7,
            stage_name="recommendation_safety",
            script_path=SCRIPT_FILES[
                "recommendation_safety"
            ],
            arguments=[
                "--patient-id",
                patient_id,
            ],
            expected_outputs=[
                safety_review_path
            ],
            run_logs_dir=run_logs_dir,
            report=report,
            report_path=report_path,
            resume=resume,
        )

        safety_review = read_json(
            safety_review_path
        )

        safety_status = normalize_text(
            safety_review.get("status")
        )

        report["safety_status"] = (
            safety_status
        )

        if safety_status == "blocked":
            report["status"] = (
                "blocked_by_safety_agent"
            )
            report["finished_at_utc"] = utc_now()
            report["final_output"] = None

            save_pipeline_report(
                report,
                report_path,
            )

            print("\nPipeline blocked")
            print("----------------")
            print(
                "The Recommendation Safety Agent "
                "blocked the synthesis."
            )
            print(
                "No presentation output was created."
            )
            print(f"Safety review: {safety_review_path}")
            print(f"Run report: {report_path}")

            return report

        if not approved_insight_path.exists():
            raise PipelineStageError(
                "recommendation_safety",
                (
                    "The Safety Agent did not block the "
                    "result, but no approved-insight file "
                    "was created."
                ),
            )

        if should_stop_after(
            stop_after,
            "recommendation_safety",
        ):
            return mark_stopped_after_stage(
                report,
                report_path,
                "recommendation_safety",
            )

        # ------------------------------------------
        # Stage 8: Presentation Agent
        # ------------------------------------------

        presentation_bundle_path = (
            PRESENTATION_DIR
            / patient_id
            / f"{patient_id}_presentation_bundle.json"
        )

        run_script_stage(
            stage_number=8,
            stage_name="presentation_agent",
            script_path=SCRIPT_FILES[
                "presentation_agent"
            ],
            arguments=[
                "--patient-id",
                patient_id,
            ],
            expected_outputs=[
                presentation_bundle_path
            ],
            run_logs_dir=run_logs_dir,
            report=report,
            report_path=report_path,
            resume=resume,
        )

        if should_stop_after(
            stop_after,
            "presentation_agent",
        ):
            return mark_stopped_after_stage(
                report,
                report_path,
                "presentation_agent",
            )

        # ------------------------------------------
        # Final status
        # ------------------------------------------

        report["status"] = "completed"
        report["finished_at_utc"] = utc_now()
        report["final_output"] = str(
            presentation_bundle_path
        )
        report["approved_insight"] = str(
            approved_insight_path
        )
        report["safety_review"] = str(
            safety_review_path
        )

        save_pipeline_report(
            report,
            report_path,
        )

        print("\n" + "=" * 70)
        print("CareGraph pipeline completed")
        print("=" * 70)
        print(f"Patient: {patient_id}")
        print(f"Safety status: {safety_status}")
        print(
            "Final presentation bundle:",
            presentation_bundle_path,
        )
        print(
            "Approved insight:",
            approved_insight_path,
        )
        print(
            "Pipeline report:",
            report_path,
        )

        return report

    except Exception as exc:
        report["status"] = "failed"
        report["finished_at_utc"] = utc_now()
        report["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }

        save_pipeline_report(
            report,
            report_path,
        )

        print("\n" + "=" * 70)
        print("CareGraph pipeline failed")
        print("=" * 70)

        if isinstance(
            exc,
            PipelineStageError,
        ):
            print(
                f"Failed stage: "
                f"{exc.stage_name}"
            )

        print(f"Error: {exc}")
        print(f"Run report: {report_path}")

        raise


# --------------------------------------------------
# CLI
# --------------------------------------------------

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the full CareGraph pipeline for "
            "one patient."
        )
    )

    parser.add_argument(
        "--patient-id",
        default=DEFAULT_PATIENT_ID,
        help=(
            "Patient ID to process. "
            f"Default: {DEFAULT_PATIENT_ID}"
        ),
    )

    mode_group = parser.add_mutually_exclusive_group()

    mode_group.add_argument(
        "--use-ai",
        action="store_true",
        help=(
            "Run the OpenAI synthesis engine. "
            "This requires OPENAI_API_KEY and "
            "available API quota."
        ),
    )

    mode_group.add_argument(
        "--skip-ai",
        action="store_true",
        help=(
            "Use a deterministic synthesis fallback "
            "and continue through safety and presentation."
        ),
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=(
            "Model passed to ai_synthesis_engine.py. "
            f"Default: {DEFAULT_MODEL}"
        ),
    )

    parser.add_argument(
        "--reading-level",
        choices=[
            "simple",
            "standard",
            "technical",
        ],
        default="simple",
        help=(
            "Reading level passed to the AI "
            "synthesis engine."
        ),
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Skip stages when all expected output "
            "files already exist."
        ),
    )

    parser.add_argument(
        "--stop-after",
        choices=STAGE_ORDER,
        default=None,
        help=(
            "Stop successfully after the selected stage."
        ),
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()

    # AI is used only when --use-ai is explicitly supplied.
    # The default is deterministic mode to avoid accidental API usage.
    use_ai = bool(args.use_ai)

    run_caregraph_pipeline(
        patient_id=args.patient_id,
        use_ai=use_ai,
        model=args.model,
        reading_level=args.reading_level,
        resume=args.resume,
        stop_after=args.stop_after,
    )