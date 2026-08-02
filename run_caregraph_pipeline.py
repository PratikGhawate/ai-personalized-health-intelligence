"""Run the verified CareGraph pipeline with experiment controls.

This runner preserves the fixed orchestration order while adding:
- model and reading-level forwarding to AI synthesis;
- ``--require-ai`` to prevent silent deterministic fallback;
- ``--require-graph`` to require the patient Knowledge Graph;
- post-assembly family-history conflict normalisation;
- blocked-output protection before presentation;
- versioned pipeline reports and copied experiment artifacts;
- stage-level commands, timing, return codes, and logs.

Full experimental run:
    python3 run_caregraph_pipeline.py \
        --patient-id CG-0001 \
        --model gpt-5.6 \
        --reading-level simple \
        --require-ai \
        --require-graph

Rerun only synthesis, safety, and presentation after upstream files already
exist:
    python3 run_caregraph_pipeline.py \
        --patient-id CG-0001 \
        --model gpt-5.6 \
        --reading-level simple \
        --require-ai \
        --require-graph \
        --skip-upstream
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence


PROJECT_ROOT = Path(__file__).resolve().parent
AGENTS_DIR = PROJECT_ROOT / "agents"
DATA_DIR = PROJECT_ROOT / "data"
PIPELINE_RUNS_DIR = DATA_DIR / "pipeline_runs"

DEFAULT_PATIENT_ID = "CG-0001"
DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.6")
PIPELINE_VERSION = "caregraph-pipeline-v1.2"


@dataclass
class StageResult:
    stage_number: str
    stage_name: str
    command: List[str]
    script_path: str
    started_at_utc: str
    finished_at_utc: str
    duration_seconds: float
    return_code: int
    status: str
    stdout_log: str
    error: Optional[str] = None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=2, ensure_ascii=False, default=str)


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def resolve_script(candidates: Sequence[str]) -> Path:
    checked: List[Path] = []
    for name in candidates:
        path = AGENTS_DIR / name
        checked.append(path)
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not locate a required agent script. Checked:\n"
        + "\n".join(str(path) for path in checked)
    )


def print_stage_header(stage_number: str, stage_name: str) -> None:
    line = "=" * 70
    print(f"\n{line}")
    print(f"Stage {stage_number}: {stage_name}")
    print(line)


def run_stage(
    stage_number: str,
    stage_name: str,
    command: List[str],
    run_directory: Path,
    environment: Dict[str, str],
) -> StageResult:
    print_stage_header(stage_number, stage_name)
    print("Command:", " ".join(f'"{part}"' if " " in part else part for part in command))

    started_at = utc_now()
    timer_start = time.perf_counter()
    log_path = run_directory / "logs" / f"stage_{stage_number}_{stage_name.lower().replace(' ', '_')}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    collected_lines: List[str] = []
    error: Optional[str] = None

    try:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            collected_lines.append(line)

        return_code = process.wait()
        status = "completed" if return_code == 0 else "failed"
        if return_code != 0:
            error = f"Stage exited with return code {return_code}."

    except Exception as exc:
        return_code = -1
        status = "failed"
        error = f"{type(exc).__name__}: {exc}"
        collected_lines.append(error + "\n")
        print(error)

    duration_seconds = round(time.perf_counter() - timer_start, 3)
    log_path.write_text("".join(collected_lines), encoding="utf-8")

    result = StageResult(
        stage_number=stage_number,
        stage_name=stage_name,
        command=command,
        script_path=command[1] if len(command) > 1 else "",
        started_at_utc=started_at,
        finished_at_utc=utc_now(),
        duration_seconds=duration_seconds,
        return_code=return_code,
        status=status,
        stdout_log=str(log_path),
        error=error,
    )

    print(f"Completed {stage_name} in {duration_seconds} seconds.")
    return result


def copy_if_exists(source: Path, destination_directory: Path) -> Optional[str]:
    if not source.exists():
        return None
    destination_directory.mkdir(parents=True, exist_ok=True)
    destination = destination_directory / source.name
    shutil.copy2(source, destination)
    return str(destination)


def required_artifact_paths(patient_id: str) -> Dict[str, Path]:
    return {
        "synthesis": DATA_DIR
        / "personalized_insights"
        / "ai_synthesis"
        / f"{patient_id}_ai_synthesis.json",
        "synthesis_metadata": DATA_DIR
        / "personalized_insights"
        / "ai_synthesis"
        / f"{patient_id}_ai_synthesis_metadata.json",
        "synthesis_input": DATA_DIR
        / "personalized_insights"
        / "ai_synthesis"
        / f"{patient_id}_ai_synthesis_input.json",
        "safety_review": DATA_DIR
        / "safety_reviews"
        / f"{patient_id}_safety_review.json",
        "approved_insight": DATA_DIR
        / "safety_reviews"
        / f"{patient_id}_approved_insight.json",
        "presentation_bundle": DATA_DIR
        / "presentations"
        / patient_id
        / f"{patient_id}_presentation_bundle.json",
    }


def assert_completed(stage: StageResult) -> None:
    if stage.status != "completed":
        raise RuntimeError(
            f"Pipeline stopped because Stage {stage.stage_number} "
            f"({stage.stage_name}) failed. See {stage.stdout_log}."
        )


def build_upstream_stages(python_executable: str) -> List[Dict[str, Any]]:
    return [
        {
            "number": "1",
            "name": "Trend Agent",
            "script": resolve_script(["trend_agent.py", "trend_detection_agent.py"]),
            "args": [],
        },
        {
            "number": "2",
            "name": "Missing-Data Agent",
            "script": resolve_script(["missing_data_agent.py", "missing_context_agent.py"]),
            "args": [],
        },
        {
            "number": "3",
            "name": "Patient Record Assembler",
            "script": resolve_script(["patient_record_assembler.py"]),
            "args": [],
        },
        {
            "number": "3.5",
            "name": "Missing-Context Conflict Resolver",
            "script": resolve_script(["missing_context_conflict_resolver.py"]),
            "args": [],
        },
        {
            "number": "4",
            "name": "Knowledge Graph Agent",
            "script": resolve_script(["knowledge_graph_agent.py"]),
            "args": [],
        },
        {
            "number": "5",
            "name": "Personalized Insight Agent",
            "script": resolve_script(["personalized_insight_agent.py"]),
            "args": [],
        },
    ]


def run_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    pipeline_run_id = f"{args.patient_id}_{run_id()}"
    run_directory = PIPELINE_RUNS_DIR / pipeline_run_id
    run_directory.mkdir(parents=True, exist_ok=True)

    environment = os.environ.copy()
    environment["CAREGRAPH_MODEL"] = args.model
    environment["CAREGRAPH_READING_LEVEL"] = args.reading_level
    environment["PYTHONUNBUFFERED"] = "1"

    stage_results: List[StageResult] = []
    pipeline_status = "running"
    pipeline_error: Optional[str] = None
    safety_status: Optional[str] = None
    fallback_used: Optional[bool] = None
    knowledge_graph_loaded = False
    knowledge_graph_file: Optional[str] = None
    ai_synthesis_completed = False
    presentation_completed = False

    report_path = run_directory / "pipeline_run.json"
    started_at = utc_now()

    def save_report() -> None:
        report = {
            "pipeline_run_id": pipeline_run_id,
            "pipeline_version": PIPELINE_VERSION,
            "patient_id": args.patient_id,
            "started_at_utc": started_at,
            "updated_at_utc": utc_now(),
            "status": pipeline_status,
            "error": pipeline_error,
            "model": args.model,
            "reading_level": args.reading_level,
            "ai_required": args.require_ai,
            "graph_required": args.require_graph,
            "ai_synthesis_completed": ai_synthesis_completed,
            "fallback_used": fallback_used,
            "knowledge_graph_loaded": knowledge_graph_loaded,
            "knowledge_graph_file": knowledge_graph_file,
            "safety_status": safety_status,
            "presentation_completed": presentation_completed,
            "skip_upstream": args.skip_upstream,
            "skip_conflict_resolution": args.skip_conflict_resolution,
            "skip_presentation": args.skip_presentation,
            "python_executable": args.python_executable,
            "project_root": str(PROJECT_ROOT),
            "stages": [asdict(result) for result in stage_results],
        }
        write_json(report_path, report)

    save_report()

    try:
        if not args.skip_upstream:
            for stage_definition in build_upstream_stages(args.python_executable):
                if (
                    stage_definition["number"] == "3.5"
                    and args.skip_conflict_resolution
                ):
                    continue

                command = [
                    args.python_executable,
                    str(stage_definition["script"]),
                    *stage_definition["args"],
                ]

                if stage_definition["number"] == "3.5":
                    command.extend(["--patient-id", args.patient_id])

                result = run_stage(
                    stage_number=stage_definition["number"],
                    stage_name=stage_definition["name"],
                    command=command,
                    run_directory=run_directory,
                    environment=environment,
                )
                stage_results.append(result)
                save_report()
                assert_completed(result)

        ai_script = resolve_script(["ai_synthesis_engine.py"])
        ai_command = [
            args.python_executable,
            str(ai_script),
            "--patient-id",
            args.patient_id,
            "--model",
            args.model,
            "--reading-level",
            args.reading_level,
        ]
        if args.require_ai:
            ai_command.append("--require-ai")
        if args.require_graph:
            ai_command.append("--require-graph")

        ai_result = run_stage(
            stage_number="6",
            stage_name="AI Synthesis",
            command=ai_command,
            run_directory=run_directory,
            environment=environment,
        )
        stage_results.append(ai_result)
        save_report()
        assert_completed(ai_result)

        artifacts = required_artifact_paths(args.patient_id)
        if not artifacts["synthesis_metadata"].exists():
            raise RuntimeError(
                "AI synthesis completed without creating its metadata file: "
                f"{artifacts['synthesis_metadata']}"
            )

        synthesis_metadata = read_json(artifacts["synthesis_metadata"])
        fallback_used = bool(synthesis_metadata.get("fallback_used"))
        ai_synthesis_completed = synthesis_metadata.get("generation_mode") == "ai_synthesis"
        knowledge_graph_loaded = bool(
            synthesis_metadata.get("knowledge_graph_loaded")
        )
        graph_file_value = synthesis_metadata.get("knowledge_graph_file")
        knowledge_graph_file = (
            str(graph_file_value) if graph_file_value else None
        )

        if args.require_ai and fallback_used:
            raise RuntimeError(
                "The pipeline required AI synthesis, but metadata reports fallback_used=true."
            )
        if args.require_ai and not ai_synthesis_completed:
            raise RuntimeError(
                "The pipeline required AI synthesis, but generation_mode was not ai_synthesis."
            )
        if args.require_graph and not knowledge_graph_loaded:
            raise RuntimeError(
                "The pipeline required the patient Knowledge Graph, but "
                "knowledge_graph_loaded was not true."
            )
        if args.require_graph and not knowledge_graph_file:
            raise RuntimeError(
                "The pipeline required the patient Knowledge Graph, but "
                "knowledge_graph_file was null."
            )
        if (
            args.require_graph
            and knowledge_graph_file
            and not Path(knowledge_graph_file).is_file()
        ):
            raise RuntimeError(
                "The pipeline required the patient Knowledge Graph, but its "
                f"recorded file does not exist: {knowledge_graph_file}"
            )

        safety_script = resolve_script(["recommendation_safety_agent.py"])
        safety_command = [
            args.python_executable,
            str(safety_script),
            "--patient-id",
            args.patient_id,
        ]
        safety_result = run_stage(
            stage_number="7",
            stage_name="Recommendation Safety",
            command=safety_command,
            run_directory=run_directory,
            environment=environment,
        )
        stage_results.append(safety_result)
        save_report()
        assert_completed(safety_result)

        if not artifacts["safety_review"].exists():
            raise RuntimeError(
                "Safety stage completed without creating a review file: "
                f"{artifacts['safety_review']}"
            )

        safety_review = read_json(artifacts["safety_review"])
        safety_status = str(safety_review.get("status") or "unknown")
        safe_for_presentation = bool(safety_review.get("safe_for_presentation"))
        safety_source_files = safety_review.get("source_files")
        if not isinstance(safety_source_files, dict):
            safety_source_files = {}
        safety_graph_file = safety_source_files.get("knowledge_graph")

        if args.require_graph and not safety_graph_file:
            raise RuntimeError(
                "The pipeline required the patient Knowledge Graph, but the "
                "Safety Agent did not record its source path."
            )
        if (
            args.require_graph
            and knowledge_graph_file
            and str(safety_graph_file) != knowledge_graph_file
        ):
            raise RuntimeError(
                "Knowledge Graph provenance differs between AI synthesis and "
                "the Safety Agent."
            )

        if safety_status == "blocked" or not safe_for_presentation:
            pipeline_status = "blocked"
            pipeline_error = (
                "Presentation was not run because the safety stage blocked the output."
            )
            save_report()
        elif args.skip_presentation:
            pipeline_status = "completed_without_presentation"
            save_report()
        else:
            presentation_script = resolve_script(["presentation_agent.py"])
            presentation_command = [
                args.python_executable,
                str(presentation_script),
                "--patient-id",
                args.patient_id,
            ]
            presentation_result = run_stage(
                stage_number="8",
                stage_name="Presentation Agent",
                command=presentation_command,
                run_directory=run_directory,
                environment=environment,
            )
            stage_results.append(presentation_result)
            save_report()
            assert_completed(presentation_result)
            presentation_completed = True
            pipeline_status = "completed"
            save_report()

        snapshot_directory = run_directory / "artifacts"
        snapshot_paths = {
            key: copy_if_exists(path, snapshot_directory)
            for key, path in artifacts.items()
        }

        final_report = read_json(report_path)
        final_report["finished_at_utc"] = utc_now()
        final_report["artifact_snapshots"] = snapshot_paths
        final_report["status"] = pipeline_status
        final_report["error"] = pipeline_error
        final_report["fallback_used"] = fallback_used
        final_report["graph_required"] = args.require_graph
        final_report["knowledge_graph_loaded"] = knowledge_graph_loaded
        final_report["knowledge_graph_file"] = knowledge_graph_file
        final_report["ai_synthesis_completed"] = ai_synthesis_completed
        final_report["safety_status"] = safety_status
        final_report["presentation_completed"] = presentation_completed
        final_report["stages"] = [asdict(result) for result in stage_results]
        write_json(report_path, final_report)

    except Exception as exc:
        pipeline_status = "failed"
        pipeline_error = f"{type(exc).__name__}: {exc}"
        save_report()
        failed_report = read_json(report_path)
        failed_report["finished_at_utc"] = utc_now()
        failed_report["status"] = pipeline_status
        failed_report["error"] = pipeline_error
        failed_report["stages"] = [asdict(result) for result in stage_results]
        write_json(report_path, failed_report)
        print(f"\nCareGraph pipeline failed: {pipeline_error}")
        print(f"Pipeline report: {report_path}")
        raise

    print_stage_header("Final", "CareGraph Pipeline Completed")
    print(f"Patient: {args.patient_id}")
    print(f"Status: {pipeline_status}")
    print(f"Model: {args.model}")
    print(f"AI required: {args.require_ai}")
    print(f"AI synthesis completed: {ai_synthesis_completed}")
    print(f"Fallback used: {fallback_used}")
    print(f"Graph required: {args.require_graph}")
    print(f"Knowledge Graph loaded: {knowledge_graph_loaded}")
    print(f"Knowledge Graph file: {knowledge_graph_file}")
    print(f"Safety status: {safety_status}")
    print(f"Presentation completed: {presentation_completed}")
    print(f"Pipeline report: {report_path}")

    return read_json(report_path)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the CareGraph pipeline.")
    parser.add_argument("--patient-id", default=DEFAULT_PATIENT_ID)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--reading-level",
        choices=["simple", "standard", "technical"],
        default="simple",
    )
    parser.add_argument(
        "--require-ai",
        action="store_true",
        help="Fail the experiment instead of permitting deterministic fallback.",
    )
    parser.add_argument(
        "--require-graph",
        action="store_true",
        help="Fail the experiment if the patient Knowledge Graph cannot be loaded.",
    )
    parser.add_argument(
        "--skip-upstream",
        action="store_true",
        help="Skip Trend through Personalized Insight stages and reuse existing artifacts.",
    )
    parser.add_argument(
        "--skip-conflict-resolution",
        action="store_true",
        help="Do not run the post-assembly family-history conflict resolver.",
    )
    parser.add_argument(
        "--skip-presentation",
        action="store_true",
        help="Stop after safety-approved output is created.",
    )
    parser.add_argument(
        "--python-executable",
        default=sys.executable,
        help="Python interpreter used for every stage.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_arguments()
    run_pipeline(arguments)
