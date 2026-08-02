"""Run a command and append a reproducible command/log record."""

from __future__ import annotations

import argparse
import csv
import shlex
import subprocess
from datetime import datetime, timezone
from pathlib import Path


FIELDS = [
    "sequence",
    "timestamp",
    "command",
    "return_code",
    "purpose",
    "stdout_path",
    "stderr_path",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-dir", required=True, type=Path)
    parser.add_argument("--purpose", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise SystemExit("A command is required after --")

    experiment_dir = args.experiment_dir.resolve()
    logs_dir = experiment_dir / "command_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = experiment_dir / "command_log.csv"
    existing = []
    if manifest_path.exists():
        with manifest_path.open(newline="", encoding="utf-8") as handle:
            existing = list(csv.DictReader(handle))
    sequence = len(existing) + 1
    stem = f"{sequence:03d}"
    stdout_path = logs_dir / f"{stem}_stdout.txt"
    stderr_path = logs_dir / f"{stem}_stderr.txt"
    started = datetime.now(timezone.utc).astimezone().isoformat()
    result = subprocess.run(
        command,
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    stdout_path.write_text(result.stdout, encoding="utf-8")
    stderr_path.write_text(result.stderr, encoding="utf-8")
    row = {
        "sequence": sequence,
        "timestamp": started,
        "command": shlex.join(command),
        "return_code": result.returncode,
        "purpose": args.purpose,
        "stdout_path": str(stdout_path.relative_to(experiment_dir)),
        "stderr_path": str(stderr_path.relative_to(experiment_dir)),
    }
    existing.append(row)
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(existing)
    if result.stdout:
        print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, end="", file=__import__("sys").stderr)
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
