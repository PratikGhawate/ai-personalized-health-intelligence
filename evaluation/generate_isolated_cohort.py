"""Generate an isolated CareGraph synthetic cohort without rewriting data/.

The historical generator exposes its configuration as module globals. This
wrapper loads it in a private module namespace, replaces only the documented
seed, output directory, and patient-count globals, and records a hash manifest.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "generate_caregraph_synthetic.py"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def generate(
    output_dir: Path,
    seed: int,
    patients_per_scenario: int,
    quiet_generator: bool = False,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty cohort: {output_dir}")

    spec = importlib.util.spec_from_file_location(
        f"caregraph_generator_seed_{seed}", GENERATOR
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {GENERATOR}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.SEED = seed
    module.rng = np.random.default_rng(seed)
    module.OUTPUT_DIR = output_dir
    module.PATIENTS_PER_SCENARIO = patients_per_scenario
    if quiet_generator:
        with contextlib.redirect_stdout(io.StringIO()):
            module.main()
    else:
        module.main()

    files = []
    for path in sorted(output_dir.glob("*.csv")):
        frame = pd.read_csv(path)
        files.append(
            {
                "file": path.name,
                "rows": int(len(frame)),
                "columns": int(len(frame.columns)),
                "sha256": sha256_file(path),
            }
        )
    patients = pd.read_csv(output_dir / "patients.csv")
    manifest = {
        "dataset_version": "caregraph-synthetic-reviewer-response-v1.0",
        "generator": str(GENERATOR.relative_to(ROOT)),
        "generator_sha256": sha256_file(GENERATOR),
        "seed": seed,
        "patients_per_scenario": patients_per_scenario,
        "patient_count": int(len(patients)),
        "scenario_distribution": {
            str(key): int(value)
            for key, value in patients["scenario_type"].value_counts().sort_index().items()
        },
        "encounter_years": list(module.ENCOUNTER_YEARS),
        "base_year": int(module.BASE_YEAR),
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "files": files,
    }
    (output_dir / "cohort_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Generated isolated cohort: seed={seed}, patients={len(patients)}, "
        f"output={output_dir}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--patients-per-scenario", type=int, default=50)
    parser.add_argument("--quiet-generator", action="store_true")
    args = parser.parse_args()
    generate(
        args.output_dir,
        args.seed,
        args.patients_per_scenario,
        quiet_generator=args.quiet_generator,
    )


if __name__ == "__main__":
    main()
