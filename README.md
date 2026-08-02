# CareGraph: Personalized Health Intelligence

CareGraph is a research pipeline for evaluating personalized, evidence-linked health insights over a fully synthetic patient cohort. It combines longitudinal trend detection, missing-context analysis, patient record assembly, knowledge-graph evidence, AI synthesis, recommendation safety review, and presentation generation.

This repository is for research and evaluation. It does not provide medical advice and must not be used for clinical decision-making. The included patient records are synthetic; do not add real patient data or credentials to the repository.

## Dataset

The checked-in synthetic cohort contains 400 patients across eight scenarios, with 50 patients per scenario:

- metabolic risk;
- cardiovascular risk;
- kidney safety;
- liver enzyme trends;
- anemia and fatigue;
- thyroid and endocrine patterns;
- medication safety and side-effect context;
- inflammation and autoimmune signals.

The generator is deterministic and lives in `generate_caregraph_synthetic.py`. Source tables and ground-truth labels are under `data/`.

## Pipeline

The canonical entry point is `run_caregraph_pipeline.py`. Its stages are:

1. trend analysis;
2. missing-data analysis;
3. patient record assembly;
4. missing-context conflict resolution;
5. knowledge-graph construction;
6. deterministic personalized insight generation;
7. AI synthesis;
8. recommendation safety review;
9. presentation generation.

Every run writes a versioned report, copied artifacts, and stage logs beneath `data/pipeline_runs/`. Runtime and batch outputs are intentionally excluded from Git.

## Setup

Python 3.11 is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For AI synthesis, set credentials in the process environment. Never paste a key into a source file.

```bash
export OPENAI_API_KEY="<your-key>"
export OPENAI_MODEL="gpt-5.6"
```

`OPENAI_MODEL` is optional and can also be overridden with `--model`.

## Usage

Generate or refresh the synthetic source cohort:

```bash
python generate_caregraph_synthetic.py
```

Run a read-only structural audit of the checked-in CSV files:

```bash
python audit.py
```

Run the controlled pipeline for one synthetic patient:

```bash
python run_caregraph_pipeline.py \
  --patient-id CG-0001 \
  --reading-level simple \
  --require-ai \
  --require-graph
```

Use `python run_caregraph_pipeline.py --help` for all controls. Evaluation protocols and frozen configurations are under `evaluation/`; invoke a script with `--help` before running an experiment because several commands create immutable output directories.

## Repository layout

```text
agents/                         Pipeline stages and shared helpers
data/                           Synthetic source data and selected research outputs
evaluation/                     Evaluation protocols and frozen configurations
generate_caregraph_synthetic.py Synthetic cohort generator
run_caregraph_pipeline.py       Canonical controlled pipeline runner
tests/                          Offline repository smoke tests
```

## Verification

The smoke suite does not call the API or rerun the pipeline:

```bash
python -m unittest discover -s tests -v
```

Before publishing, confirm that no `.env`, runtime output, patient evidence bundle, or credential is staged:

```bash
git diff --cached --name-only
git status --short
```

## Reproducibility notes

- Dependency versions are pinned in `requirements.txt` to the versions used in the current environment.
- Evaluation configuration files record frozen implementation hashes and protocol parameters.
- AI synthesis requires explicit `--require-ai` when deterministic fallback would invalidate an experiment.
- Knowledge-graph experiments should use `--require-graph` so missing graph evidence fails visibly.
- Generated logs, batch runs, evidence ZIPs, and transient backups remain local by default.
