import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.trend_core import predict_inventory


DATA_DIR = ROOT / "data"
DEFAULT_CONFIG_PATH = ROOT / "evaluation" / "trend_config.json"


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

def load_trend_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict:
    if not config_path.exists():
        raise FileNotFoundError(
            f"Frozen trend configuration not found: {config_path}. "
            "Run the reviewer-response development/validation protocol first."
        )
    return json.loads(config_path.read_text(encoding="utf-8"))


def run_trend_agent(
    data_dir: Path = DATA_DIR,
    output_path: Path | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
):
    config = load_trend_config(config_path)
    trend_results = predict_inventory(
        data_dir,
        method=str(config["method"]),
        threshold=float(config["threshold"]),
        gate_config=dict(config["gate"]),
    )
    output_path = output_path or data_dir / "predicted_trends.csv"
    trend_results.to_csv(output_path, index=False)

    print(f"Saved: {output_path}")
    print(f"Rows: {len(trend_results)}")
    print(f"Config: {config_path}")
    print(f"Method: {config['method']}; threshold: {config['threshold']}")
    print(trend_results.head(20))

    return trend_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()
    run_trend_agent(args.data_dir, args.output, args.config)
