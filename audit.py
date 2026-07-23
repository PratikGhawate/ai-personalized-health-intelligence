{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "89c0b515",
   "metadata": {
    "vscode": {
     "languageId": "plaintext"
    }
   },
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "67c567d4",
   "metadata": {
    "vscode": {
     "languageId": "plaintext"
    }
   },
   "outputs": [],
   "source": [
    "import pandas as pd\n",
    "from pathlib import Path\n",
    "\n",
    "DATA_DIR = Path(\"data\")\n",
    "\n",
    "files = [\n",
    "    \"patients.csv\",\n",
    "    \"encounters.csv\",\n",
    "    \"labs.csv\",\n",
    "    \"medications.csv\",\n",
    "    \"symptoms.csv\",\n",
    "    \"vitals.csv\",\n",
    "    \"lifestyle.csv\",\n",
    "    \"family_history.csv\",\n",
    "    \"medical_history.csv\",\n",
    "    \"wearables.csv\",\n",
    "    \"ground_truth_trends.csv\",\n",
    "    \"ground_truth_missing_data.csv\",\n",
    "    \"ground_truth_safety_flags.csv\",\n",
    "    \"ground_truth_visit_questions.csv\",\n",
    "]\n",
    "\n",
    "dfs = {}\n",
    "\n",
    "for file in files:\n",
    "    path = DATA_DIR / file\n",
    "    df = pd.read_csv(path)\n",
    "    dfs[file] = df\n",
    "    print(f\"\\n{file}\")\n",
    "    print(f\"Rows: {len(df)}\")\n",
    "    print(f\"Columns: {list(df.columns)}\")\n",
    "    print(f\"Missing values: {df.isna().sum().sum()}\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "da306b6b",
   "metadata": {
    "vscode": {
     "languageId": "plaintext"
    }
   },
   "outputs": [],
   "source": []
  }
 ],
 "metadata": {
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
