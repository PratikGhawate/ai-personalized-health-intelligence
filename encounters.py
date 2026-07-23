for file in [
    "ground_truth_trends.csv",
    "ground_truth_missing_data.csv",
    "ground_truth_safety_flags.csv",
    "ground_truth_visit_questions.csv",
]:
    df = dfs[file]
    print(f"\n{file}")
    print(df.head())
    print("Rows:", len(df))