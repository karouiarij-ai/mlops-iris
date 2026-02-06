from pathlib import Path

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from evidently.report import Report
from evidently.metric_preset import DataDriftPreset


def main():
    # Load Iris as a DataFrame
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()

    # Split into "reference" (train) and "current" (test)
    ref_df, cur_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["target"])

    # Evidently report (basic drift report)
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref_df, current_data=cur_df)

    # Save HTML
    out_dir = Path("reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "monitoring_report.html"
    report.save_html(str(out_path))

    print(f"Monitoring report saved to: {out_path}")


if __name__ == "__main__":
    main()
