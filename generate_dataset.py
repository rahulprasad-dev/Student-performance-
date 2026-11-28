"""Generate a reproducible synthetic student-performance dataset.

The data is synthetic for learning and demonstration. It is not collected
from real students and should not be used to make academic decisions.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "student_performance.csv"


def generate_data(rows: int = 700, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    study_hours = rng.uniform(0.5, 8.0, rows).round(1)
    attendance_pct = rng.uniform(40, 100, rows).round(1)
    previous_score = rng.uniform(20, 100, rows).round(1)
    sleep_hours = rng.uniform(4.0, 10.0, rows).round(1)
    assignment_completion_pct = rng.uniform(0, 100, rows).round(1)
    internet_access = rng.integers(0, 2, rows)
    participation_score = rng.integers(0, 11, rows)

    # A transparent formula creates a learnable target with some random noise.
    # Sleep has a small optimum around 7.5 hours rather than a linear effect.
    sleep_effect = 4.0 - 0.7 * (sleep_hours - 7.5) ** 2
    exam_score = (
        0.18 * previous_score
        + 0.22 * attendance_pct
        + 4.4 * study_hours
        + 0.15 * assignment_completion_pct
        + 0.7 * participation_score
        + sleep_effect
        + 1.5 * internet_access
        + rng.normal(0, 8, rows)
    )
    exam_score = np.clip(exam_score, 0, 100).round(1)

    return pd.DataFrame({
        "study_hours": study_hours,
        "attendance_pct": attendance_pct,
        "previous_score": previous_score,
        "sleep_hours": sleep_hours,
        "assignment_completion_pct": assignment_completion_pct,
        "internet_access": internet_access,
        "participation_score": participation_score,
        "exam_score": exam_score,
    })


if __name__ == "__main__":
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate_data()
    df.to_csv(DATA_PATH, index=False)
    print(f"Created {len(df)} synthetic records: {DATA_PATH}")
    print(df.head().to_string(index=False))
