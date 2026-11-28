"""Train and evaluate regression models for exam-score prediction."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "student_performance.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "student_performance_model.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"

FEATURES = [
    "study_hours",
    "attendance_pct",
    "previous_score",
    "sleep_hours",
    "assignment_completion_pct",
    "internet_access",
    "participation_score",
]
TARGET = "exam_score"


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Run `python generate_dataset.py` first."
        )

    df = pd.read_csv(DATA_PATH)
    required = FEATURES + [TARGET]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if df[required].isnull().any().any():
        raise ValueError("Dataset contains missing values. Clean the data before training.")

    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    candidates = {
        "Linear Regression": Pipeline([("regressor", LinearRegression())]),
        "Random Forest": Pipeline([
            ("regressor", RandomForestRegressor(
                n_estimators=250,
                max_depth=10,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
            ))
        ]),
    }

    results = {}
    fitted_models = {}
    for name, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        rmse = mean_squared_error(y_test, predictions) ** 0.5
        results[name] = {
            "MAE": round(float(mean_absolute_error(y_test, predictions)), 3),
            "RMSE": round(float(rmse), 3),
            "R2": round(float(r2_score(y_test, predictions)), 3),
        }
        fitted_models[name] = pipeline

    # Select the model with the lowest test-set MAE.
    best_name = min(results, key=lambda model_name: results[model_name]["MAE"])
    best_model = fitted_models[best_name]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best_model, "features": FEATURES, "model_name": best_name}, MODEL_PATH)

    report = {
        "best_model": best_name,
        "test_rows": int(len(X_test)),
        "train_rows": int(len(X_train)),
        "metrics": results,
        "note": "Metrics are from a synthetic demonstration dataset, not real student records.",
    }
    METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("Model evaluation (held-out test set)")
    for name, metrics in results.items():
        print(f"\n{name}: MAE={metrics['MAE']}, RMSE={metrics['RMSE']}, R2={metrics['R2']}")
    print(f"\nBest model: {best_name}")
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")


if __name__ == "__main__":
    main()
