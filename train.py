from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "raw" / "sample_machine_data.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
TARGET = "Machine_Failure"

def add_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create machine-relative deviations without using future observations."""
    df = data.copy()
    if "Timestamp" in df.columns:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
        df = df.sort_values(["Machine_ID", "Timestamp"]).reset_index(drop=True)
    else:
        df = df.sort_values("Machine_ID").reset_index(drop=True)

    sensor_cols = [
        c for c in [
            "Air_Temperature_C", "Process_Temperature_C",
            "Rotational_Speed_RPM", "Torque_Nm", "Tool_Wear_Min"
        ] if c in df.columns
    ]
    for col in sensor_cols:
        grouped = df.groupby("Machine_ID")[col]
        # Shift(1) ensures the current reading is not included in its own baseline.
        baseline = grouped.transform(
            lambda s: s.shift(1).rolling(window=10, min_periods=3).mean()
        )
        df[f"{col}_Rolling_Baseline"] = baseline
        df[f"{col}_Rolling_Deviation"] = df[col] - baseline
        df[f"{col}_Rolling_Deviation"] = df[f"{col}_Rolling_Deviation"].fillna(0)
        df[f"{col}_Rolling_Baseline"] = df[f"{col}_Rolling_Baseline"].fillna(df[col])
    if {"Process_Temperature_C", "Air_Temperature_C"}.issubset(df.columns):
        df["Temperature_Difference_C"] = (
            df["Process_Temperature_C"] - df["Air_Temperature_C"]
        )
    return df

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    data = pd.read_csv(DATA_PATH)
    required = {"Machine_ID", TARGET}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    data = data.dropna(subset=[TARGET])
    data[TARGET] = data[TARGET].astype(int)
    if data[TARGET].nunique() < 2:
        raise ValueError("Target must contain both 0 (normal) and 1 (failure).")

    featured = add_features(data)
    drop_cols = [TARGET, "Timestamp"]
    X = featured.drop(columns=[c for c in drop_cols if c in featured.columns])
    y = featured[TARGET]

    categorical = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric = X.select_dtypes(include=[np.number, "bool"]).columns.tolist()

    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=350, min_samples_leaf=2,
            class_weight="balanced", random_state=42, n_jobs=-1
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(
            y_test, predictions, zero_division=0, output_dict=True
        ),
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "features": X.columns.tolist()
    }

    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "machine_failure_model.pkl")
    with open(REPORT_DIR / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Training complete.")
    for key in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]:
        print(f"{key}: {metrics[key]:.4f}")
    print(f"Model saved: {MODEL_DIR / 'machine_failure_model.pkl'}")

if __name__ == "__main__":
    main()
