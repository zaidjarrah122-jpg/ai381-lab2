from pathlib import Path
import hashlib
import tempfile
import time

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = BASE_DIR / "churn_v2.csv"

NUMERIC_FEATURES = ["tenure_months", "monthly_fee", "support_calls"]
CATEGORICAL_FEATURES = ["contract", "internet_service"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def create_pipeline(classifier):
    return Pipeline([
        ("prep", ColumnTransformer([
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ])),
        ("clf", classifier),
    ])


def measure_latency(model, X_test):
    sample = X_test.head(min(100, len(X_test)))
    latencies = []

    for _, row in sample.iterrows():
        single_row = row.to_frame().T

        start = time.perf_counter()
        model.predict_proba(single_row)
        elapsed = (time.perf_counter() - start) * 1000

        latencies.append(elapsed)

    return float(np.percentile(latencies, 95))


def measure_model_size(model):
    with tempfile.TemporaryDirectory() as temp_dir:
        model_path = Path(temp_dir) / "model.joblib"
        joblib.dump(model, model_path)
        return model_path.stat().st_size


def calculate_slice_metrics(X_test, y_test, predictions):
    slice_metrics = {}

    for column in CATEGORICAL_FEATURES:
        for value in X_test[column].dropna().unique():
            mask = X_test[column] == value

            if mask.sum() == 0:
                continue

            slice_f1 = f1_score(
                y_test[mask],
                predictions[mask],
                zero_division=0,
            )

            safe_value = (
                str(value).lower()
                .replace(" ", "_")
                .replace("-", "_")
            )

            metric_name = f"f1_{column}_{safe_value}"

            slice_metrics[metric_name] = float(slice_f1)

            print(
                f"F1 for {column}={value}: "
                f"{slice_f1:.3f} (n={mask.sum()})"
            )

    return slice_metrics


def train_candidate(
    name,
    classifier,
    X_train,
    X_test,
    y_train,
    y_test,
    data_hash,
    params,
):
    model = create_pipeline(classifier)

    with mlflow.start_run(run_name=name):

        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_test)[:, 1]
        predictions = (probabilities > 0.5).astype(int)

        f1 = f1_score(y_test, predictions)
        auc = roc_auc_score(y_test, probabilities)

        slice_metrics = calculate_slice_metrics(
            X_test,
            y_test,
            predictions,
        )

        p95_latency = measure_latency(model, X_test)
        model_size = measure_model_size(model)

        mlflow.log_params({
            **params,
            "test_size": 0.2,
            "random_state": 42,
            "threshold": 0.5,
            "data_sha256": data_hash,
        })

        mlflow.log_metrics({
            "f1_score": float(f1),
            "roc_auc": float(auc),
            "p95_latency_ms": p95_latency,
            "model_size_bytes": model_size,
            **slice_metrics,
        })

        signature = infer_signature(
            X_train,
            model.predict(X_train),
        )

        mlflow.sklearn.log_model(
            sk_model=model,
            name="churn_model",
            signature=signature,
            input_example=X_train.head(5),
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        run_id = mlflow.active_run().info.run_id

        print(f"\nModel: {name}")
        print(f"F1 Score: {f1:.3f}")
        print(f"ROC AUC: {auc:.3f}")
        print(f"P95 Latency: {p95_latency:.3f} ms")
        print(f"Model Size: {model_size:,} bytes")
        print(f"Data SHA256: {data_hash}")
        print(f"MLflow Run ID: {run_id}")

    return {
        "model": name,
        "f1_score": f1,
        "roc_auc": auc,
        "p95_latency_ms": p95_latency,
        "model_size_bytes": model_size,
        "run_id": run_id,
    }


def train_all_models():

    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("AI381_Lab3_Churn")

    df = pd.read_csv(DATA_PATH)

    data_hash = hashlib.sha256(
        DATA_PATH.read_bytes()
    ).hexdigest()

    X = df[FEATURES]
    y = df["churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    candidates = [
        (
            "LogisticRegression",
            LogisticRegression(max_iter=1000),
            {
                "model_type": "LogisticRegression",
                "max_iter": 1000,
            },
        ),
        (
            "DecisionTree",
            DecisionTreeClassifier(random_state=42),
            {
                "model_type": "DecisionTree",
                "criterion": "gini",
            },
        ),
        (
            "RandomForest",
            RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                n_jobs=-1,
            ),
            {
                "model_type": "RandomForest",
                "n_estimators": 200,
                "random_state": 42,
            },
        ),
    ]

    results = []

    for name, classifier, params in candidates:
        result = train_candidate(
            name,
            classifier,
            X_train,
            X_test,
            y_train,
            y_test,
            data_hash,
            params,
        )

        results.append(result)

    results_df = pd.DataFrame(results).sort_values(
        by="f1_score",
        ascending=False,
    )

    print("\n========== MODEL COMPARISON ==========")
    print(results_df.to_string(index=False))

    return results


if __name__ == "__main__":
    train_all_models()