import os
import subprocess
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from train import train_all_models
from promotion_gate import check_promotion


BASE_DIR = Path(__file__).resolve().parents[2]

TRACKING_URI = "http://127.0.0.1:5000"
MODEL_NAME = "AI381_Churn_Model"


def get_git_commit():
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=BASE_DIR,
        capture_output=True,
        text=True,
        check=True,
    )

    return result.stdout.strip()


def promote_candidate(run_id):
    client = MlflowClient()

    run = client.get_run(run_id)

    logged_models = client.search_logged_models(
        experiment_ids=[run.info.experiment_id]
    )

    matching_models = [
        model
        for model in logged_models
        if model.source_run_id == run_id
    ]

    if not matching_models:
        raise RuntimeError(
            f"No logged model found for run {run_id}"
        )

    model_id = matching_models[0].model_id
    model_uri = f"models:/{model_id}"

    print(f"Registering logged model: {model_id}")

    registered_model = mlflow.register_model(
        model_uri=model_uri,
        name=MODEL_NAME,
    )

    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias="champion",
        version=registered_model.version,
    )

    print(f"Promoted model version: {registered_model.version}")


def export_champion():
    import joblib
    import mlflow.sklearn

    model = mlflow.sklearn.load_model(
        f"models:/{MODEL_NAME}@champion"
    )

    model_path = BASE_DIR / "model.joblib"
    joblib.dump(model, model_path)

    print("Champion model exported successfully.")


def build_docker_image(run_id):
    commit_sha = get_git_commit()
    image_tag = f"ai381-churn-api:lab3-{commit_sha[:8]}"

    command = [
        "docker",
        "build",
        "--label",
        f"org.opencontainers.image.revision={commit_sha}",
        "--label",
        f"ai381.mlflow.run_id={run_id}",
        "--label",
        f"ai381.mlflow.model={MODEL_NAME}",
        "--label",
        "ai381.mlflow.version=champion",
        "-t",
        image_tag,
        ".",
    ]

    subprocess.run(
        command,
        cwd=BASE_DIR,
        check=True,
    )

    print(f"Docker image built: {image_tag}")

    return image_tag


def main():
    os.environ["MLFLOW_TRACKING_URI"] = TRACKING_URI
    mlflow.set_tracking_uri(TRACKING_URI)

    print("\n========== AI381 LAB 3 PIPELINE ==========\n")

    print("Step 1: Training candidate models...")

    results = train_all_models()

    if not results:
        raise RuntimeError("No training results were returned.")

    best_candidate = max(
        results,
        key=lambda item: item["f1_score"],
    )

    candidate_run_id = best_candidate["run_id"]

    print("\nBest candidate:")
    print(f"Model: {best_candidate['model']}")
    print(f"F1 Score: {best_candidate['f1_score']:.6f}")
    print(f"Run ID: {candidate_run_id}")

    print("\nStep 2: Checking promotion gate...")

    approved = check_promotion(candidate_run_id)

    if not approved:
        print("\nPipeline stopped: existing champion retained.")
        return

    print("\nStep 3: Promoting candidate...")

    promote_candidate(candidate_run_id)

    print("\nStep 4: Exporting champion...")

    export_champion()

    print("\nStep 5: Building Docker image...")

    build_docker_image(candidate_run_id)

    print("\n========== PIPELINE COMPLETED ==========")


if __name__ == "__main__":
    main()