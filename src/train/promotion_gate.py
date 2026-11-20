import os
import sys

import mlflow
from mlflow import MlflowClient


TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000",
)

MODEL_NAME = "AI381_Churn_Model"
LATENCY_BUDGET_MS = 50.0


def evaluate_promotion(
    champion_f1,
    candidate_f1,
    candidate_latency,
    latency_budget=LATENCY_BUDGET_MS,
):
    if candidate_f1 <= champion_f1:
        return False, "Candidate F1 is not better."

    if candidate_latency > latency_budget:
        return False, "Latency budget exceeded."

    return True, "Promotion approved."


def check_promotion(candidate_run_id):
    mlflow.set_tracking_uri(TRACKING_URI)

    client = MlflowClient()

    champion = client.get_model_version_by_alias(
        name=MODEL_NAME,
        alias="champion",
    )

    champion_run = client.get_run(champion.run_id)
    candidate_run = client.get_run(candidate_run_id)

    champion_f1 = champion_run.data.metrics["f1_score"]
    candidate_f1 = candidate_run.data.metrics["f1_score"]

    candidate_latency = candidate_run.data.metrics[
        "p95_latency_ms"
    ]

    print(f"Champion F1: {champion_f1:.6f}")
    print(f"Candidate F1: {candidate_f1:.6f}")
    print(f"Candidate P95 Latency: {candidate_latency:.3f} ms")
    print(f"Latency Budget: {LATENCY_BUDGET_MS:.3f} ms")

    approved, reason = evaluate_promotion(
        champion_f1,
        candidate_f1,
        candidate_latency,
    )

    if not approved:
        print(f"PROMOTION BLOCKED: {reason}")
        return False

    print("PROMOTION APPROVED")
    return True


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python promotion_gate.py <candidate_run_id>")
        sys.exit(2)

    approved = check_promotion(sys.argv[1])
    sys.exit(0 if approved else 1)