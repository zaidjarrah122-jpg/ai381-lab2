import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src" / "train"),
)

from promotion_gate import evaluate_promotion


def test_better_model_within_latency_budget():
    approved, _ = evaluate_promotion(
        champion_f1=0.58,
        candidate_f1=0.62,
        candidate_latency=20.0,
    )

    assert approved is True


def test_weaker_model_is_blocked():
    approved, _ = evaluate_promotion(
        champion_f1=0.58,
        candidate_f1=0.52,
        candidate_latency=20.0,
    )

    assert approved is False


def test_model_exceeding_latency_budget_is_blocked():
    approved, _ = evaluate_promotion(
        champion_f1=0.58,
        candidate_f1=0.62,
        candidate_latency=60.0,
    )

    assert approved is False