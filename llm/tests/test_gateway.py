from fastapi.testclient import TestClient

from llm import gateway


def test_gateway_health_and_metrics():
    client = TestClient(gateway.app)
    assert client.get("/health").json()["status"] == "ok"
    gateway.record_usage("test-model", {"prompt_tokens": 7, "completion_tokens": 3})
    body = client.get("/metrics").text
    assert 'llm_generation_tokens_total{model="test-model"} 3.0' in body
    assert "llm_request_latency_seconds" in body
