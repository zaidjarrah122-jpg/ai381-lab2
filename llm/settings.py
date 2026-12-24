"""Shared settings for the Lab 6 LLM code.

Values come from environment variables, then from llm/.env (written by
`python -m llm.choose_model`), then from the defaults below.
"""
import os
from pathlib import Path

LLM_DIR = Path(__file__).resolve().parent
ENV_FILE = LLM_DIR / ".env"


def _read_env_file() -> dict:
    values = {}
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip()
    return values


_FILE = _read_env_file()


def get(name: str, default: str) -> str:
    return os.environ.get(name) or _FILE.get(name) or default


# The model choose_model picked for this laptop (qwen2.5:3b on CPU).
LLM_MODEL = get("LLM_MODEL", "qwen2.5:3b")
# Code always talks to the gateway (Part 1). Option B uses localhost:8003/v1.
LLM_BASE_URL = get("LLM_URL", get("LLM_BASE_URL", "http://localhost:8001/v1")).rstrip("/")
# Your Lab 5 churn service (kubectl -n churn port-forward svc/churn-api 8080:80).
CHURN_API_URL = get("CHURN_API_URL", "http://localhost:8080").rstrip("/")
# Seconds to wait for one LLM answer. A 3B model on a CPU is slow.
LLM_TIMEOUT = float(get("LLM_TIMEOUT", "300"))
