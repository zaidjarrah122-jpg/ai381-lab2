"""Look at this laptop and choose the model for Lab 6.

    NVIDIA GPU (or Apple Silicon with 16 GB+)  -> qwen3:4b-instruct
    otherwise (CPU)                            -> qwen2.5:3b

Writes llm/.env (LLM_MODEL=...) and prints the command to start the server.
    python -m llm.choose_model          # detect
    python -m llm.choose_model --cpu    # force the CPU model
"""
import argparse
import os
import platform
import shutil
import subprocess

from llm.settings import ENV_FILE

CPU_MODEL = "qwen2.5:3b"
GPU_MODEL = "qwen3:4b-instruct"


def has_nvidia_gpu() -> str | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else None
    except (OSError, subprocess.SubprocessError):
        return None


def memory_gb() -> float:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
    except (ValueError, OSError, AttributeError):
        return 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", action="store_true", help="use the CPU model even if a GPU is found")
    args = parser.parse_args()

    gpu = None if args.cpu else has_nvidia_gpu()
    apple = platform.system() == "Darwin" and platform.machine() == "arm64"
    mem = memory_gb()
    print(f"CPU cores : {os.cpu_count()}")
    print(f"Memory    : {mem:.1f} GB (as seen by this system)")
    print(f"NVIDIA GPU: {gpu or 'none'}")

    if gpu:
        model, cmd = GPU_MODEL, "docker compose -f llm/docker-compose.yml -f llm/docker-compose.gpu.yml up -d"
    elif apple and mem >= 15 and not args.cpu:
        model, cmd = GPU_MODEL, "install the Ollama app (ollama.com), then: ollama pull " + GPU_MODEL
    else:
        model, cmd = CPU_MODEL, "docker compose -f llm/docker-compose.yml up -d"

    ENV_FILE.write_text(f"LLM_MODEL={model}\nLLM_BASE_URL=http://localhost:8001/v1\n", encoding="utf-8")
    print(f"\nChosen model: {model} ({'GPU' if gpu else 'CPU'})")
    print(f"Saved to    : {ENV_FILE}")
    print(f"Next command: {cmd}")


if __name__ == "__main__":
    main()
