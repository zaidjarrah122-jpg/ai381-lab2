# Lab 6, Part 2: the LLM server as ONE container, with qwen2.5:3b baked in.
# Built and pushed to GHCR by .github/workflows/llm-image.yml (Option B).
# Run it at the cloud size (2 vCPU, 4 GiB):
#   docker run -d --name ai381-llm --cpus 2 --memory 4g -p 8003:11434 <image>
FROM ollama/ollama:latest

ARG MODEL=qwen2.5:3b
ENV OLLAMA_HOST=0.0.0.0:11434 \
    OLLAMA_KEEP_ALIVE=24h \
    OLLAMA_NUM_PARALLEL=4

# Start a temporary server during the build, download the model into the image, stop.
RUN OLLAMA_HOST=127.0.0.1:11434 sh -c 'ollama serve > /tmp/serve.log 2>&1 & \
      for i in $(seq 1 30); do ollama list > /dev/null 2>&1 && break; sleep 1; done; \
      ollama pull "$MODEL"' \
    && rm -f /tmp/serve.log

EXPOSE 11434
# The base image already runs: ollama serve
