# COST.md: what would this deployment cost on Azure?

Estimates are monthly, pay-as-you-go, Linux, region **East US**, 730 hours a month.
They are list prices from the Azure pricing calculator (azure.microsoft.com/pricing/calculator);
prices change, so re-check them before any real decision.

## Option A: AKS (the same shape as on minikube)

Two small nodes run the 2–6 API pods, a load balancer sits in front (the Gateway), and Azure Monitor collects metrics.

| Item | Size / assumption | Monthly (USD) |
|---|---|---|
| AKS control plane | Free tier (no uptime SLA) | 0.00 |
| 2 × worker nodes | Standard_B2s (2 vCPU, 4 GiB), always on | ≈ 60.70 |
| 2 × OS disks | Premium SSD P4, 32 GiB each | ≈ 10.60 |
| Standard Load Balancer | 1 rule, about 10 GB data processed | ≈ 18.30 |
| Public IP (Standard, static) | 1 | ≈ 3.65 |
| Monitoring | Managed Prometheus + Container Insights, about 5 GB logs | ≈ 15.00 |
| **Total** | | **≈ 108 / month** |

With the **Standard** AKS tier (uptime SLA, needed for production) add about 73 USD, so about **181 USD a month**.

## Option B: Azure Container Apps, scaled to zero

Same image, 0.5 vCPU and 1 GiB per replica, `minReplicas: 0`, `maxReplicas: 6`.
Assumption: traffic for 8 hours on 22 working days (633,600 active seconds) and about 1 million requests a month.

| Item | Calculation | Monthly (USD) |
|---|---|---|
| vCPU-seconds | 0.5 × 633,600 = 316,800; minus 180,000 free = 136,800 × 0.000024 | ≈ 3.30 |
| GiB-seconds | 1 × 633,600 = 633,600; minus 360,000 free = 273,600 × 0.000003 | ≈ 0.80 |
| Requests | 1 M, inside the 2 M free requests | 0.00 |
| Log Analytics | about 1 GB of logs | ≈ 2.30 |
| **Total** | | **≈ 6.40 / month** |

## When each choice wins

1. **Container Apps wins** for this lab-sized model with bursty or daytime-only traffic: it scales to zero, so you pay almost nothing while idle, and there is no cluster to patch; the price is a cold start of a few seconds after idle periods.
2. **AKS wins** when traffic is steady around the clock, or when several services share the cluster, because then the fixed node cost is split and you get full control (Argo CD, HPA tuning, network policies, GPUs, our own Prometheus and Grafana).
3. The break-even is roughly when the Container Apps replicas would be busy most of the day: at about 2 replicas running 24/7 its bill approaches the price of two B2s nodes, and from there AKS is the cheaper and more flexible choice.

---

# Lab 6: serving the LLM

Benchmark: `python -m llm.benchmark`, streaming, 128 output tokens, 2 rounds, concurrency 1 and 4.

| Run | Model | Hardware | Concurrency | TTFT (s) | tok/s per request | total tok/s | Cost per 1M tokens (USD) |
|---|---|---|---|---|---|---|---|
| Laptop (Part 1) | qwen3:4b-instruct | NVIDIA RTX 5070 Laptop GPU, 8 GB | 1 | 0.05 | 60.5 | 56.9 | - (own laptop) |
| Laptop (Part 1) | qwen3:4b-instruct | NVIDIA RTX 5070 Laptop GPU, 8 GB | 4 | 0.11 | 56.2 | 31.9 | - (own laptop) |
| Laptop, CPU only (Part 1, first try) | qwen3:4b-instruct | laptop CPU | 1 | 0.36 | 11.4 | 10.7 | - |
| Laptop, CPU only (Part 1, first try) | qwen3:4b-instruct | laptop CPU | 4 | 0.89 | 8.7 | 23.4 | - |
| **Cloud size (Part 2, Option B)** | qwen2.5:3b | 2 vCPU, 4 GiB (`--cpus 2 --memory 4g`) | 1 | 0.51 | 5.7 | 5.5 | **10.93** |
| **Cloud size (Part 2, Option B)** | qwen2.5:3b | 2 vCPU, 4 GiB | 4 | 1.96 | 3.6 | 11.3 | **5.33** |

Image: `ghcr.io/zaidjarrah122-jpg/ai381-lab2-llm:4725786`, built and pushed by the `llm-image` workflow.

Price used: **0.216 USD per hour**, Azure Container Apps, 2 vCPU and 4 GiB while running.
Cost per 1M tokens = price per hour / (total tok/s x 3600) x 1,000,000,
for example 0.216 / (11.3 x 3600) x 1,000,000 = 5.33 USD.

**Cold start:** the cloud-size container answered `/v1/models` after **5.6 s**; the first question then waits
longer while the model is loaded into memory. Scale to zero costs nothing while idle, but the first
request after an idle period pays this delay.

**What the numbers show:**
- On 2 vCPU the model makes only about 5 tokens per second for one user, about 10x slower than the laptop GPU.
- At concurrency 4 the cloud-size server produces more tokens in total (11.3 vs 5.5 tok/s), so the
  cost per token halves, but each user waits longer (TTFT 0.5 s -> 2.0 s, 5.7 -> 3.6 tok/s): requests share the CPU.
- On the GPU, concurrency 4 did not raise the total (56.9 -> 31.9 tok/s): requests queued instead of running in parallel.

**When a hosted API is cheaper:** a hosted model API charges per token and costs nothing while idle, so for
low or bursty traffic it is cheaper (and faster) than paying 0.216 USD per hour for a 2 vCPU server that makes
5 to 11 tokens per second; running our own server pays off only with steady, high volume, or when the data
must not leave our own infrastructure.
