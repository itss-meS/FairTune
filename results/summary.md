# GPU Benchmark and Federated Comparison

## Goal

Measure LoRA training-step time and peak GPU memory for GPT-2 small and TinyLlama-1.1B, then compare FedAvg with FairTune v0 on GPU.

## Setup

- **GPU:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (6.4 GB reported by CUDA)
- **LoRA:** ranks 4, 8, and 16; `alpha = 2 × rank`
- **TinyLlama:** 4-bit NF4, batch size 1, sequence length 256, gradient checkpointing enabled
- **Federated run:** GPT-2 small, 10 clients, Dirichlet split `α = 0.5`, AG News (40,000 samples), 10 rounds, rank 8, batch size 4, sequence length 256
- **Federated evaluation:** global and worst-10% client perplexity, evaluated on up to 64 blocks per client

## Step-time and memory results

Perplexity is not applicable to these isolated step benchmarks; the federated perplexity comparison is shown below.

| Model | Rank | Sec/step | Peak VRAM (GB) | Perplexity (global / worst-10%) |
|---|---:|---:|---:|---|
| GPT-2 small | 4 | 0.156 | 2.18 | N/A — step benchmark |
| GPT-2 small | 8 | 0.166 | 2.18 | N/A — step benchmark |
| GPT-2 small | 16 | 0.140 | 2.19 | N/A — step benchmark |
| TinyLlama-1.1B 4-bit NF4 | 4 | 0.532 | 1.40 | N/A — step benchmark |
| TinyLlama-1.1B 4-bit NF4 | 8 | 0.351 | 1.40 | N/A — step benchmark |
| TinyLlama-1.1B 4-bit NF4 | 16 | 0.345 | 1.42 | N/A — step benchmark |

## FedAvg vs FairTune v0

| Model | Rank | Sec/step | Peak VRAM (GB) | Perplexity (global / worst-10%) |
|---|---:|---:|---:|---:|
| GPT-2 small, no fine-tuning | — | — | — | 69.56 / 74.60 |
| GPT-2 small, FedAvg | 8 | 0.166 | 2.57 | 33.62 / 38.89 |
| GPT-2 small, FairTune v0 | 8 | 0.139 | 2.57 | 33.90 / 39.48 |

FairTune v0 reduced mean largest-client aggregation weight from **0.2867** to **0.1948** and ran at approximately **16.6% fewer seconds per step** than FedAvg. Its final global and worst-10% perplexities were slightly higher (worse) by **0.28** and **0.60**, respectively. Both methods reduced perplexity substantially from the no-fine-tuning baseline.

## Reproducibility

| Run | Seed | Config hash |
|---|---:|---|
| Step benchmarks | 0 | `ca1e61300edc` |
| Federated comparison | 0 | `f8a55d712683` |

The recorded environment and complete per-client results are in [`bench_gpu.json`](bench_gpu.json) and [`fed_gpu.json`](fed_gpu.json). The FedAvg/FairTune comparison was run for GPT-2 small at rank 8; TinyLlama results are step benchmarks only. Results use a single seed.
