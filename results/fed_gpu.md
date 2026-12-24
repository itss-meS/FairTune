| Model | Rank | Sec/step | Peak VRAM (GB) | Perplexity (global / worst-10%) |
|---|---|---|---|---|
| GPT-2 small (step benchmark) | 4 | 0.156 | 2.18 | - |
| GPT-2 small (step benchmark) | 8 | 0.166 | 2.18 | - |
| GPT-2 small (step benchmark) | 16 | 0.140 | 2.19 | - |
| TinyLlama-1.1B 4-bit NF4 | 4 | 0.532 | 1.40 | - |
| TinyLlama-1.1B 4-bit NF4 | 8 | 0.351 | 1.40 | - |
| TinyLlama-1.1B 4-bit NF4 | 16 | 0.345 | 1.42 | - |
| GPT-2 small, no fine-tuning | - | - | - | 69.56 / 74.60 |
| GPT-2 small, FedAvg | 8 | 0.166 | 2.57 | 33.62 / 38.89 |
| GPT-2 small, FairTune v0 | 8 | 0.139 | 2.57 | 33.90 / 39.48 |

| Client | Tier | Docs | Train blocks | Steps/round | Baseline ppl | FedAvg ppl | FairTune v0 ppl |
|---|---|---|---|---|---|---|---|
| 0 | M | 4669 | 811 | 50 | 74.60 | 38.89 | 39.48 |
| 1 | S | 866 | 153 | 20 | 73.51 | 33.31 | 33.61 |
| 2 | M | 4969 | 912 | 50 | 74.35 | 31.47 | 31.78 |
| 3 | S | 1024 | 181 | 20 | 67.98 | 37.08 | 37.42 |
| 4 | M | 3774 | 659 | 50 | 62.72 | 30.42 | 30.43 |
| 5 | S | 2900 | 505 | 20 | 60.94 | 31.62 | 31.62 |
| 6 | L | 11719 | 2023 | 100 | 72.79 | 38.02 | 38.66 |
| 7 | S | 746 | 136 | 20 | 73.21 | 32.64 | 32.96 |
| 8 | M | 3202 | 559 | 50 | 66.69 | 32.82 | 32.97 |
| 9 | L | 6131 | 1117 | 100 | 70.48 | 31.16 | 31.38 |

Mean weight of the largest client per round: fedavg 0.29, fairtune 0.19
Seed 0, config hash f8a55d712683, device NVIDIA GeForce RTX 3050 6GB Laptop GPU
Benchmark seed 0, config hash ca1e61300edc
