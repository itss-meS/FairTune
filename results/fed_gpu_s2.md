| Model | Rank | Sec/step | Peak VRAM (GB) | Perplexity (global / worst-10%) |
|---|---|---|---|---|
| GPT-2 small (step benchmark) | 4 | 0.156 | 2.18 | - |
| GPT-2 small (step benchmark) | 8 | 0.166 | 2.18 | - |
| GPT-2 small (step benchmark) | 16 | 0.140 | 2.19 | - |
| TinyLlama-1.1B 4-bit NF4 | 4 | 0.532 | 1.40 | - |
| TinyLlama-1.1B 4-bit NF4 | 8 | 0.351 | 1.40 | - |
| TinyLlama-1.1B 4-bit NF4 | 16 | 0.345 | 1.42 | - |
| GPT-2 small, no fine-tuning | - | - | - | 70.67 / 77.66 |
| GPT-2 small, FedAvg | 8 | 0.137 | 2.57 | 34.87 / 39.72 |
| GPT-2 small, FairTune v0 | 8 | 0.136 | 2.57 | 34.84 / 39.88 |

| Client | Tier | Docs | Train blocks | Steps/round | Baseline ppl | FedAvg ppl | FairTune v0 ppl |
|---|---|---|---|---|---|---|---|
| 0 | S | 2336 | 407 | 20 | 70.49 | 38.19 | 38.38 |
| 1 | S | 3140 | 566 | 20 | 77.66 | 34.09 | 33.81 |
| 2 | M | 4970 | 874 | 50 | 68.18 | 35.52 | 35.71 |
| 3 | M | 5452 | 977 | 50 | 73.63 | 32.85 | 32.66 |
| 4 | L | 6070 | 1062 | 100 | 64.38 | 32.11 | 32.23 |
| 5 | L | 7998 | 1398 | 100 | 74.73 | 38.23 | 38.53 |
| 6 | M | 3369 | 586 | 50 | 67.12 | 35.76 | 35.90 |
| 7 | S | 1903 | 352 | 20 | 71.70 | 32.68 | 32.11 |
| 8 | S | 623 | 108 | 20 | 76.36 | 39.72 | 39.88 |
| 9 | M | 4139 | 735 | 50 | 63.97 | 30.68 | 30.46 |

Mean weight of the largest client per round: fedavg 0.20, fairtune 0.19
Seed 2, config hash 3ad63ba06327, device NVIDIA GeForce RTX 3050 6GB Laptop GPU
Benchmark seed 0, config hash ca1e61300edc
