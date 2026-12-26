| Model | Rank | Sec/step | Peak VRAM (GB) | Perplexity (global / worst-10%) |
|---|---|---|---|---|
| GPT-2 small (step benchmark) | 4 | 0.156 | 2.18 | - |
| GPT-2 small (step benchmark) | 8 | 0.166 | 2.18 | - |
| GPT-2 small (step benchmark) | 16 | 0.140 | 2.19 | - |
| TinyLlama-1.1B 4-bit NF4 | 4 | 0.532 | 1.40 | - |
| TinyLlama-1.1B 4-bit NF4 | 8 | 0.351 | 1.40 | - |
| TinyLlama-1.1B 4-bit NF4 | 16 | 0.345 | 1.42 | - |
| GPT-2 small, no fine-tuning | - | - | - | 71.10 / 78.91 |
| GPT-2 small, FedAvg | 8 | 0.154 | 2.57 | 35.30 / 43.10 |
| GPT-2 small, FairTune v0 | 8 | 0.135 | 2.57 | 35.57 / 43.56 |

| Client | Tier | Docs | Train blocks | Steps/round | Baseline ppl | FedAvg ppl | FairTune v0 ppl |
|---|---|---|---|---|---|---|---|
| 0 | S | 1271 | 216 | 20 | 78.75 | 43.10 | 43.56 |
| 1 | L | 6098 | 1059 | 100 | 72.33 | 38.97 | 39.21 |
| 2 | M | 5999 | 1053 | 50 | 67.83 | 32.99 | 33.13 |
| 3 | M | 3196 | 568 | 50 | 78.91 | 42.26 | 42.81 |
| 4 | S | 2642 | 476 | 20 | 71.76 | 35.23 | 35.44 |
| 5 | L | 7715 | 1383 | 100 | 72.74 | 35.46 | 35.91 |
| 6 | M | 3283 | 591 | 50 | 66.44 | 31.35 | 31.62 |
| 7 | S | 2108 | 380 | 20 | 68.76 | 31.28 | 31.59 |
| 8 | S | 1894 | 334 | 20 | 74.41 | 35.00 | 35.23 |
| 9 | M | 5794 | 1010 | 50 | 61.02 | 29.91 | 29.90 |

Mean weight of the largest client per round: fedavg 0.20, fairtune 0.17
Seed 1, config hash f04c6bbfcb3e, device NVIDIA GeForce RTX 3050 6GB Laptop GPU
Benchmark seed 0, config hash ca1e61300edc
