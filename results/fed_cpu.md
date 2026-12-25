| Model | Rank | Sec/step | Peak VRAM (GB) | Perplexity (global / worst-10%) |
|---|---|---|---|---|
| GPT-2 small (step benchmark) | 4 | 2.624 | - | - |
| GPT-2 small (step benchmark) | 8 | 2.796 | - | - |
| GPT-2 small (step benchmark) | 16 | 2.640 | - | - |
| GPT-2 small, no fine-tuning | - | - | - | 69.83 / 74.49 |
| GPT-2 small, FedAvg | 8 | 2.654 | - | 55.72 / 59.13 |
| GPT-2 small, FairTune v0 | 8 | 2.672 | - | 55.93 / 59.39 |

| Client | Tier | Docs | Train blocks | Steps/round | Baseline ppl | FedAvg ppl | FairTune v0 ppl |
|---|---|---|---|---|---|---|---|
| 0 | M | 1566 | 272 | 10 | 68.27 | 56.15 | 56.27 |
| 1 | S | 1108 | 197 | 4 | 72.54 | 57.12 | 57.41 |
| 2 | M | 2269 | 405 | 10 | 64.48 | 50.82 | 51.02 |
| 3 | L | 3057 | 539 | 20 | 74.49 | 59.13 | 59.39 |

Mean weight of the largest client per round: fedavg 0.38, fairtune 0.38
Seed 0, config hash af95bf10c331, device cpu
Benchmark seed 0, config hash c9cbe123902f
