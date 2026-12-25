import math
from contextlib import nullcontext

import torch
import torch.nn.functional as F


def autocast(dev):
    return torch.autocast(dev, dtype=torch.float16, enabled=(dev == "cuda"))


@torch.no_grad()
def mean_loss(model, blocks, dev, batch=16):
    was = model.training; model.eval()
    tot, cnt = 0.0, 0
    for i in range(0, len(blocks), batch):
        x = blocks[i:i + batch].long().to(dev)
        with autocast(dev): logits = model(input_ids=x).logits
        tot += F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="sum").item()
        cnt += x[:, 1:].numel()
    model.train(was)
    return tot / cnt


def perplexity(model, blocks, dev, batch=16):
    return math.exp(mean_loss(model, blocks, dev, batch))


def score(model, tests, mixed, dev, base=False):
    ctx = model.disable_adapter() if base else nullcontext()
    with ctx:
        out = {name: perplexity(model, blocks, dev) for name, blocks in tests.items()}
        out["mixed"] = perplexity(model, mixed, dev)
    return out
