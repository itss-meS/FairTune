import hashlib, os, time

import torch

from .evaluate import autocast, mean_loss

TIERS = {"S": (4, 20), "M": (8, 50), "L": (16, 100)}


def pick_device(pref="auto"):
    if pref == "auto": return "cuda" if torch.cuda.is_available() else "cpu"
    if pref == "cuda" and not torch.cuda.is_available(): raise SystemExit("CUDA requested but not available")
    return pref


def sync(dev):
    if dev == "cuda": torch.cuda.synchronize()


def build_model(rank, dev, seed=0, random_init=False):
    from transformers import GPT2Config, GPT2LMHeadModel
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(seed)
    base = GPT2LMHeadModel(GPT2Config()) if random_init else GPT2LMHeadModel.from_pretrained("gpt2")
    cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0, fan_in_fan_out=True,
                     target_modules=r".*\.attn\.(c_attn|c_proj)", task_type="CAUSAL_LM")
    model = get_peft_model(base, cfg).to(dev)
    return model, {n: p for n, p in model.named_parameters() if p.requires_grad}


def get_state(params):
    return {n: p.detach().cpu().clone() for n, p in params.items()}


def load_state(params, state):
    for n, p in params.items(): p.data.copy_(state[n])


def probe_loss(model, blocks, dev, n=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return mean_loss(model, blocks[torch.randperm(len(blocks), generator=g)[:n]], dev, batch=8)


def train_local(model, params, blocks, steps, dev, lr=2e-4, batch=4, accum=1, seed=0):
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=(dev == "cuda"))
    opt = torch.optim.AdamW(list(params.values()), lr=lr, weight_decay=0.0)
    gen = torch.Generator().manual_seed(seed)
    model.train(); last = float("nan")
    sync(dev); t = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            x = blocks[torch.randint(0, len(blocks), (batch,), generator=gen)].long().to(dev)
            with autocast(dev): loss = model(input_ids=x, labels=x).loss / accum
            scaler.scale(loss).backward(); last = loss.item() * accum
        scaler.step(opt); scaler.update()
    sync(dev); sec = time.perf_counter() - t
    return {"steps": steps, "seconds": sec, "sec_per_step": sec / max(steps, 1), "last_loss": last}


def save_adapter(state, path):
    from safetensors.torch import save_file
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    save_file({k: v.half().contiguous() for k, v in state.items()}, path)
    with open(path, "rb") as f: digest = hashlib.sha256(f.read()).hexdigest()
    return {"path": path, "bytes": os.path.getsize(path), "sha256": digest}
