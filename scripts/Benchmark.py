"""FairTune step-time and memory benchmark. Usage: python scripts/benchmark.py --label NAME --out results/NAME.json [--device cpu] [--tinyllama] [--quick]"""
import argparse, copy, gc, hashlib, json, os, platform, statistics, sys, tempfile, threading, time

import psutil
import torch

TIERS = {"L": (16, 100), "M": (8, 50), "S": (4, 20)}
RANKS = (4, 8, 16)
VOCAB = 50257


def is_oom(e):
    return isinstance(e, getattr(torch.cuda, "OutOfMemoryError", ())) or "out of memory" in str(e).lower()


class RssPeak:
    def __init__(self):
        self.proc = psutil.Process(os.getpid()); self.peak = 0; self._stop = False
        self.t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop:
            self.peak = max(self.peak, self.proc.memory_info().rss); time.sleep(0.05)

    def __enter__(self): self.peak = self.proc.memory_info().rss; self.t.start(); return self
    def __exit__(self, *a): self._stop = True; self.t.join()


def sync(dev):
    if dev == "cuda": torch.cuda.synchronize()


def env_info(dev):
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__,
            "cpu": platform.processor() or "unknown", "cpu_cores_logical": psutil.cpu_count(), "cpu_cores_physical": psutil.cpu_count(logical=False),
            "ram_gb": round(psutil.virtual_memory().total / 1e9, 1), "device_used": dev}
    try:
        import transformers, peft
        info["transformers"] = transformers.__version__; info["peft"] = peft.__version__
    except Exception as e:
        info["import_error"] = str(e)
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update({"gpu": p.name, "vram_gb": round(p.total_memory / 1e9, 1), "cuda": torch.version.cuda})
    return info


def load_base(random_init):
    from transformers import GPT2Config, GPT2LMHeadModel
    t = time.time()
    model = GPT2LMHeadModel(GPT2Config()) if random_init else GPT2LMHeadModel.from_pretrained("gpt2")
    return model, round(time.time() - t, 2)


def add_lora(base, rank):
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0, fan_in_fan_out=True,
                     target_modules=r".*\.attn\.(c_attn|c_proj)", task_type="CAUSAL_LM")
    return get_peft_model(copy.deepcopy(base), cfg)


def trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class Trainer:
    def __init__(self, model, dev, move=True):
        self.dev = dev; self.model = model.to(dev) if move else model; self.model.train()
        self.vocab = getattr(model.config, "vocab_size", VOCAB)
        self.opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.0)
        try:
            self.scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))
        except (AttributeError, TypeError):
            self.scaler = torch.cuda.amp.GradScaler(enabled=(dev == "cuda"))

    def step(self, batch, seq):
        x = torch.randint(0, self.vocab, (batch, seq), device=self.dev)
        with torch.autocast(self.dev, dtype=torch.float16, enabled=(self.dev == "cuda")):
            loss = self.model(input_ids=x, labels=x).loss
        self.opt.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward(); self.scaler.step(self.opt); self.scaler.update()
        return loss.item()


def free(*objs):
    for o in objs: del o
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()


def time_steps(tr, n, batch, seq, dev):
    sync(dev); t = time.perf_counter()
    for _ in range(n): tr.step(batch, seq)
    sync(dev); return time.perf_counter() - t


def bench_rank(base, rank, a, dev):
    model = add_lora(base, rank); tr = Trainer(model, dev)
    for _ in range(a.warmup): tr.step(a.batch, a.seq_len)
    if dev == "cuda": torch.cuda.reset_peak_memory_stats()
    with RssPeak() as rss:
        reps = [time_steps(tr, a.steps, a.batch, a.seq_len, dev) / a.steps for _ in range(a.repeats)]
    out = {"rank": rank, "trainable_params": trainable(model), "sec_per_step_mean": round(statistics.mean(reps), 4),
           "sec_per_step_repeats": [round(r, 4) for r in reps]}
    out["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 1e6) if dev == "cuda" else None
    out["peak_process_ram_mb"] = round(rss.peak / 1e6)
    free(tr, model); return out


def probe_batch(base, a, dev):
    model = add_lora(base, 8); tr = Trainer(model, dev); best = 0; b = 1; note = ""
    ram = psutil.virtual_memory().total
    while b <= a.max_batch:
        try:
            tr.step(b, a.seq_len); sync(dev); best = b
            if dev == "cpu" and psutil.Process(os.getpid()).memory_info().rss > 0.7 * ram:
                note = "stopped at 70 percent of RAM"; break
            b *= 2
        except Exception as e:
            if is_oom(e): note = "out of memory at batch %d" % b; break
            raise
    free(tr, model)
    if not note and best >= a.max_batch: note = "reached probe limit %d" % a.max_batch
    return {"largest_micro_batch": best, "seq_len": a.seq_len, "note": note}


def adapter_size(base, rank=8):
    from safetensors.torch import save_file
    model = add_lora(base, rank)
    sd = {k: v.detach().half().contiguous() for k, v in model.state_dict().items() if "lora_" in k}
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "adapter.safetensors"); save_file(sd, path)
        return {"rank": rank, "params": sum(v.numel() for v in sd.values()), "file_mb_fp16": round(os.path.getsize(path) / 1e6, 3)}


def bench_rounds(base, a, dev):
    res = {}
    for tier, (rank, steps) in TIERS.items():
        n = max(1, int(round(steps * a.round_scale)))
        model = add_lora(base, rank); tr = Trainer(model, dev)
        for _ in range(a.warmup): tr.step(a.batch, a.seq_len)
        sec = time_steps(tr, n, a.batch, a.seq_len, dev)
        res[tier] = {"rank": rank, "steps_run": n, "steps_planned": steps, "round_seconds": round(sec, 2), "sec_per_step": round(sec / n, 4)}
        free(tr, model)
    return res


def check_tinyllama(a):
    if not torch.cuda.is_available(): return {"loads": False, "error": "no GPU"}
    out = {"loads": False, "batch": 1, "seq_len": a.seq_len, "steps_timed": a.tl_steps, "ranks": []}
    try:
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        for r in RANKS:
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            m = AutoModelForCausalLM.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0", quantization_config=cfg, device_map={"": 0})
            m = prepare_model_for_kbit_training(m, use_gradient_checkpointing=True)
            m = get_peft_model(m, LoraConfig(r=r, lora_alpha=2 * r, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
            tr = Trainer(m, "cuda", move=False)
            for _ in range(a.warmup): tr.step(1, a.seq_len)
            sec = time_steps(tr, a.tl_steps, 1, a.seq_len, "cuda") / a.tl_steps
            out["ranks"].append({"rank": r, "sec_per_step": round(sec, 4), "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1e6), "trainable_params": trainable(m)})
            print("tinyllama rank", r, out["ranks"][-1], flush=True)
            tr = m = None; gc.collect(); torch.cuda.empty_cache()
        out["loads"] = True
    except Exception as e:
        out["error"] = "%s: %s" % (type(e).__name__, str(e)[:300])
    return out


def make_table(res):
    cuda = "gpu" in res["environment"]
    rows = ["| Model | Rank | Sec/step | Peak VRAM (GB) | Perplexity (global / worst-10%) |", "|---|---|---|---|---|"]
    for r in res["ranks"]:
        mem = "%.2f" % (r["peak_gpu_mb"] / 1000) if r["peak_gpu_mb"] is not None else "CPU run, RAM %.2f GB" % (r["peak_process_ram_mb"] / 1000)
        rows.append("| GPT-2 small | %d | %.3f | %s | pending (FedAvg vs FairTune run) |" % (r["rank"], r["sec_per_step_mean"], mem))
    tl = res.get("tinyllama_4bit")
    if tl:
        for r in tl.get("ranks", []):
            rows.append("| TinyLlama-1.1B 4-bit | %d | %.3f | %.2f | pending (FedAvg vs FairTune run) |" % (r["rank"], r["sec_per_step"], r["peak_vram_mb"] / 1000))
        if tl.get("error"): rows.append("| TinyLlama-1.1B 4-bit | - | failed | - | %s |" % tl["error"][:80].replace("|", "/"))
    rows.append("")
    rows.append("seed %s, config hash %s, device %s" % (res["seed"], res["config_hash"], res["environment"].get("gpu", "cpu")))
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True); ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--steps", type=int, default=20); ap.add_argument("--warmup", type=int, default=3); ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4); ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--round-scale", type=float, default=1.0, help="scale tier step counts, e.g. 0.2 on CPU")
    ap.add_argument("--max-batch", type=int, default=None, help="largest batch to probe")
    ap.add_argument("--tinyllama", action="store_true"); ap.add_argument("--skip-rounds", action="store_true")
    ap.add_argument("--tl-steps", type=int, default=5); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--random-init", action="store_true", help="test only: random weights, no download")
    ap.add_argument("--quick", action="store_true", help="short check run, not for results")
    a = ap.parse_args()
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    if a.device == "cuda" and not torch.cuda.is_available(): sys.exit("CUDA requested but not available")
    if a.max_batch is None: a.max_batch = 64 if dev == "cuda" else 8
    if a.quick: a.steps, a.repeats, a.round_scale, a.max_batch = 3, 1, 0.05, min(a.max_batch, 4)
    torch.manual_seed(a.seed)
    res = {"label": a.label, "seed": a.seed, "settings": {k: getattr(a, k) for k in ("steps", "warmup", "repeats", "batch", "seq_len", "round_scale", "max_batch", "tl_steps", "tinyllama", "quick", "random_init")}}
    res["config_hash"] = hashlib.sha256(json.dumps([res["settings"], a.seed], sort_keys=True).encode()).hexdigest()[:12]
    res["environment"] = env_info(dev); print("environment:", json.dumps(res["environment"]), flush=True)
    base, load_s = load_base(a.random_init); res["gpt2"] = {"loads": True, "load_seconds": load_s, "parameters": sum(p.numel() for p in base.parameters())}
    if not a.random_init:
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained("gpt2"); b = base.to(dev).eval()
            ids = tok("The weather today is", return_tensors="pt").input_ids.to(dev)
            with torch.no_grad(): out = b.generate(ids, max_new_tokens=15, do_sample=False, pad_token_id=tok.eos_token_id)
            res["gpt2"]["sample"] = tok.decode(out[0]); base = base.cpu()
        except Exception as e:
            res["gpt2"]["generation_error"] = str(e)[:200]
    print("gpt2 loaded", flush=True)
    res["adapter_rank8"] = adapter_size(base); print("adapter:", res["adapter_rank8"], flush=True)
    res["ranks"] = []
    for r in RANKS:
        res["ranks"].append(bench_rank(base, r, a, dev)); print("rank", r, res["ranks"][-1], flush=True)
    res["largest_batch"] = probe_batch(base, a, dev); print("batch probe:", res["largest_batch"], flush=True)
    if not a.skip_rounds:
        res["local_rounds"] = bench_rounds(base, a, dev); print("rounds:", res["local_rounds"], flush=True)
    if a.tinyllama: res["tinyllama_4bit"] = check_tinyllama(a); print("tinyllama:", res["tinyllama_4bit"], flush=True)
    res["table"] = make_table(res)
    text = json.dumps(res, indent=2)
    if a.out:
        open(a.out, "w").write(text); open(os.path.splitext(a.out)[0] + ".md", "w").write(res["table"] + "\n")
    print("\n" + res["table"])
    print("\n===== COPY EVERYTHING BELOW THIS LINE AND PASTE IT TO CLAUDE =====\n" + text)


if __name__ == "__main__":
    main()