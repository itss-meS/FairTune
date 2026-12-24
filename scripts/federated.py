"""FairTune weeks 1-2, task 3: FedAvg vs FairTune v0 on GPT-2 LoRA with Dirichlet clients.
Usage: python scripts/federated.py --label gpu-laptop --out results/fed_gpu.json --bench results/bench_gpu.json"""
import argparse, hashlib, json, math, os, sys, time

import numpy as np
import torch
import torch.nn.functional as F

TIERS = {"L": 100, "M": 50, "S": 20}
VOCAB = 50257


def sync(dev):
    if dev == "cuda": torch.cuda.synchronize()


def autocast(dev):
    return torch.autocast(dev, dtype=torch.float16, enabled=(dev == "cuda"))


def get_docs(a):
    if a.data == "synthetic":
        rng = np.random.default_rng(a.seed)
        pools = [rng.choice(VOCAB, 300, replace=False) for _ in range(4)]
        w = 1.0 / np.arange(1, 301); w /= w.sum()
        labels = rng.integers(0, 4, a.samples)
        return [rng.choice(pools[c], a.seq_len, p=w).tolist() for c in labels], labels
    from datasets import load_dataset
    from transformers import AutoTokenizer
    ds = load_dataset("fancyzhx/ag_news", split="train").shuffle(seed=a.seed).select(range(a.samples))
    tok = AutoTokenizer.from_pretrained("gpt2")
    ids = [tok(text, add_special_tokens=False)["input_ids"] for text in ds["text"]]
    return [x + [tok.eos_token_id] for x in ids], np.array(ds["label"])


def dirichlet_split(labels, n, alpha, min_docs, seed):
    rng = np.random.default_rng(seed)
    for _ in range(2000):
        idx = [[] for _ in range(n)]
        for c in np.unique(labels):
            ids = rng.permutation(np.where(labels == c)[0])
            cuts = (np.cumsum(rng.dirichlet([alpha] * n)) * len(ids)).astype(int)[:-1]
            for i, part in enumerate(np.split(ids, cuts)): idx[i] += part.tolist()
        if min(map(len, idx)) >= min_docs: return idx
    sys.exit("could not satisfy --min-docs; lower it or raise --samples")


def build_clients(docs, labels, idx, a):
    g = torch.Generator().manual_seed(a.seed)
    clients = []
    for ids in idx:
        stream = torch.tensor([t for i in ids for t in docs[i]], dtype=torch.long)
        nb = len(stream) // a.seq_len
        blocks = stream[: nb * a.seq_len].view(nb, a.seq_len)[torch.randperm(nb, generator=g)]
        nt = max(2, int(a.test_frac * nb))
        mix = np.bincount(labels[ids], minlength=int(labels.max()) + 1)
        clients.append({"docs": len(ids), "class_mix": (mix / mix.sum()).round(3).tolist(),
                        "test": blocks[:nt][: a.eval_blocks], "train": blocks[nt:]})
    order = sorted(range(len(clients)), key=lambda i: -len(clients[i]["train"]))
    nl, nm = max(1, round(0.2 * len(order))), max(1, round(0.4 * len(order)))
    for pos, i in enumerate(order):
        t = "L" if pos < nl else "M" if pos < nl + nm else "S"
        clients[i]["tier"] = t; clients[i]["steps"] = max(1, round(TIERS[t] * a.steps_scale))
    return clients


def build_model(a, dev):
    from transformers import GPT2Config, GPT2LMHeadModel
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(a.seed)
    base = GPT2LMHeadModel(GPT2Config()) if a.random_init else GPT2LMHeadModel.from_pretrained("gpt2")
    cfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, fan_in_fan_out=True,
                     target_modules=r".*\.attn\.(c_attn|c_proj)", task_type="CAUSAL_LM")
    model = get_peft_model(base, cfg).to(dev)
    return model, {n: p for n, p in model.named_parameters() if p.requires_grad}


def load_state(params, state):
    for n, p in params.items(): p.data.copy_(state[n])


def local_train(model, params, gstate, blocks, steps, a, dev, gen):
    load_state(params, gstate)
    opt = torch.optim.AdamW(list(params.values()), lr=a.lr, weight_decay=0.0)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=(dev == "cuda"))
    model.train()
    for _ in range(steps):
        x = blocks[torch.randint(0, len(blocks), (a.batch,), generator=gen)].to(dev)
        with autocast(dev): loss = model(input_ids=x, labels=x).loss
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    return {n: p.detach().cpu().clone() for n, p in params.items()}


def aggregate(method, g, results, a):
    ns = np.array([r[0] for r in results], float); taus = np.array([r[1] for r in results], float)
    if method == "fedavg":
        p = ns / ns.sum()
        return {k: sum(float(p[i]) * results[i][2][k] for i in range(len(results))) for k in g}, p
    w = np.minimum(ns, a.cap * np.median(ns)); p = w / w.sum()
    tau_eff = float((p * taus).sum())
    return {k: g[k] + tau_eff * sum(float(p[i] / taus[i]) * (results[i][2][k] - g[k]) for i in range(len(results))) for k in g}, p


@torch.no_grad()
def evaluate(model, params, state, clients, a, dev):
    load_state(params, state); model.eval()
    losses = []
    for cl in clients:
        tot, cnt = 0.0, 0
        for i in range(0, len(cl["test"]), 16):
            x = cl["test"][i:i + 16].to(dev)
            with autocast(dev): logits = model(input_ids=x).logits
            tot += F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="sum").item()
            cnt += x[:, 1:].numel()
        losses.append(tot / cnt)
    ppl = [math.exp(l) for l in losses]
    k = max(1, math.ceil(0.1 * len(ppl)))
    return {"global_ppl": math.exp(float(np.mean(losses))), "worst10_ppl": float(np.mean(sorted(ppl, reverse=True)[:k])),
            "gap_ppl": max(ppl) - min(ppl), "per_client_ppl": ppl}


def run_method(method, model, params, init, clients, parts, a, dev):
    g = {k: v.clone() for k, v in init.items()}
    hist, train_s, steps_total, tops = [], 0.0, 0, []
    if dev == "cuda": torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for r in range(1, a.rounds + 1):
        res = []
        for c in parts[r - 1]:
            cl = clients[c]; gen = torch.Generator().manual_seed(a.seed * 1000003 + r * 1000 + c)
            sync(dev); t = time.perf_counter()
            st = local_train(model, params, g, cl["train"], cl["steps"], a, dev, gen)
            sync(dev); train_s += time.perf_counter() - t; steps_total += cl["steps"]
            res.append((len(cl["train"]), cl["steps"], st))
        g, p = aggregate(method, g, res, a); tops.append(float(p.max()))
        ev = evaluate(model, params, g, clients, a, dev); ev["round"] = r; hist.append(ev)
        print("%s round %d/%d  global %.2f  worst10 %.2f  gap %.2f  top weight %.2f  (%.0fs)" %
              (method, r, a.rounds, ev["global_ppl"], ev["worst10_ppl"], ev["gap_ppl"], tops[-1], time.time() - t0), flush=True)
    return {"history": hist, "final": hist[-1], "sec_per_step": round(train_s / steps_total, 4), "local_steps": steps_total,
            "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1e6) if dev == "cuda" else None,
            "mean_top_weight": round(float(np.mean(tops)), 4), "wall_seconds": round(time.time() - t0, 1)}


def make_table(res, bench):
    rows = ["| Model | Rank | Sec/step | Peak VRAM (GB) | Perplexity (global / worst-10%) |", "|---|---|---|---|---|"]
    if bench:
        for r in bench.get("ranks", []):
            mem = "%.2f" % (r["peak_gpu_mb"] / 1000) if r.get("peak_gpu_mb") else "-"
            rows.append("| GPT-2 small (step benchmark) | %d | %.3f | %s | - |" % (r["rank"], r["sec_per_step_mean"], mem))
        tl = bench.get("tinyllama_4bit") or {}
        for r in tl.get("ranks", []):
            rows.append("| TinyLlama-1.1B 4-bit NF4 | %d | %.3f | %.2f | - |" % (r["rank"], r["sec_per_step"], r["peak_vram_mb"] / 1000))
        if tl.get("error"): rows.append("| TinyLlama-1.1B 4-bit NF4 | - | failed | - | %s |" % tl["error"][:70].replace("|", "/"))
    b = res["baseline"]
    rows.append("| GPT-2 small, no fine-tuning | - | - | - | %.2f / %.2f |" % (b["global_ppl"], b["worst10_ppl"]))
    for m, name in (("fedavg", "GPT-2 small, FedAvg"), ("fairtune", "GPT-2 small, FairTune v0")):
        if m in res["methods"]:
            r = res["methods"][m]; f = r["final"]
            mem = "%.2f" % (r["peak_vram_mb"] / 1000) if r["peak_vram_mb"] else "-"
            rows.append("| %s | %d | %.3f | %s | %.2f / %.2f |" % (name, res["settings"]["rank"], r["sec_per_step"], mem, f["global_ppl"], f["worst10_ppl"]))
    rows += ["", "| Client | Tier | Docs | Train blocks | Steps/round | Baseline ppl | FedAvg ppl | FairTune v0 ppl |", "|---|---|---|---|---|---|---|---|"]
    for i, c in enumerate(res["clients"]):
        cell = lambda m: "%.2f" % res["methods"][m]["final"]["per_client_ppl"][i] if m in res["methods"] else "-"
        rows.append("| %d | %s | %d | %d | %d | %.2f | %s | %s |" % (i, c["tier"], c["docs"], c["train_blocks"], c["steps"], b["per_client_ppl"][i], cell("fedavg"), cell("fairtune")))
    rows += ["", "Mean weight of the largest client per round: " + ", ".join("%s %.2f" % (m, r["mean_top_weight"]) for m, r in res["methods"].items()),
             "Seed %d, config hash %s, device %s" % (res["seed"], res["config_hash"], res["environment"].get("gpu", "cpu"))]
    if bench: rows.append("Benchmark seed %s, config hash %s" % (bench.get("seed"), bench.get("config_hash")))
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True); ap.add_argument("--out", default=None); ap.add_argument("--bench", default=None)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"]); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="agnews", choices=["agnews", "synthetic"]); ap.add_argument("--samples", type=int, default=40000)
    ap.add_argument("--clients", type=int, default=10); ap.add_argument("--alpha", type=float, default=0.5); ap.add_argument("--min-docs", type=int, default=None)
    ap.add_argument("--rounds", type=int, default=10); ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--batch", type=int, default=4); ap.add_argument("--seq-len", type=int, default=256); ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--steps-scale", type=float, default=1.0); ap.add_argument("--cap", type=float, default=2.0)
    ap.add_argument("--dropout", type=float, default=0.0); ap.add_argument("--test-frac", type=float, default=0.15); ap.add_argument("--eval-blocks", type=int, default=64)
    ap.add_argument("--methods", default="fedavg,fairtune")
    ap.add_argument("--random-init", action="store_true", help="test only")
    a = ap.parse_args()
    if a.min_docs is None: a.min_docs = 500 if a.data == "agnews" else 20
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    if dev == "cuda" and not torch.cuda.is_available(): sys.exit("CUDA requested but not available")
    keys = ("data", "samples", "clients", "alpha", "min_docs", "rounds", "rank", "batch", "seq_len", "lr", "steps_scale", "cap", "dropout", "test_frac", "eval_blocks", "methods", "random_init")
    settings = {k: getattr(a, k) for k in keys}
    res = {"label": a.label, "seed": a.seed, "settings": settings,
           "config_hash": hashlib.sha256(json.dumps([settings, a.seed], sort_keys=True).encode()).hexdigest()[:12]}
    res["environment"] = {"torch": torch.__version__, "device_used": dev}
    if dev == "cuda":
        p = torch.cuda.get_device_properties(0); res["environment"].update({"gpu": p.name, "vram_gb": round(p.total_memory / 1e9, 1)})
    print("environment:", res["environment"], flush=True)
    np.random.seed(a.seed); torch.manual_seed(a.seed)
    docs, labels = get_docs(a)
    idx = dirichlet_split(labels, a.clients, a.alpha, a.min_docs, a.seed)
    clients = build_clients(docs, labels, idx, a)
    res["clients"] = [{"tier": c["tier"], "docs": c["docs"], "train_blocks": len(c["train"]), "test_blocks": len(c["test"]),
                       "steps": c["steps"], "class_mix": c["class_mix"]} for c in clients]
    for i, c in enumerate(res["clients"]): print("client", i, c, flush=True)
    model, params = build_model(a, dev)
    init = {n: p.detach().cpu().clone() for n, p in params.items()}
    rng = np.random.default_rng(a.seed + 1); parts = []
    for _ in range(a.rounds):
        keep = [c for c in range(a.clients) if rng.random() >= a.dropout]
        parts.append(keep or [int(rng.integers(a.clients))])
    res["baseline"] = evaluate(model, params, init, clients, a, dev)
    print("baseline  global %.2f  worst10 %.2f" % (res["baseline"]["global_ppl"], res["baseline"]["worst10_ppl"]), flush=True)
    res["methods"] = {}
    for m in a.methods.split(","):
        res["methods"][m] = run_method(m, model, params, init, clients, parts, a, dev)
    bench = None
    if a.bench and os.path.exists(a.bench): bench = json.load(open(a.bench))
    res["table"] = make_table(res, bench)
    if a.out:
        open(a.out, "w").write(json.dumps(res, indent=2)); open(os.path.splitext(a.out)[0] + ".md", "w").write(res["table"] + "\n")
    print("\n" + res["table"])


if __name__ == "__main__":
    main()