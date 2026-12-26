"""Train each client alone on its own data with its tier settings. Usage: python scripts/solo.py --data data --out results/solo.json"""
import argparse, json, os, sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fairt import data, evaluate, trainer
from fairt.logger import RunLog, settings_hash


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--out", default="results/solo.json"); ap.add_argument("--adapters", default="artifacts/solo")
    ap.add_argument("--device", default="auto"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=1, help="local rounds run back to back on the same client")
    ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--batch", type=int, default=4); ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--steps-scale", type=float, default=1.0); ap.add_argument("--eval-blocks", type=int, default=128)
    ap.add_argument("--random-init", action="store_true", help="test only")
    a = ap.parse_args()
    dev = trainer.pick_device(a.device)
    clients, mixed, manifest = data.load(a.data, a.eval_blocks)
    keys = ("rounds", "lr", "batch", "accum", "steps_scale", "eval_blocks", "random_init")
    settings = {k: getattr(a, k) for k in keys}; settings["data_mixed_hash"] = manifest["mixed"]["hash"]
    log = RunLog(os.path.splitext(a.out)[0] + ".jsonl", settings, a.seed)
    res = {"seed": a.seed, "config_hash": settings_hash(settings, a.seed), "settings": settings, "clients": {}}
    if dev == "cuda": res["gpu"] = torch.cuda.get_device_properties(0).name
    for cid, c in clients.items():
        rank, steps = trainer.TIERS[c["tier"]]; steps = max(1, round(steps * a.steps_scale))
        model, params = trainer.build_model(rank, dev, a.seed, a.random_init)
        own = lambda: evaluate.perplexity(model, c["test"], dev)
        before, mixed_before = own(), evaluate.perplexity(model, mixed, dev)
        probe_before = trainer.probe_loss(model, c["train"], dev, seed=a.seed)
        if dev == "cuda": torch.cuda.reset_peak_memory_stats()
        secs = []
        for r in range(a.rounds):
            info = trainer.train_local(model, params, c["train"], steps, dev, a.lr, a.batch, a.accum, a.seed * 1000 + r)
            secs.append(info["seconds"])
        after, mixed_after = own(), evaluate.perplexity(model, mixed, dev)
        probe_after = trainer.probe_loss(model, c["train"], dev, seed=a.seed)
        saved = trainer.save_adapter(trainer.get_state(params), os.path.join(a.adapters, cid + ".safetensors"))
        rec = {"tier": c["tier"], "rank": rank, "steps": steps, "round_seconds": sum(secs) / len(secs), "sec_per_step": sum(secs) / len(secs) / steps,
               "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1e6) if dev == "cuda" else None,
               "own_before": before, "own_after": after, "mixed_before": mixed_before, "mixed_after": mixed_after,
               "probe_before": probe_before, "probe_after": probe_after, "adapter_bytes": saved["bytes"], "adapter_sha256": saved["sha256"]}
        res["clients"][cid] = rec
        log.event("client_solo", client=cid, tier=c["tier"], rank=rank, steps_done=steps * a.rounds, loss_probe=[probe_before, probe_after], bytes=saved["bytes"], sha256=saved["sha256"])
        print(cid, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items() if k != "adapter_sha256"}, flush=True)
        if after >= before: print("WARNING: perplexity did not fall for client %s; check the trainer or learning rate" % cid, flush=True)
        del model, params
        if dev == "cuda": torch.cuda.empty_cache()
    rows = ["| Client | Tier | Rank | Steps/round | Round seconds | Peak VRAM (GB) | Own perplexity before / after | Mixed perplexity before / after |", "|---|---|---|---|---|---|---|---|"]
    for cid, r in res["clients"].items():
        mem = "%.2f" % (r["peak_vram_mb"] / 1000) if r["peak_vram_mb"] else "-"
        rows.append("| %s | %s | %d | %d | %.1f | %s | %.2f / %.2f | %.2f / %.2f |" % (cid, r["tier"], r["rank"], r["steps"], r["round_seconds"], mem, r["own_before"], r["own_after"], r["mixed_before"], r["mixed_after"]))
    rows += ["", "Local rounds per client: %d. Seed %d, config hash %s" % (a.rounds, a.seed, res["config_hash"])]
    res["table"] = "\n".join(rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2); open(os.path.splitext(a.out)[0] + ".md", "w").write(res["table"] + "\n")
    print("\n" + res["table"])


if __name__ == "__main__":
    main()
