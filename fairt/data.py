import hashlib, itertools, json, os, random, re

import numpy as np
import torch

CLIENTS = [("A", "wikitext", 0.50, "L"), ("B", "agnews", 0.20, "M"), ("C", "imdb", 0.15, "M"),
           ("D", "yelp", 0.10, "S"), ("E", "gutenberg", 0.05, "S")]

SOURCES = {
    "wikitext": {"ids": [("Salesforce/wikitext", "wikitext-2-raw-v1", "text")], "buffer": 5000, "license": "CC BY-SA 4.0 (dataset card)"},
    "agnews": {"ids": [("fancyzhx/ag_news", None, "text")], "buffer": 5000, "license": "not stated on the dataset card"},
    "imdb": {"ids": [("stanfordnlp/imdb", None, "text")], "buffer": 5000, "license": "listed as other on the dataset card"},
    "yelp": {"ids": [("Yelp/yelp_review_full", None, "text")], "buffer": 5000, "license": "Yelp dataset agreement, check its terms"},
    "gutenberg": {"ids": [("sedthh/gutenberg_english", None, "TEXT")], "buffer": 20, "slice": 30000, "slices": 3,
                  "license": "MIT on the card; Project Gutenberg books, some may be copyrighted outside the US"},
}


def open_source(name, seed):
    from datasets import load_dataset
    last = None
    for hf_id, cfg, col in SOURCES[name]["ids"]:
        try:
            ds = load_dataset(*((hf_id, cfg) if cfg else (hf_id,)), split="train", streaming=True)
            if SOURCES[name]["buffer"]: ds = ds.shuffle(seed=seed, buffer_size=SOURCES[name]["buffer"])
            it = iter(ds); first = next(it)
            return hf_id, col, itertools.chain([first], it)
        except Exception as e:
            last = e
    raise RuntimeError("%s: no candidate loaded (%s)" % (name, last))


def nltk_books():
    import nltk
    nltk.download("gutenberg", quiet=True)
    from nltk.corpus import gutenberg
    for fid in gutenberg.fileids(): yield gutenberg.raw(fid)


def unwrap(t):
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    paras = [" ".join(p.split()) for p in re.split(r"\n{3,}", t)]
    return "\n\n".join(p for p in paras if p)


def iter_texts(name, seed):
    rng = random.Random(seed); cfg = SOURCES[name]
    try:
        used, col, it = open_source(name, seed)
        raw = (r[col] for r in it)
    except RuntimeError:
        if name != "gutenberg": raise
        used, raw = "nltk:gutenberg", nltk_books()

    def gen():
        for t in raw:
            if cfg.get("slice"):
                for _ in range(cfg["slices"]):
                    s = rng.randrange(0, max(1, len(t) - cfg["slice"])); yield unwrap(t[s:s + cfg["slice"]])
                continue
            t = t.strip()
            if t and not (name == "wikitext" and t.startswith("=")): yield t
    return used, gen()


def collect(name, budget, tok, seed):
    used, it = iter_texts(name, seed)
    ids, docs = [], 0
    for t in it:
        ids.extend(tok(t, add_special_tokens=False)["input_ids"]); ids.append(tok.eos_token_id); docs += 1
        if len(ids) >= budget: break
    if len(ids) < budget: print("warning: %s gave only %d of %d tokens" % (name, len(ids), budget), flush=True)
    return ids[:budget], docs, used


def synthetic(i, budget, seed, vocab=50257):
    rng = np.random.default_rng(seed + i)
    pool = rng.choice(vocab, 300, replace=False); w = 1.0 / np.arange(1, 301); w /= w.sum()
    return rng.choice(pool, budget, p=w).tolist(), max(1, budget // 200), "synthetic"


def content_hash(t):
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()[:16]


def build(out_dir, total_tokens, seq_len, test_frac, seed, use_synthetic=False):
    os.makedirs(out_dir, exist_ok=True)
    tok = None
    if not use_synthetic:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("gpt2")
    g = torch.Generator().manual_seed(seed)
    shards, manifest = {}, {"seed": seed, "seq_len": seq_len, "test_frac": test_frac, "total_tokens": total_tokens,
                            "tokenizer": "gpt2", "synthetic": use_synthetic, "clients": []}
    for i, (cid, name, share, tier) in enumerate(CLIENTS):
        budget = int(total_tokens * share)
        ids, docs, used = synthetic(i, budget, seed) if use_synthetic else collect(name, budget, tok, seed)
        nb = len(ids) // seq_len
        blocks = torch.tensor(ids[: nb * seq_len], dtype=torch.int32).view(nb, seq_len)[torch.randperm(nb, generator=g)]
        nt = max(2, int(test_frac * nb))
        shards[cid] = {"train": blocks[nt:].clone(), "test": blocks[:nt].clone()}
        torch.save(shards[cid], os.path.join(out_dir, cid + ".pt"))
        manifest["clients"].append({"id": cid, "source": name, "dataset": used, "license": SOURCES[name]["license"], "share": share, "tier": tier,
                                    "tokens": len(ids), "docs": docs, "blocks": nb, "train_blocks": nb - nt, "test_blocks": nt,
                                    "train_hash": content_hash(shards[cid]["train"]), "test_hash": content_hash(shards[cid]["test"])})
        print("client %s  %-9s %-28s tokens %8d  train %5d  test %4d" % (cid, name, used, len(ids), nb - nt, nt), flush=True)
    k = min(len(s["test"]) for s in shards.values())
    mixed = torch.cat([shards[c]["test"][:k] for c, *_ in CLIENTS])
    torch.save(mixed, os.path.join(out_dir, "mixed.pt"))
    manifest["mixed"] = {"blocks_per_client": k, "total_blocks": len(mixed), "hash": content_hash(mixed)}
    with open(os.path.join(out_dir, "manifest.json"), "w") as f: json.dump(manifest, f, indent=2)
    return manifest


def load_client(data_dir, cid, eval_blocks=128):
    tier = next(t for c, _, _, t in CLIENTS if c == cid)
    s = torch.load(os.path.join(data_dir, cid + ".pt"))
    return {"train": s["train"], "test": s["test"][:eval_blocks], "tier": tier}


def load(data_dir, eval_blocks=128):
    manifest = json.load(open(os.path.join(data_dir, "manifest.json")))
    clients = {}
    for c in manifest["clients"]:
        s = torch.load(os.path.join(data_dir, c["id"] + ".pt"))
        clients[c["id"]] = {"train": s["train"], "test": s["test"][:eval_blocks], "tier": c["tier"], "source": c["source"]}
    return clients, torch.load(os.path.join(data_dir, "mixed.pt")), manifest