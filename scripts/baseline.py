"""Score plain GPT-2 on every client test set and the mixed set. Usage: python scripts/baseline.py --data data --out results/baseline.json"""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fairt import data, evaluate, trainer
from fairt.logger import RunLog, settings_hash


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--out", default="results/baseline.json")
    ap.add_argument("--device", default="auto"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-blocks", type=int, default=128); ap.add_argument("--random-init", action="store_true", help="test only")
    a = ap.parse_args()
    dev = trainer.pick_device(a.device)
    clients, mixed, manifest = data.load(a.data, a.eval_blocks)
    settings = {"data": a.data, "eval_blocks": a.eval_blocks, "random_init": a.random_init, "manifest_mixed": manifest["mixed"]["hash"]}
    log = RunLog(os.path.splitext(a.out)[0] + ".jsonl", settings, a.seed)
    model, _ = trainer.build_model(8, dev, a.seed, a.random_init)
    ppl = evaluate.score(model, {c: v["test"] for c, v in clients.items()}, mixed, dev, base=True)
    res = {"seed": a.seed, "config_hash": settings_hash(settings, a.seed), "settings": settings, "perplexity": ppl, "test_blocks": {c: len(v["test"]) for c, v in clients.items()}}
    rows = ["| Client | Source | Test blocks | Plain GPT-2 perplexity |", "|---|---|---|---|"]
    for c, v in clients.items(): rows.append("| %s | %s | %d | %.2f |" % (c, v["source"], len(v["test"]), ppl[c]))
    rows.append("| Mixed | all five, %d blocks each | %d | %.2f |" % (manifest["mixed"]["blocks_per_client"], manifest["mixed"]["total_blocks"], ppl["mixed"]))
    rows += ["", "Seed %d, config hash %s" % (a.seed, res["config_hash"])]
    res["table"] = "\n".join(rows)
    log.event("baseline", perplexity=ppl)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2); open(os.path.splitext(a.out)[0] + ".md", "w").write(res["table"] + "\n")
    print(res["table"])


if __name__ == "__main__":
    main()
