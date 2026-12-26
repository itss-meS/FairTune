"""Flower plumbing test: five virtual clients, two rounds, plain averaging of adapters. Numbers are not results.
Usage: python scripts/smoke.py --data data   (add --engine loop if Ray fails on Windows)"""
import argparse, json, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["PYTHONPATH"] = ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")

import numpy as np
import torch

from fairt import data, trainer
from fairt.logger import code_version, settings_hash

IDS = [c[0] for c in data.CLIENTS]


def env():
    return {"data": os.environ["FT_DATA"], "scale": float(os.environ["FT_SCALE"]), "rank": int(os.environ["FT_RANK"]), "seed": int(os.environ["FT_SEED"]),
            "batch": int(os.environ["FT_BATCH"]), "random_init": os.environ["FT_RANDOM"] == "1", "dev": os.environ["FT_DEV"], "log": os.environ["FT_LOG"],
            "hash": os.environ["FT_HASH"], "rounds": int(os.environ["FT_ROUNDS"])}


def make_client(pid):
    from flwr.client import NumPyClient
    e = env(); cid = IDS[pid]; c = data.load_client(e["data"], cid)
    steps = max(1, round(trainer.TIERS[c["tier"]][1] * e["scale"]))
    model, params = trainer.build_model(e["rank"], e["dev"], e["seed"], e["random_init"])

    class FairClient(NumPyClient):
        def get_parameters(self, config):
            return [p.detach().cpu().numpy() for p in params.values()]

        def fit(self, parameters, config):
            trainer.load_state(params, {n: torch.from_numpy(np.asarray(a)) for n, a in zip(params, parameters)})
            before = trainer.probe_loss(model, c["train"], e["dev"], seed=e["seed"])
            info = trainer.train_local(model, params, c["train"], steps, e["dev"], batch=e["batch"], seed=e["seed"])
            after = trainer.probe_loss(model, c["train"], e["dev"], seed=e["seed"])
            return self.get_parameters({}), len(c["train"]), {"loss_before": before, "loss_after": after, "steps": steps, "seconds": info["seconds"], "tier": c["tier"]}

        def evaluate(self, parameters, config):
            return 0.0, 1, {}
    return FairClient()


def make_aggregator():
    state = {"round": 0}

    def agg(results):
        state["round"] += 1; e = env(); n = sum(k for k, _ in results)
        rec = {"loss_before": sum(k * m["loss_before"] for k, m in results) / n, "loss_after": sum(k * m["loss_after"] for k, m in results) / n,
               "clients": len(results), "steps_done": sum(m["steps"] for _, m in results), "examples": n}
        print("round %d: %d clients, probe loss %.3f -> %.3f" % (state["round"], rec["clients"], rec["loss_before"], rec["loss_after"]), flush=True)
        with open(e["log"], "a") as f:
            f.write(json.dumps({"t": round(time.time(), 3), "event": "round", "hash": e["hash"], "seed": e["seed"], "code": code_version(), "round": state["round"], **rec}) + "\n")
        return rec
    return agg


def run_flower(a):
    from flwr.client import ClientApp
    from flwr.common import ndarrays_to_parameters
    from flwr.server import ServerApp, ServerAppComponents, ServerConfig
    from flwr.server.strategy import FedAvg
    from flwr.simulation import run_simulation

    def server_fn(context):
        e = env(); _, params = trainer.build_model(e["rank"], "cpu", e["seed"], e["random_init"])
        init = ndarrays_to_parameters([p.detach().numpy() for p in params.values()])
        strat = FedAvg(fraction_fit=1.0, fraction_evaluate=0.0, min_fit_clients=5, min_available_clients=5,
                       initial_parameters=init, fit_metrics_aggregation_fn=make_aggregator())
        return ServerAppComponents(strategy=strat, config=ServerConfig(num_rounds=e["rounds"]))

    client_app = ClientApp(client_fn=lambda ctx: make_client(int(ctx.node_config["partition-id"])).to_client())
    gpus = 0.5 if (a.dev == "cuda") else 0.0
    run_simulation(server_app=ServerApp(server_fn=server_fn), client_app=client_app, num_supernodes=5,
                   backend_config={"client_resources": {"num_cpus": 1, "num_gpus": gpus}})


def run_loop(a):
    from flwr.server.strategy.aggregate import aggregate
    clients = [make_client(i) for i in range(5)]; g = clients[0].get_parameters({}); agg = make_aggregator()
    for _ in range(a.rounds):
        res = [c.fit(g, {}) for c in clients]
        g = aggregate([(p, n) for p, n, _ in res]); agg([(n, m) for _, n, m in res])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--rounds", type=int, default=2); ap.add_argument("--steps-scale", type=float, default=0.1)
    ap.add_argument("--rank", type=int, default=8); ap.add_argument("--batch", type=int, default=4); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto"); ap.add_argument("--engine", default="flower", choices=["flower", "loop"])
    ap.add_argument("--log", default="results/smoke.jsonl"); ap.add_argument("--random-init", action="store_true", help="test only")
    a = ap.parse_args(); a.dev = trainer.pick_device(a.device)
    os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
    settings = {"engine": a.engine, "rounds": a.rounds, "steps_scale": a.steps_scale, "rank": a.rank, "batch": a.batch, "random_init": a.random_init}
    os.environ.update({"FT_DATA": a.data, "FT_SCALE": str(a.steps_scale), "FT_RANK": str(a.rank), "FT_SEED": str(a.seed), "FT_BATCH": str(a.batch),
                       "FT_RANDOM": "1" if a.random_init else "0", "FT_DEV": a.dev, "FT_LOG": a.log, "FT_HASH": settings_hash(settings, a.seed), "FT_ROUNDS": str(a.rounds)})
    open(a.log, "w").write(json.dumps({"t": round(time.time(), 3), "event": "run_start", "hash": os.environ["FT_HASH"], "seed": a.seed, "code": code_version(), "settings": settings}) + "\n")
    (run_flower if a.engine == "flower" else run_loop)(a)
    print("done; log written to", a.log)


if __name__ == "__main__":
    main()
