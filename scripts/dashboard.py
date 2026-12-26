"""Text dashboard for FairTune results. Usage: python scripts/dashboard.py [--dir results] [--only bench|fed|base|solo|smoke] [--watch 2]"""
import argparse, json, os, time

from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table

NAMES = {"bench": "bench_gpu.json bench_cpu.json", "fed": "fed_gpu.json", "base": "baseline.json", "solo": "solo.json solo_cpu.json", "smoke": "smoke.jsonl"}


def bar(v, vmax, width=16):
    n = 0 if not vmax else max(0, min(width, round(width * v / vmax)))
    return "[" + "#" * n + "." * (width - n) + "]"


def read(d, name):
    p = os.path.join(d, name)
    if not os.path.exists(p): return None
    try:
        with open(p, encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()] if name.endswith(".jsonl") else json.load(f)
    except Exception:
        return None


def tbl(*cols):
    t = Table(box=box.ASCII, header_style="bold", pad_edge=False)
    for c in cols: t.add_column(c, justify="left" if c in ("Model", "Method", "Client", "Tier") else "right")
    return t


def panel(title, body):
    return Panel(body, title=title, title_align="left", box=box.ASCII, expand=True)


def missing(title, cmd):
    return panel(title, "not run yet.  Run:  " + cmd)


def num(x, k, fmt="%.3f", div=1.0):
    v = (x or {}).get(k)
    return "-" if v is None else fmt % (v / div)


def sec_bench(d):
    g, c = read(d, "bench_gpu.json"), read(d, "bench_cpu.json")
    if not g and not c: return missing("1  STEP TIME AND MEMORY", r"python scripts\benchmark.py --label gpu-laptop --out results\bench_gpu.json --tinyllama")
    t = tbl("Model", "Rank", "GPU s/step", "GPU VRAM GB", "CPU s/step", "CPU RAM GB")
    G, C = ({x["rank"]: x for x in (r or {}).get("ranks", [])} for r in (g, c))
    for k in (4, 8, 16):
        t.add_row("GPT-2 small", str(k), num(G.get(k), "sec_per_step_mean"), num(G.get(k), "peak_gpu_mb", "%.2f", 1000), num(C.get(k), "sec_per_step_mean"), num(C.get(k), "peak_process_ram_mb", "%.2f", 1000))
    tl = (g or {}).get("tinyllama_4bit") or {}
    for x in tl.get("ranks", []): t.add_row("TinyLlama 4-bit", str(x["rank"]), "%.3f" % x["sec_per_step"], "%.2f" % (x["peak_vram_mb"] / 1000), "-", "-")
    if tl.get("error"): t.add_row("TinyLlama 4-bit", "-", "failed", "-", "-", "-")
    parts = [t]
    LG, LC = ((r or {}).get("local_rounds") or {} for r in (g, c))
    if LG or LC:
        lt = tbl("Tier", "Rank", "Steps", "GPU round s", "CPU round s (est. full)")
        for tier in ("L", "M", "S"):
            a, b = LG.get(tier), LC.get(tier)
            ref = a or b
            est = "-" if not b else "%.1f" % (b["round_seconds"] / b["steps_run"] * b["steps_planned"])
            lt.add_row(tier, str(ref["rank"]), str(ref["steps_planned"]), "-" if not a else "%.1f" % (a["round_seconds"] / a["steps_run"] * a["steps_planned"]), est)
        parts += ["", "Local round time per tier (random tokens, scaled to the full step count):", lt]
    info = []
    for lab, r in (("GPU laptop", g), ("CPU laptop", c)):
        if r:
            e = r.get("environment", {})
            info.append("%s: %s | %s GB RAM | seed %s | hash %s" % (lab, e.get("gpu") or e.get("cpu", "?"), e.get("ram_gb", "?"), r.get("seed"), r.get("config_hash")))
    return panel("1  STEP TIME AND MEMORY", Group(*parts, "", *info))


def sec_base(d):
    r = read(d, "baseline.json")
    if not r: return missing("2  PLAIN GPT-2 BASELINE (lower perplexity is better)", r"python scripts\baseline.py --data data --out results\baseline.json")
    p = r["perplexity"]; vmax = max(p.values()); t = tbl("Client", "Test blocks", "Perplexity", "")
    for c, v in p.items(): t.add_row(c if c != "mixed" else "Mixed", str(r["test_blocks"].get(c, "")), "%.2f" % v, bar(v, vmax))
    return panel("2  PLAIN GPT-2 BASELINE (lower perplexity is better)", Group(t, "seed %s | hash %s" % (r["seed"], r["config_hash"])))


def sec_solo(d):
    g, c = read(d, "solo.json"), read(d, "solo_cpu.json")
    if not g and not c: return missing("3  EACH CLIENT TRAINED ALONE", r"python scripts\solo.py --data data --out results\solo.json")
    ref = (g or c)["clients"]; G = (g or {}).get("clients", {}); C = (c or {}).get("clients", {})
    t = tbl("Client", "Tier", "Rank", "Steps", "GPU round s", "CPU round s", "Own ppl before > after", "Gain", "Mixed ppl before > after")
    for cid, x in ref.items():
        y = G.get(cid) or C.get(cid); gain = 1 - y["own_after"] / y["own_before"]
        t.add_row(cid, x["tier"], str(x["rank"]), str(x["steps"]), "-" if cid not in G else "%.1f" % G[cid]["round_seconds"], "-" if cid not in C else "%.1f" % C[cid]["round_seconds"],
                  "%.2f > %.2f" % (y["own_before"], y["own_after"]), "%s %3.0f%%" % (bar(max(gain, 0), 1, 10), gain * 100), "%.2f > %.2f" % (y["mixed_before"], y["mixed_after"]))
    return panel("3  EACH CLIENT TRAINED ALONE", Group(t, "A client that trains alone helps itself more than the mixed set: that gap is the non-IID drift federation must handle."))


def sec_fed(d):
    r = read(d, "fed_gpu.json")
    if not r: return missing("4  FEDAVG vs FAIRTUNE v0", r"python scripts\federated.py --label gpu-laptop --out results\fed_gpu.json --bench results\bench_gpu.json")
    s, b, M = r["settings"], r["baseline"], r["methods"]
    names = (("fedavg", "FedAvg"), ("fairtune", "FairTune v0")); names = [(k, n) for k, n in names if k in M]
    head = "%d clients | Dirichlet alpha %s | %d rounds | rank %d | cap %sx median | dropout %s | seed %s | hash %s" % (s["clients"], s["alpha"], s["rounds"], s["rank"], s["cap"], s["dropout"], r["seed"], r["config_hash"])
    t = tbl("Method", "Global ppl", "Worst-10% ppl", "Gap max-min", "Top client weight", "s/step", "VRAM GB")
    t.add_row("No fine-tuning", "%.2f" % b["global_ppl"], "%.2f" % b["worst10_ppl"], "%.2f" % b["gap_ppl"], "-", "-", "-")
    best = {k: min(M[m]["final"][k] for m, _ in names) for k in ("global_ppl", "worst10_ppl", "gap_ppl")}
    star = lambda m, k: "%.2f%s" % (M[m]["final"][k], "*" if len(names) > 1 and M[m]["final"][k] == best[k] else "")
    for m, n in names:
        t.add_row(n, star(m, "global_ppl"), star(m, "worst10_ppl"), star(m, "gap_ppl"), "%.2f" % M[m]["mean_top_weight"], "%.3f" % M[m]["sec_per_step"], num(M[m], "peak_vram_mb", "%.2f", 1000))
    parts = [head, "", t, "* = lower of the two methods"]
    if len(names) == 2:
        fa, ft = M["fedavg"]["final"], M["fairtune"]["final"]
        parts.append("FairTune v0 minus FedAvg: global %+.2f, worst-10%% %+.2f, gap %+.2f  (negative = FairTune better). One seed only: repeat with other seeds before claiming a winner." % (ft["global_ppl"] - fa["global_ppl"], ft["worst10_ppl"] - fa["worst10_ppl"], ft["gap_ppl"] - fa["gap_ppl"]))
    ct = tbl("Round", *[n + " global ppl" for _, n in names])
    ct.add_row("0", *["%.2f %s" % (b["global_ppl"], bar(b["global_ppl"], b["global_ppl"])) for _ in names])
    for i in range(len(M[names[0][0]]["history"])):
        ct.add_row(str(i + 1), *["%.2f %s" % (M[m]["history"][i]["global_ppl"], bar(M[m]["history"][i]["global_ppl"], b["global_ppl"])) for m, _ in names])
    pt = tbl("Client", "Tier", "Docs", "Steps", "No FT", *[n for _, n in names], *(["FT - FA"] if len(names) == 2 else []))
    vmax = max(b["per_client_ppl"])
    for i, c in enumerate(r["clients"]):
        row = [str(i), c["tier"], str(c["docs"]), str(c["steps"]), "%.2f" % b["per_client_ppl"][i]]
        for m, _ in names:
            v = M[m]["final"]["per_client_ppl"]; row.append("%.2f%s" % (v[i], " <worst" if v[i] == max(v) else ""))
        if len(names) == 2: row.append("%+.2f" % (M["fairtune"]["final"]["per_client_ppl"][i] - M["fedavg"]["final"]["per_client_ppl"][i]))
        pt.add_row(*row)
    return panel("4  FEDAVG vs FAIRTUNE v0 (lower perplexity is better)", Group(*parts, "", "Perplexity per round (bar is relative to no fine-tuning):", ct, "", "Perplexity per client at the end:", pt))


def sec_smoke(d):
    ev = read(d, "smoke.jsonl")
    if not ev: return missing("5  FLOWER SMOKE TEST", r"python scripts\smoke.py --data data")
    rs = [e for e in ev if e.get("event") == "round"]; t = tbl("Round", "Clients", "Steps done", "Probe loss before > after")
    for e in rs: t.add_row(str(e["round"]), str(e["clients"]), str(e["steps_done"]), "%.3f > %.3f" % (e["loss_before"], e["loss_after"]))
    start = ev[0].get("settings", {})
    return panel("5  FLOWER SMOKE TEST (plumbing only, not a result)", Group("engine %s | %d of %s rounds done | seed %s | hash %s" % (start.get("engine"), len(rs), start.get("rounds"), ev[0].get("seed"), ev[0].get("hash")), t))


SECTIONS = {"bench": sec_bench, "base": sec_base, "solo": sec_solo, "fed": sec_fed, "smoke": sec_smoke}


def render(a):
    head = "FAIRTUNE DASHBOARD | folder: %s | %s" % (a.dir, time.strftime("%H:%M:%S"))
    have = " ".join("%s[%s]" % (k, "x" if any(os.path.exists(os.path.join(a.dir, f)) for f in v.split()) else " ") for k, v in NAMES.items())
    return Group(head, have, *[f(a.dir) for k, f in SECTIONS.items() if a.only in (None, k)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results"); ap.add_argument("--only", choices=list(SECTIONS)); ap.add_argument("--watch", type=float, default=0, help="refresh every N seconds")
    ap.add_argument("--plain", action="store_true", help="no colours")
    a = ap.parse_args()
    con = Console(color_system=None if a.plain else "auto", highlight=False, markup=False)
    if not a.watch: con.print(render(a)); return
    try:
        with Live(render(a), console=con, screen=True, auto_refresh=False) as live:
            while True:
                time.sleep(a.watch); live.update(render(a), refresh=True)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
