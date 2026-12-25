import hashlib, json, os, subprocess, time


def code_version():
    try:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "nogit"
    except Exception:
        return "nogit"


def settings_hash(settings, seed):
    return hashlib.sha256(json.dumps([settings, seed], sort_keys=True, default=str).encode()).hexdigest()[:12]


class RunLog:
    def __init__(self, path, settings, seed):
        self.path = path; self.base = {"hash": settings_hash(settings, seed), "seed": seed, "code": code_version()}
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.event("run_start", settings=settings)

    def event(self, kind, **fields):
        rec = {"t": round(time.time(), 3), "event": kind, **self.base, **fields}
        with open(self.path, "a", encoding="utf-8") as f: f.write(json.dumps(rec, default=str) + "\n")
        return rec


def read_log(path):
    with open(path, encoding="utf-8") as f: return [json.loads(line) for line in f if line.strip()]
