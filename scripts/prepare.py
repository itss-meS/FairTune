"""Build the five client shards, the mixed test set and the manifest. Usage: python scripts/prepare.py --out data"""
import argparse, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fairt import data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data"); ap.add_argument("--total-tokens", type=int, default=2_000_000)
    ap.add_argument("--seq-len", type=int, default=256); ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--synthetic", action="store_true", help="test only: random tokens, no download")
    a = ap.parse_args()
    m = data.build(a.out, a.total_tokens, a.seq_len, a.test_frac, a.seed, a.synthetic)
    print("\nmixed test set: %d blocks (%d per client)" % (m["mixed"]["total_blocks"], m["mixed"]["blocks_per_client"]))
    print("manifest written to", os.path.join(a.out, "manifest.json"))


if __name__ == "__main__":
    main()
