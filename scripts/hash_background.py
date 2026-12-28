"""Hash the background set (DISC21 training images never used as queries) with one benchmark method.

Usage (repo root): python scripts/hash_background.py <method_key> <out_npz> [--start 25000 --stop 45000]
"""
import argparse
import json
import os
import sys

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.getcwd())
import run_benchmark as rb  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method")
    parser.add_argument("out")
    parser.add_argument("--root", default="../assets/benchmark/DISC21_50k")
    parser.add_argument("--start", type=int, default=25000)
    parser.add_argument("--stop", type=int, default=45000)
    args = parser.parse_args()
    manifest = json.load(open(os.path.join(args.root, "manifest.json")))
    (label, cls), = rb.resolve_methods([args.method]).items()
    descriptor = rb.Descriptor(label, cls)
    paths = manifest["out"][args.start:args.stop]
    vectors = [descriptor(rb.load_rgb(p))[0] for p in tqdm(paths, desc=f"[{label}] background")]
    np.savez(args.out, features=np.stack(vectors), indices=np.arange(args.start, args.stop))


if __name__ == "__main__":
    main()
