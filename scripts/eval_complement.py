"""Classical hashes with complement registration (also match the bitwise NOT of the query) on the
manipulations beyond the protocol. Full color inversion maps a DCT hash to its complement, so this is
the inversion analogue of dihedral registration. Pair-level F1 per setting and pooled (one threshold).
Usage (repo root): python scripts/eval_complement.py <out_json> [--limit 2000]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
import run_benchmark as rb  # noqa: E402

ROOT = "../assets/benchmark/DISC21_50k"
PROTOCOL = set(rb.PROTOCOLS["vithash"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--limit", type=int, default=2000)
    args = parser.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    result = {}
    for label in ("PDQhash", "Phash_256", "Dhash_256"):
        db = torch.from_numpy(np.load(f"{ROOT}/databases/{label}.npz")["features"].astype(np.float32) * 2 - 1).to(dev)
        bits = db.shape[1]
        data = {}
        for s in ("in", "out"):
            folder = f"{ROOT}/queries/{label}/{s}"
            for f in sorted(os.listdir(folder)):
                with np.load(os.path.join(folder, f)) as d:
                    if d["indices"][-1] >= args.limit:
                        continue
                    for k in d.files:
                        n = k[:-5]
                        if k.endswith("__emb") and n not in PROTOCOL:
                            e = data.setdefault(n, {}).setdefault(s, {"q": [], "idx": []})
                            e["q"].append(np.unpackbits(d[k], axis=1)[:, :bits]); e["idx"].append(d["indices"])
        pairs = {}
        for n, sets in sorted(data.items()):
            res = {}
            for s, e in sets.items():
                q = torch.from_numpy(np.concatenate(e["q"]).astype(np.float32) * 2 - 1).to(dev)
                idx = np.concatenate(e["idx"])
                hist = np.zeros(bits + 1, np.int64); topb, trueb = [], []
                for st in range(0, len(q), 256):
                    sims = q[st:st + 256] @ db.T
                    sims = torch.maximum(sims, -sims)
                    b = ((sims + bits) / 2).round().long()
                    hist += np.bincount(b.flatten().cpu().numpy(), minlength=bits + 1)
                    topb.append(b.amax(1).cpu().numpy())
                    if s == "in":
                        trueb.append(b[torch.arange(len(b)), torch.from_numpy(idx[st:st + 256]).to(dev)].cpu().numpy())
                r = {"pair_hist": hist, "top_bin": np.concatenate(topb), "has_pairs": True}
                if s == "in":
                    r["true_bin"] = np.concatenate(trueb)
                res[s] = r
            pairs[n] = rb.pair_counts(res["in"], res["out"])
        pairs["ALL"] = {k: sum(p[k] for p in pairs.values()) if k == "hist" else np.concatenate([p[k] for p in pairs.values()])
                        for k in ("hist", "true_bin", "out_top_bin")}
        result[label] = {n: float(rb.pair_curve(c)["f1"].max()) for n, c in pairs.items()}
        print(label, {n: round(v, 3) for n, v in result[label].items()}, flush=True)
        json.dump(result, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
