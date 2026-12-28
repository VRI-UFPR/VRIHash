"""PDQ-first cascades where PDQ also matches the complemented query hash (inversion registration).

Identification level, as in the paper: a stage accepts a query when its best similarity reaches the
stage's pooled best-F1 identification threshold; the cascade answers with PDQ when PDQ accepts and
with the second stage otherwise. Advanced manipulations, first N matching / non-matching queries.
Usage (repo root): python scripts/cascade_complement.py <out_json> [--limit 2000]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
import run_benchmark as rb  # noqa: E402
import eval_vrihash_fast as ef  # noqa: E402

ROOT = "../assets/benchmark/DISC21_50k"
PROTOCOL = set(rb.PROTOCOLS["vithash"])


def pdq_complement(limit, dev):
    db = torch.from_numpy(np.load(f"{ROOT}/databases/PDQhash.npz")["features"].astype(np.float32) * 2 - 1).to(dev)
    per = {}
    for s in ("in", "out"):
        folder = f"{ROOT}/queries/PDQhash/{s}"
        for f in sorted(os.listdir(folder)):
            with np.load(os.path.join(folder, f)) as d:
                if d["indices"][-1] >= limit:
                    continue
                for k in d.files:
                    n = k[:-5]
                    if k.endswith("__emb") and n not in PROTOCOL:
                        q = torch.from_numpy(np.unpackbits(d[k], axis=1)[:, :256].astype(np.float32) * 2 - 1).to(dev)
                        sims = q @ db.T
                        sims = torch.maximum(sims, -sims)
                        top, idx = sims.max(1)
                        e = per.setdefault(n, {}).setdefault(s, {"sim": [], "correct": []})
                        e["sim"].append(((top + 256) / 512).cpu().numpy())
                        e["correct"].append((idx.cpu().numpy() == d["indices"]) if s == "in" else np.zeros(len(top), bool))
    return {n: {"in_top_sim": np.concatenate(v["in"]["sim"]), "in_correct": np.concatenate(v["in"]["correct"]),
                "out_top_sim": np.concatenate(v["out"]["sim"])} for n, v in per.items()}


def from_report(label, names, limit):
    data = rb.load_method(ROOT, label, names, limit)
    return {n: {"in_top_sim": data["in"][n]["top_sim"][:, 0],
                "in_correct": data["in"][n]["top_idx"][:, 0] == data["in"][n]["indices"],
                "out_top_sim": data["out"][n]["top_sim"][:, 0]} for n in names}


def threshold(perq):
    names = sorted(perq)
    allin = {"score": np.concatenate([perq[n]["in_top_sim"] for n in names]),
             "correct": np.concatenate([perq[n]["in_correct"] for n in names])}
    return rb.curve_metrics(allin, np.concatenate([perq[n]["out_top_sim"] for n in names]))["best_threshold"]


def f1(tp, fp, n):
    p = tp / max(tp + fp, 1); r = tp / n
    return 2 * p * r / max(p + r, 1e-9)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--limit", type=int, default=2000)
    args = parser.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    pdq = pdq_complement(args.limit, dev)
    names = sorted(pdq)
    bg = np.load(os.path.join(ROOT, f"background_{ef.LABEL}.npz"))["features"]
    with np.load(os.path.join(ROOT, "databases_orient", f"{ef.LABEL}.npz")) as d:
        orient0 = [d["features"][0]]
    adv = ef.load(ROOT, args.limit)
    adv = {s: ({n: x for n, x in v[0].items() if n not in PROTOCOL}, v[1]) for s, v in adv.items()}
    _, vri = ef.evaluate(ef.CONFIGS["vrihash"], bg, orient0, adv)
    stages = {"pdq_c": pdq, "vrihash": vri, "sscd": from_report("SSCD", names, args.limit)}
    thr = {k: threshold(v) for k, v in stages.items()}

    def decide(k, n):
        p = stages[k][n]
        acc = p["in_top_sim"] >= thr[k]
        return acc, acc & p["in_correct"], p["out_top_sim"] >= thr[k]
    combos = {"pdq_c": ["pdq_c"], "vrihash": ["vrihash"], "sscd": ["sscd"],
              "pdq_c>vrihash": ["pdq_c", "vrihash"], "pdq_c>sscd": ["pdq_c", "sscd"]}
    rows, tot = {}, {c: [0, 0, 0] for c in combos}
    for n in names:
        for c, chain in combos.items():
            acc_in = np.zeros(len(stages["pdq_c"][n]["in_top_sim"]), bool); cor = acc_in.copy(); acc_out = None
            for k in chain:
                a, ok, ao = decide(k, n)
                cor |= ~acc_in & ok
                acc_in |= a
                acc_out = ao if acc_out is None else acc_out | ao
            tp = int(cor.sum()); fp = int((acc_in & ~cor).sum() + acc_out.sum())
            rows.setdefault(n, {})[c] = f1(tp, fp, len(acc_in))
            t = tot[c]; t[0] += tp; t[1] += fp; t[2] += len(acc_in)
    rows["ALL"] = {c: f1(*v) for c, v in tot.items()}
    print({c: round(v, 3) for c, v in rows["ALL"].items()})
    json.dump({"thresholds": thr, "f1": rows}, open(args.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
