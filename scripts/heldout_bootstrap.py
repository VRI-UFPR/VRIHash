"""Held-out threshold and chunk bootstrap CIs for the pair-level F1, from stored query chunks.

Each stored chunk holds 1,000 queries with its own pair histogram, so the queries can be split
(threshold on chunks 0-9, scored on 10-19) and resampled by chunk without hashing again.
Usage: python heldout_bootstrap.py <benchmark_root> <out_json>
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
import run_benchmark as rb  # noqa: E402

root, out_path = sys.argv[1], sys.argv[2]
NAMES = rb.PROTOCOLS["vithash"]
LABELS = ["Phash_256", "Dhash_256", "PDQhash", "Vit",
          "DinoV3_vits16", "DinoV3_vits16plus", "DinoV3_vitb16", "DinoV3_vitl16"]
LIMIT, B = 20000, 1000
rng = np.random.default_rng(0)


def chunks(label, set_name):
    folder = os.path.join(root, "queries", label, set_name)
    out = []
    for f in sorted(os.listdir(folder)):
        if not f.endswith(".npz") or f.endswith(".tmp.npz"):
            continue
        with np.load(os.path.join(folder, f)) as d:
            if d["indices"][-1] >= LIMIT:
                continue
            out.append({n: {"hist": d[f"{n}__pair_hist"],
                            "bin": d[f"{n}__true_bin"] if set_name == "in" else d[f"{n}__top_bin"]}
                        for n in NAMES})
    return out


def counts(cin, cout, names):
    return {"hist": sum(c[n]["hist"] for c in cin + cout for n in names),
            "true_bin": np.concatenate([c[n]["bin"] for c in cin for n in names]),
            "out_top_bin": np.concatenate([c[n]["bin"] for c in cout for n in names])}


results = {}
for label in LABELS:
    cin, cout = chunks(label, "in"), chunks(label, "out")
    assert len(cin) == len(cout) == LIMIT // 1000, (label, len(cin), len(cout))
    half = len(cin) // 2
    results[label] = {}
    for key, names in [(n, [n]) for n in NAMES] + [("ALL", NAMES)]:
        full = rb.pair_curve(counts(cin, cout, names))
        sel = rb.pair_curve(counts(cin[:half], cout[:half], names))
        test = rb.pair_curve(counts(cin[half:], cout[half:], names))
        # Reverse split too, and average the two held-out scores.
        sel2 = rb.pair_curve(counts(cin[half:], cout[half:], names))
        test2 = rb.pair_curve(counts(cin[:half], cout[:half], names))
        heldout = (float(test["f1"][rb.best_bin(sel)]) + float(test2["f1"][rb.best_bin(sel2)])) / 2
        oracle = (float(test["f1"].max()) + float(test2["f1"].max())) / 2
        boots = []
        for _ in range(B):
            i = rng.integers(0, len(cin), len(cin)); o = rng.integers(0, len(cout), len(cout))
            boots.append(float(rb.pair_curve(counts([cin[k] for k in i], [cout[k] for k in o], names))["f1"].max()))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        results[label][key] = {"f1": float(full["f1"].max()), "heldout_f1": heldout, "oracle_half_f1": oracle,
                               "ci_lo": float(lo), "ci_hi": float(hi)}
    print(label, {k: (round(v["f1"], 4), round(v["heldout_f1"], 4), round(v["ci_lo"], 4), round(v["ci_hi"], 4))
                  for k, v in results[label].items()}, flush=True)
    json.dump(results, open(out_path, "w"), indent=1)
