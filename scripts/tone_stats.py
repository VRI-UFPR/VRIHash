"""Cluster-bootstrap statistics for the tone-edit suite of attack_sweep.py (paper Table "tone").

Same design as stats_bootstrap.py: source images are resampled in blocks of 100 consecutive indices,
IN and OUT independently and jointly across settings, 1,000 replicates, threshold re-selected in every
replicate, paired differences between methods, Holm adjustment over the four primary comparisons, and the
PDQ-first cascades (identification F1). Every method stores one hash per reference, and the classical
hashes also match each query's complement, as in the paper's manipulation table.
Queries are the held-out indices written by `attack_sweep.py hash --suite tone` (default 40000-49999).
Usage (repo root): python scripts/tone_stats.py [--out paper/results/tone_stats_large.json] [--reps 1000]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
import attack_sweep as asw  # noqa: E402
import stats_bootstrap as sb  # noqa: E402

BLOCK = sb.BLOCK
METHODS = {
    "pHash": (sb.Method("Phash_256", "binary", 1, True), "phash"),
    "dHash": (sb.Method("Dhash_256", "binary", 1, True), "dhash"),
    "PDQ": (sb.Method("PDQhash", "binary", 1, True), "pdq"),
    "SSCD": (sb.Method("SSCD", "emb"), "sscd"),
    # SSCD with VRIHash's background post-processing (whitening, NES, score normalization; background_SSCD.npz).
    "SSCD+post": (sb.Method("SSCD", "emb", 1, vri="vrihash"), "sscd"),
    "VRIHash": (sb.Method("VRIHashFastBase", "emb", 1, vri="vrihash"), "vri"),
}


def histograms(method, data, names, blocks, nblk):
    """stats_bootstrap.histograms with an explicit bootstrap block per query (blocks[s] aligned with data[s])."""
    nb = method.nbins
    H = {s: np.zeros((len(names), nblk, nb), np.int32) for s in ("in", "out")}
    T = np.zeros((len(names), nblk, nb), np.int32)
    ident = {}
    for s in ("in", "out"):
        raw, idx = data[s]
        for j, n in enumerate(names):
            q, off = method.queries(raw[n])
            best, correct = [], []
            for st in range(0, len(q), 200):
                b, sims = method.bins(q[st:st + 200].to(sb.DEV), off[st:st + 200].to(sb.DEV))
                blk = blocks[s][st:st + 200]
                bn = b.to(torch.int32).cpu().numpy()
                flat = (blk[:, None].astype(np.int64) * nb + bn).ravel()
                H[s][j] += np.bincount(flat, minlength=nblk * nb).reshape(nblk, nb).astype(np.int32)
                top, arg = sims.max(1)
                best.append(top.float().cpu().numpy())
                if s == "in":
                    t = idx[st:st + 200]
                    tb = bn[np.arange(len(bn)), t]
                    T[j] += np.bincount(blk * nb + tb, minlength=nblk * nb).reshape(nblk, nb).astype(np.int32)
                    correct.append(arg.cpu().numpy() == t)
                else:
                    correct.append(np.zeros(len(top), bool))
            ident.setdefault(n, {})[s] = (np.concatenate(best), np.concatenate(correct), blocks[s])
    return {"H_in": H["in"], "H_out": H["out"], "T": T, "ident": ident}


def p_two_sided(d):
    return float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))


def main():
    parser = argparse.ArgumentParser()
    # Not tone_stats.json: that file holds the numbers the paper currently cites (queries 45,000-49,899).
    parser.add_argument("--out", default="paper/results/tone_stats_large.json")
    parser.add_argument("--chunks", default=asw.OUT_DIR + "_tone")
    parser.add_argument("--reps", type=int, default=1000)
    # Default: the largest balanced set hashed so far from asw.TONE_IN_RANGES / TONE_OUT_RANGES (taken in order, in
    # whole blocks), so the statistics can be computed at any checkpoint of an interrupted hashing run.
    parser.add_argument("--in-ranges", default=None, help="Exact matching indices, e.g. 42000-46899")
    parser.add_argument("--out-ranges", default=None, help="Exact non-matching indices, e.g. 45000-49899")
    args = parser.parse_args()
    asw.select("tone")
    names = asw.NAMES
    groups = {g: [n for n in names if asw.TONE[n][0] == g] for g in dict.fromkeys(g for g, _ in asw.TONE.values())}
    raw = asw.load_chunks(args.chunks)
    wanted = {}
    for s_name, exact, default in (("in", args.in_ranges, asw.TONE_IN_RANGES), ("out", args.out_ranges, asw.TONE_OUT_RANGES)):
        order = asw.parse_ranges(exact or default)
        hashed = np.isin(order, raw[s_name][1])
        assert not exact or hashed.all(), f"{s_name}: {hashed.sum()} of {len(order)} requested queries are hashed"
        wanted[s_name] = order[: len(order) if hashed.all() else int(np.argmin(hashed))]   # hashed prefix
    n = min(len(w) for w in wanted.values()) // BLOCK * BLOCK
    blocks = {}
    for s_name in ("in", "out"):
        d, idx = raw[s_name]
        keep = np.isin(idx, wanted[s_name][:n])
        raw[s_name] = ({k: v[keep] for k, v in d.items()}, idx[keep])
        _, blocks[s_name] = np.unique(idx[keep] // BLOCK, return_inverse=True)
        assert np.all(np.bincount(blocks[s_name]) == BLOCK), "every bootstrap block must hold 100 queries"
    nblk = n // BLOCK

    rng = np.random.default_rng(2026)
    W_in = torch.zeros(args.reps + 1, nblk); W_out = torch.zeros(args.reps + 1, nblk)
    W_in[0] = 1; W_out[0] = 1
    for r in range(1, args.reps + 1):
        W_in[r] = torch.bincount(torch.from_numpy(rng.integers(0, nblk, nblk)), minlength=nblk).float()
        W_out[r] = torch.bincount(torch.from_numpy(rng.integers(0, nblk, nblk)), minlength=nblk).float()

    pooled, per, group_f1, idents = {}, {}, {}, {}
    for label, (m, kind) in METHODS.items():
        m.prepare(None)
        h = histograms(m, asw.subset(raw, kind), names, blocks, nblk)
        pooled[label], per[label] = sb.replicate_f1(h, W_in, W_out)
        for g, members in groups.items():
            sel = [names.index(x) for x in members]
            sub = {k: h[k][sel] for k in ("H_in", "H_out", "T")}
            group_f1[(label, g)] = sb.replicate_f1(sub, W_in, W_out)[0]
        idents[label] = h["ident"]
        print(label, f"pooled {pooled[label][0]:.4f} [{np.percentile(pooled[label][1:], 2.5):.4f}, "
              f"{np.percentile(pooled[label][1:], 97.5):.4f}]", flush=True)

    span = lambda s: f"{int(raw[s][1].min())}-{int(raw[s][1].max())} ({len(raw[s][1])} queries)"
    print(f"matching {span('in')}, non-matching {span('out')}", flush=True)
    result = {"names": names, "groups": groups, "n_queries": n, "in_indices": span("in"), "out_indices": span("out"), "methods": {}, "differences": {},
              "per_setting_differences": {}}
    for label in METHODS:
        result["methods"][label] = {
            "pooled": sb.summarize(pooled[label][0], pooled[label][1:]),
            "groups": {g: sb.summarize(group_f1[(label, g)][0], group_f1[(label, g)][1:]) for g in groups},
            "per_setting": {x: sb.summarize(per[label][0, j], per[label][1:, j]) for j, x in enumerate(names)}}
    for a, b in (("VRIHash", "SSCD"), ("VRIHash", "PDQ"), ("SSCD", "PDQ"), ("VRIHash", "SSCD+post"), ("SSCD+post", "SSCD")):
        d = pooled[a] - pooled[b]
        result["differences"][f"{a} - {b}"] = {**sb.summarize(d[0], d[1:]), "p_two_sided": p_two_sided(d[1:])}
        for g in groups:
            d = group_f1[(a, g)] - group_f1[(b, g)]
            result["differences"][f"{a} - {b} [{g}]"] = {**sb.summarize(d[0], d[1:]), "p_two_sided": p_two_sided(d[1:])}
        d = per[a] - per[b]
        result["per_setting_differences"][f"{a} - {b}"] = {
            x: {**sb.summarize(d[0, j], d[1:, j]), "p_two_sided": p_two_sided(d[1:, j])} for j, x in enumerate(names)}

    cb = sb.cascade_bootstrap({"pdq": idents["PDQ"], "vrihash": idents["VRIHash"], "sscd": idents["SSCD"]},
                              args.reps, rng, nblk)
    result["cascade"] = {c: sb.summarize(v[0], v[1:]) for c, v in cb.items()}
    for a, b in (("pdq>vrihash", "pdq"), ("pdq>vrihash", "pdq>sscd"), ("pdq>vrihash", "vrihash")):
        d = cb[a] - cb[b]
        result["cascade"][f"{a} - {b}"] = {**sb.summarize(d[0], d[1:]), "p_two_sided": p_two_sided(d[1:])}

    primary = {"VRIHash - SSCD": result["differences"]["VRIHash - SSCD"]["p_two_sided"],
               "VRIHash - PDQ": result["differences"]["VRIHash - PDQ"]["p_two_sided"],
               "VRIHash - SSCD+post": result["differences"]["VRIHash - SSCD+post"]["p_two_sided"],
               "cascade pdq>vrihash - pdq>sscd": result["cascade"]["pdq>vrihash - pdq>sscd"]["p_two_sided"]}
    result["holm_primary"] = sb.holm(primary)
    json.dump(result, open(args.out, "w"), indent=1)
    print("cascade", {c: round(v["point"], 4) for c, v in result["cascade"].items() if ">" in c and " - " not in c})
    print("Holm", result["holm_primary"])


if __name__ == "__main__":
    main()
