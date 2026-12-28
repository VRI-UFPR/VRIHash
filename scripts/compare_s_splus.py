"""Paired comparison of VRIHash on DINOv3 ViT-S/16 vs. ViT-S+/16 (both 320x320, fp16, same post-processing).

Same first N matching and N non-matching source images for both backbones, all protocol distortions
(with 1 and 4 registered rotations) and all manipulations. Cluster bootstrap over source images
(matching and non-matching resampled independently, all settings of an image kept together), paired
across backbones, tau re-selected per replicate. Reports pooled F1 per backbone with 95% CI, the paired
difference S+ - S with CI and two-sided bootstrap p, and per-setting differences.
Usage (repo root): python scripts/compare_s_splus.py <out_json> [--n 500 --reps 2000]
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
import vri_variant_eval as ve  # noqa: E402

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
NB = 2000
BACKBONES = {"S": ("../assets/benchmark/DISC21_50k", "VRIHashFastBase"),
             "S+": ("../assets/benchmark/splus", "VRIHashFastBasePlus")}
PROTOCOL = rb.PROTOCOLS["vithash"]


def load_queries(root, label, n):
    out = {}
    for s in ("in", "out"):
        per, idx = {}, []
        folder = os.path.join(root, "queries", label, s)
        for f in sorted(os.listdir(folder)):
            if not f.endswith(".npz") or f.endswith(".tmp.npz"):
                continue
            with np.load(os.path.join(folder, f)) as d:
                keep = d["indices"] < n
                if not keep.any():
                    continue
                idx.append(d["indices"][keep])
                for k in d.files:
                    if k.endswith("__emb"):
                        per.setdefault(k[:-5], []).append(d[k][keep])
        idx = np.concatenate(idx)
        order = np.argsort(idx, kind="stable")
        per = {k: np.concatenate(v)[order] for k, v in per.items() if sum(len(x) for x in v) == len(idx)}
        out[s] = (per, idx[order])
    return out


def histograms(root, label, n, orients):
    bg = np.load(os.path.join(root, f"background_{label}.npz"))["features"]
    post = ve.Post(torch.from_numpy(bg.astype(np.float32)), white=True, nes=(10, 0.35))
    with np.load(os.path.join(root, "databases_orient", f"{label}.npz")) as d:
        dbs = [post(torch.from_numpy(x.astype(np.float32))).to(DEV) for x in d["features"][:orients]]
    data = load_queries(root, label, n)
    res = {}
    for s in ("in", "out"):
        per, idx = data[s]
        assert np.array_equal(idx, np.arange(n)), (label, s, idx[:5], len(idx))
        for name, x in per.items():
            q = post(torch.from_numpy(x.astype(np.float32)))
            off = post.bg_kth(q, 10)
            H = np.zeros((n, NB), np.int32); tb = np.zeros(n, np.int64)
            for st in range(0, n, 100):
                sims = torch.stack([q[st:st + 100].to(DEV) @ d.T for d in dbs]).amax(0) - off[st:st + 100].to(DEV)[:, None]
                b = ((sims.clamp(-1, 1) + 1) * (NB / 2)).long().clamp_(0, NB - 1)
                bn = b.cpu().numpy()
                for i in range(len(bn)):
                    H[st + i] = np.bincount(bn[i], minlength=NB)
                if s == "in":
                    tb[st:st + 100] = bn[np.arange(len(bn)), np.arange(st, st + len(bn))]
            res.setdefault(name, {})[s] = H
            if s == "in":
                res[name]["true"] = tb
    return res


def f1_best(hin, hout, t, n_in):
    """hin/hout/t: (R, NB) weighted counts; returns best F1 per replicate."""
    tp = np.flip(np.cumsum(np.flip(t, -1), -1), -1)
    allp = np.flip(np.cumsum(np.flip(hin + hout, -1), -1), -1)
    fp = allp - tp; fn = n_in[:, None] - tp
    return (2 * tp / np.maximum(2 * tp + fp + fn, 1e-9)).max(-1)


def bootstrap(hists, settings, W_in, W_out):
    """Pooled and per-setting best F1 for each replicate weight vector."""
    n = W_in.shape[1]
    pooled_in = 0; pooled_out = 0; pooled_t = 0
    per = {}
    for s in settings:
        h = hists[s]
        T = np.zeros((n, NB)); T[np.arange(n), h["true"]] = 1
        hin = W_in @ h["in"]; hout = W_out @ h["out"]; t = W_in @ T
        per[s] = f1_best(hin, hout, t, W_in.sum(1))
        pooled_in = pooled_in + hin; pooled_out = pooled_out + hout; pooled_t = pooled_t + t
    pooled = f1_best(pooled_in, pooled_out, pooled_t, W_in.sum(1) * len(settings))
    return pooled, per


def summarize(x):
    lo, hi = np.percentile(x[1:], [2.5, 97.5])
    return {"point": float(x[0]), "lo": float(lo), "hi": float(hi)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--reps", type=int, default=2000)
    args = parser.parse_args()
    rng = np.random.default_rng(7)
    n = args.n
    W_in = np.vstack([np.ones(n)] + [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(args.reps)]).astype(float)
    W_out = np.vstack([np.ones(n)] + [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(args.reps)]).astype(float)
    result = {"n": n, "reps": args.reps}
    for bench, orients, pick in (("protocol_4rot", 4, lambda k: k in PROTOCOL), ("protocol_1rot", 1, lambda k: k in PROTOCOL),
                                 ("advanced", 1, lambda k: k not in PROTOCOL)):
        hs = {b: histograms(root, label, n, orients) for b, (root, label) in BACKBONES.items()}
        settings = sorted(k for k in hs["S"] if pick(k) and k in hs["S+"])
        boot = {b: bootstrap(hs[b], settings, W_in, W_out) for b in hs}
        d = boot["S+"][0] - boot["S"][0]
        p = float(min(1.0, 2 * min(np.mean(d[1:] <= 0), np.mean(d[1:] >= 0))))
        result[bench] = {"settings": settings, "S": summarize(boot["S"][0]), "S+": summarize(boot["S+"][0]),
                         "diff": {**summarize(d), "p_two_sided": p},
                         "per_setting": {s: {"S": float(boot["S"][1][s][0]), "S+": float(boot["S+"][1][s][0]),
                                             "diff": summarize(boot["S+"][1][s] - boot["S"][1][s])} for s in settings}}
        r = result[bench]
        print(f"{bench}: S {r['S']['point']:.4f} [{r['S']['lo']:.4f}, {r['S']['hi']:.4f}]  S+ {r['S+']['point']:.4f} "
              f"[{r['S+']['lo']:.4f}, {r['S+']['hi']:.4f}]  diff {r['diff']['point']:+.4f} [{r['diff']['lo']:+.4f}, {r['diff']['hi']:+.4f}] p={p:.4f}", flush=True)
        json.dump(result, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
