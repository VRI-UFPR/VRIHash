"""Descriptor ablation and fp16 check recomputed from stored VRIHash embeddings.

The stored hash is h = [c; g] / ||[c; g]||, so renormalizing its first (last) half gives the
CLS-only (GeM-only) descriptor exactly. Queries were stored in fp16 by run_benchmark.
Usage: python ablation.py <benchmark_root> <out_json>
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
import run_benchmark as rb  # noqa: E402

root, out_path = sys.argv[1], sys.argv[2]
NAMES = rb.PROTOCOLS["vithash"]
LABELS = ["DinoV3_vits16", "DinoV3_vits16plus", "DinoV3_vitb16", "DinoV3_vitl16"]
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
BATCH = 512


def norm(x):
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-12)


def load_queries(label, set_name):
    folder = os.path.join(root, "queries", label, set_name)
    per = {n: {"emb": [], "indices": []} for n in NAMES}
    for f in sorted(os.listdir(folder)):
        if not f.endswith(".npz") or f.endswith(".tmp.npz"):
            continue
        with np.load(os.path.join(folder, f)) as d:
            for n in NAMES:
                per[n]["emb"].append(d[f"{n}__emb"])
                per[n]["indices"].append(d["indices"])
    return {n: (np.concatenate(v["emb"]), np.concatenate(v["indices"])) for n, v in per.items()}


def search(db, q, true_idx):
    hist = torch.zeros(rb.SIM_BINS, dtype=torch.int64)
    top_sim, top_idx, true_bin, top_bin, true_sim = [], [], [], [], []
    for s in range(0, len(q), BATCH):
        qq = norm(torch.from_numpy(q[s:s + BATCH]).float().to(DEV))
        sims = qq @ db.T
        ts, ti = torch.topk(sims, 2, dim=1)
        bins = ((sims.clamp(-1, 1) + 1) * (rb.SIM_BINS / 2)).long().clamp_(max=rb.SIM_BINS - 1)
        hist += torch.bincount(bins.flatten().cpu(), minlength=rb.SIM_BINS)
        top_sim.append(ts.cpu()); top_idx.append(ti.cpu()); top_bin.append(bins.amax(1).cpu())
        if true_idx is not None:
            rows = torch.arange(len(qq), device=DEV)
            cols = torch.from_numpy(true_idx[s:s + BATCH]).long().to(DEV)
            true_sim.append(sims[rows, cols].cpu()); true_bin.append(bins[rows, cols].cpu())
    out = {"pair_hist": hist.numpy(), "top_sim": torch.cat(top_sim).numpy(),
           "top_idx": torch.cat(top_idx).numpy(), "top_bin": torch.cat(top_bin).numpy(), "has_pairs": True}
    if true_idx is not None:
        out["true_sim"] = torch.cat(true_sim).numpy(); out["true_bin"] = torch.cat(true_bin).numpy()
        out["indices"] = true_idx
    return out


def evaluate(db_np, queries, part):
    D = db_np.shape[1] // 2
    sl = {"cls": slice(0, D), "gem": slice(D, 2 * D), "full": slice(0, 2 * D)}[part]
    db = norm(torch.from_numpy(np.ascontiguousarray(db_np[:, sl])).float().to(DEV))
    res, pairs, per = {}, {}, {}
    for n in NAMES:
        (qi, idx_in), (qo, _) = queries["in"][n], queries["out"][n]
        in_d = search(db, np.ascontiguousarray(qi[:, sl]), idx_in)
        out_d = search(db, np.ascontiguousarray(qo[:, sl]), None)
        in_o = rb.outcomes(in_d)
        per[n] = (in_o, out_d["top_sim"][:, 0])
        pairs[n] = rb.pair_counts(in_d, out_d)
    pairs["ALL"] = {k: sum(p[k] for p in pairs.values()) if k == "hist"
                    else np.concatenate([p[k] for p in pairs.values()]) for k in ("hist", "true_bin", "out_top_bin")}
    per["ALL"] = ({k: np.concatenate([p[0][k] for p in per.values()]) for k in next(iter(per.values()))[0]},
                  np.concatenate([p[1] for p in per.values()]))
    for n, (in_o, out_s) in per.items():
        curve = rb.pair_curve(pairs[n])
        b = rb.best_bin(curve)
        res[n] = {"pair_best_f1": float(curve["f1"][b]), "pair_best_threshold": rb.bin_threshold(b, rb.SIM_BINS),
                  "top1": float(np.mean(in_o["correct"])), "auc": rb.curve_metrics(in_o, out_s)["auc"]}
    return res


results = {}
for label in LABELS:
    with np.load(rb.database_path(root, label)) as d:
        db_np = d["features"].astype(np.float32)
    queries = {s: load_queries(label, s) for s in ("in", "out")}
    results[label] = {}
    for part in ("full", "cls", "gem"):
        results[label][part] = evaluate(db_np, queries, part)
        print(label, part, {n: round(v["pair_best_f1"], 4) for n, v in results[label][part].items()}, flush=True)
    # Database also rounded to fp16 (queries already are): fully half-precision storage.
    results[label]["full_fp16db"] = evaluate(db_np.astype(np.float16).astype(np.float32), queries, "full")
    print(label, "full_fp16db", {n: round(v["pair_best_f1"], 4) for n, v in results[label]["full_fp16db"].items()}, flush=True)
    json.dump(results, open(out_path, "w"), indent=1)
