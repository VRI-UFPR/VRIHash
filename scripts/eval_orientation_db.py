"""Evaluate stored query hashes against orientation-registered databases.

Pair similarity = max over the reference's registered orientations. Reports the same metrics as
run_benchmark (pair-level F1 per distortion and pooled, top-1, identification AUC), plus TPR at low
pair-level FPR, and saves per-query top-2 results for cascade analysis.
Usage (repo root): python scripts/eval_orientation_db.py <out_dir> <label> [<label> ...] [--orientations K]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
import run_benchmark as rb  # noqa: E402

NAMES = rb.PROTOCOLS["vithash"]
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
BATCH = 256
LIMIT = 20000


def load_queries(root, label, set_name):
    folder = os.path.join(root, "queries", label, set_name)
    per = {n: [] for n in NAMES}
    idx = []
    for f in sorted(os.listdir(folder)):
        if not f.endswith(".npz") or f.endswith(".tmp.npz"):
            continue
        with np.load(os.path.join(folder, f)) as d:
            if d["indices"][-1] >= LIMIT:
                continue
            idx.append(d["indices"])
            for n in NAMES:
                per[n].append(d[f"{n}__emb"])
    return {n: np.concatenate(v) for n, v in per.items()}, np.concatenate(idx)


def prepare(x, kind, bits):
    if kind == "binary":
        x = np.unpackbits(x, axis=-1)[..., :bits] if x.dtype == np.uint8 else x.astype(np.uint8)
        return torch.from_numpy(x.astype(np.float32) * 2 - 1).to(DEV)
    t = torch.from_numpy(np.asarray(x, dtype=np.float32)).to(DEV)
    return t / t.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def search(db, q, kind, bits, true_idx):
    nbins = bits + 1 if kind == "binary" else rb.SIM_BINS
    hist = torch.zeros(nbins, dtype=torch.int64)
    out = {k: [] for k in ("top_sim", "top_idx", "top_bin", "true_sim", "true_bin")}
    for s in range(0, len(q), BATCH):
        qq = q[s:s + BATCH]
        sims = torch.stack([qq @ db[v].T for v in range(db.shape[0])]).amax(0)
        if kind == "binary":
            bins = ((sims + bits) / 2).round().long()          # = bits - hamming distance
            sims = bins.float() / bits
        else:
            bins = ((sims.clamp(-1, 1) + 1) * (rb.SIM_BINS / 2)).long().clamp_(max=rb.SIM_BINS - 1)
        hist += torch.bincount(bins.flatten().cpu(), minlength=nbins)
        ts, ti = torch.topk(sims, 2, dim=1)
        out["top_sim"].append(ts.cpu()); out["top_idx"].append(ti.cpu()); out["top_bin"].append(bins.amax(1).cpu())
        if true_idx is not None:
            rows = torch.arange(len(qq), device=DEV)
            cols = torch.from_numpy(true_idx[s:s + BATCH]).long().to(DEV)
            out["true_sim"].append(sims[rows, cols].cpu()); out["true_bin"].append(bins[rows, cols].cpu())
    res = {k: torch.cat(v).numpy() for k, v in out.items() if v}
    res["pair_hist"] = hist.numpy()
    res["has_pairs"] = True
    if true_idx is not None:
        res["indices"] = true_idx
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir")
    parser.add_argument("labels", nargs="+")
    parser.add_argument("--root", default="../assets/benchmark/DISC21_50k")
    parser.add_argument("--orientations", type=int, default=None, help="Use only the first K orientations.")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    for label in args.labels:
        with np.load(os.path.join(args.root, "databases_orient", f"{label}.npz")) as d:
            feats, kind, orients = d["features"], str(d["kind"]), list(d["orientations"])
        if args.orientations:
            feats, orients = feats[:args.orientations], orients[:args.orientations]
        bits = feats.shape[-1]
        tag = f"{label}__{len(orients)}or"
        db = prepare(feats, kind, bits)
        q_in, idx_in = load_queries(args.root, label, "in")
        q_out, _ = load_queries(args.root, label, "out")

        per, pairs, perquery = {}, {}, {}
        for n in NAMES:
            i = search(db, prepare(q_in[n], kind, bits), kind, bits, idx_in)
            o = search(db, prepare(q_out[n], kind, bits), kind, bits, None)
            per[n] = (rb.outcomes(i), o["top_sim"][:, 0])
            pairs[n] = rb.pair_counts(i, o)
            perquery[f"{n}__in_top_sim"], perquery[f"{n}__in_top_idx"] = i["top_sim"], i["top_idx"]
            perquery[f"{n}__in_true_sim"], perquery[f"{n}__out_top_sim"] = i["true_sim"], o["top_sim"]
        pairs["ALL"] = {k: sum(p[k] for p in pairs.values()) if k == "hist"
                        else np.concatenate([p[k] for p in pairs.values()]) for k in ("hist", "true_bin", "out_top_bin")}
        per["ALL"] = ({k: np.concatenate([p[0][k] for p in per.values()]) for k in next(iter(per.values()))[0]},
                      np.concatenate([p[1] for p in per.values()]))
        curves = {n: rb.pair_curve(c) for n, c in pairs.items()}
        gbin = rb.best_bin(curves["ALL"])
        summary = {"orientations": orients}
        for n, (in_o, out_s) in per.items():
            c = curves[n]
            b = rb.best_bin(c)
            imp = pairs[n]["hist"].sum() - len(pairs[n]["true_bin"])
            fpr, tpr = c["fp"] / imp, c["tp"] / len(pairs[n]["true_bin"])
            row = {"pair_best_f1": float(c["f1"][b]), "pair_best_threshold": rb.bin_threshold(b, len(c["f1"])),
                   "pair_best_recall": float(tpr[b]), "pair_fpr_at_best": float(fpr[b]),
                   "pair_global_f1": float(c["f1"][gbin]), "pair_fpr_at_global": float(fpr[gbin]),
                   "top1": float(np.mean(in_o["correct"])), "auc": rb.curve_metrics(in_o, out_s)["auc"]}
            for t in (1e-6, 1e-7, 1e-8):
                ok = np.where(fpr <= t)[0]
                row[f"tpr@{t:g}"] = float(tpr[ok].max()) if len(ok) else 0.0
            summary[n] = row
        summary["global_threshold"] = rb.bin_threshold(gbin, len(curves["ALL"]["f1"]))
        json.dump(summary, open(os.path.join(args.out_dir, f"{tag}.json"), "w"), indent=1)
        np.savez_compressed(os.path.join(args.out_dir, f"{tag}__perquery.npz"), **perquery)
        print(tag, {n: round(v["pair_best_f1"], 4) for n, v in summary.items() if isinstance(v, dict)}, flush=True)


if __name__ == "__main__":
    main()
