"""All paper numbers for the fast VRIHash (DINOv3 ViT-S/16, 320x320, fp16; no query crops).

Reads the run_benchmark outputs of `vrihash_fast_base` (raw CLS+GeM hashes), the 4-rotation
reference database and the background hashes, and applies the background post-processing
(whitening, negative embedding subtraction, score normalization; optional 256-bit binarization).
Reports, per configuration: protocol (20k+20k, with and without rotation registration) and advanced
preview (500+500 x 20) pair-level F1 per setting and pooled, top-1, low-FPR operating points, and the
PDQ-first cascade on the advanced preview.
Usage (repo root): python scripts/eval_vrihash_fast.py <out_json> [--advanced-root DIR --advanced-limit N]
"""
import csv
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
import run_benchmark as rb  # noqa: E402
import vri_variant_eval as ve  # noqa: E402

LABEL = "VRIHashFastBase"
MAIN = "../assets/benchmark/DISC21_50k"
PREVIEW = "../assets/benchmark/preview"
ADVANCED = None  # every folder found in the preview chunks
CONFIGS = {
    "base": {},
    "white": {"white": True},
    "white+nes": {"white": True, "nes": (10, 0.35)},
    "vrihash": {"white": True, "nes": (10, 0.35), "scorenorm": (10, 1.0)},
    "vrihash_bin512": {"white": True, "dim": 512, "binar": True, "nes": (10, 0.35), "scorenorm": (10, 1.0)},
    "vrihash_bin256": {"white": True, "dim": 256, "binar": True, "nes": (10, 0.35), "scorenorm": (10, 1.0)},
    "cls_only": {"part": "cls"},
    "gem_only": {"part": "gem"},
}


def part(x, which):
    d = x.shape[-1] // 2
    return {"cls": x[..., :d], "gem": x[..., d:]}.get(which, x)


def load(root, limit):
    names, data = None, {}
    for set_name in ("in", "out"):
        folder = os.path.join(root, "queries", LABEL, set_name)
        per, idx = {}, []
        for f in sorted(os.listdir(folder)):
            if not f.endswith(".npz") or f.endswith(".tmp.npz"):
                continue
            with np.load(os.path.join(folder, f)) as d:
                if d["indices"][-1] >= limit:
                    continue
                idx.append(d["indices"])
                for k in d.files:
                    if k.endswith("__emb"):
                        per.setdefault(k[:-5], []).append(d[k])
        data[set_name] = ({n: np.concatenate(v) for n, v in per.items()}, np.concatenate(idx))
    return data


def evaluate(cfg, bg, db_orients, data):
    which = cfg.get("part")
    post = ve.Post(torch.from_numpy(part(bg, which).astype(np.float32)), white=cfg.get("white"), dim=cfg.get("dim"),
                   nes=cfg.get("nes"), binar=cfg.get("binar"))
    dbs = [post(torch.from_numpy(part(o, which).astype(np.float32))).to(ve.DEV) for o in db_orients]
    sn = cfg.get("scorenorm")
    (q_in, idx_in), (q_out, _) = data["in"], data["out"]
    pairs, rows, perq = {}, {}, {}
    for name in sorted(q_in):
        res = {}
        for set_name, x, idx in (("in", q_in[name], idx_in), ("out", q_out[name], None)):
            q = post(torch.from_numpy(part(x, which).astype(np.float32)))
            off = post.bg_kth(q, sn[0]) * sn[1] if sn else torch.zeros(len(q))
            hist = torch.zeros(ve.NBINS, dtype=torch.int64)
            tops, topi, trueb, topb = [], [], [], []
            for s in range(0, len(q), 256):
                qq = q[s:s + 256].to(ve.DEV)
                sims = torch.stack([qq @ d.T for d in dbs]).amax(0) - off[s:s + 256].to(ve.DEV)[:, None]
                bins = ((sims.clamp(-1, 1) + 1) * (ve.NBINS / 2)).long().clamp_(0, ve.NBINS - 1)
                hist += torch.bincount(bins.flatten().cpu(), minlength=ve.NBINS)
                ts, ti = torch.topk(sims, 2, dim=1)
                tops.append(ts.cpu()); topi.append(ti.cpu()); topb.append(bins.amax(1).cpu())
                if idx is not None:
                    r = torch.arange(len(sims), device=ve.DEV)
                    trueb.append(bins[r, torch.from_numpy(idx[s:s + 256]).to(ve.DEV)].cpu())
            res[set_name] = {"pair_hist": hist.numpy(), "top_sim": torch.cat(tops).numpy(), "top_idx": torch.cat(topi).numpy(),
                             "top_bin": torch.cat(topb).numpy(), "has_pairs": True}
            if idx is not None:
                res[set_name].update(true_bin=torch.cat(trueb).numpy(), indices=idx)
        pairs[name] = rb.pair_counts(res["in"], res["out"])
        perq[name] = {"in_top_sim": res["in"]["top_sim"][:, 0], "in_correct": res["in"]["top_idx"][:, 0] == idx_in,
                      "out_top_sim": res["out"]["top_sim"][:, 0]}
        rows[name] = {"top1": float(np.mean(perq[name]["in_correct"]))}
    pairs["ALL"] = {k: sum(p[k] for p in pairs.values()) if k == "hist" else np.concatenate([p[k] for p in pairs.values()])
                    for k in ("hist", "true_bin", "out_top_bin")}
    for name, c in pairs.items():
        curve = rb.pair_curve(c)
        imp = c["hist"].sum() - len(c["true_bin"])
        fpr, tpr = curve["fp"] / imp, curve["tp"] / len(c["true_bin"])
        b = rb.best_bin(curve)
        row = rows.setdefault(name, {})
        row.update(f1=float(curve["f1"][b]), pair_fpr_at_best=float(fpr[b]))
        for t in (1e-6, 1e-7, 1e-8):
            ok = np.where(fpr <= t)[0]
            row[f"tpr@{t:g}"] = float(tpr[ok].max()) if len(ok) else 0.0
    return rows, perq


def cascade(perq, root, limit):
    names = sorted(perq)
    rep = sorted(os.listdir(os.path.join(root, "reports")))
    rep = next(r for r in reversed(rep) if any(row["method"] == "PDQhash" and row["distortion"] == names[0] for row in
                                               csv.DictReader(open(os.path.join(root, "reports", r, "metrics.csv")))))
    thr = {r["method"]: float(r["global_threshold"]) for r in csv.DictReader(open(os.path.join(root, "reports", rep, "metrics.csv")))
           if r["distortion"] == "ALL"}
    pdq = rb.load_method(root, "PDQhash", names, limit)
    allin = {"score": np.concatenate([perq[n]["in_top_sim"] for n in names]),
             "correct": np.concatenate([perq[n]["in_correct"] for n in names])}
    t_v = rb.curve_metrics(allin, np.concatenate([perq[n]["out_top_sim"] for n in names]))["best_threshold"]

    def f1(tp, fp, n):
        p = tp / max(tp + fp, 1); r = tp / n
        return 2 * p * r / max(p + r, 1e-9)
    rows, tot = {}, {k: [0, 0, 0] for k in ("pdq", "vrihash", "cascade")}
    for n in names:
        pi, po = pdq["in"][n], pdq["out"][n]
        pa, pc, pao = pi["top_sim"][:, 0] >= thr["PDQhash"], pi["top_idx"][:, 0] == pi["indices"], po["top_sim"][:, 0] >= thr["PDQhash"]
        va, vc, vao = perq[n]["in_top_sim"] >= t_v, perq[n]["in_correct"], perq[n]["out_top_sim"] >= t_v
        for key, (acc, cor, acco) in {"pdq": (pa, pa & pc, pao), "vrihash": (va, va & vc, vao),
                                      "cascade": (pa | va, (pa & pc) | (~pa & va & vc), pao | vao)}.items():
            tp = int(cor.sum()); fp = int((acc & ~cor).sum() + acco.sum())
            rows.setdefault(n, {})[key] = f1(tp, fp, len(pa))
            tot[key][0] += tp; tot[key][1] += fp; tot[key][2] += len(pa)
    rows["ALL"] = {k: f1(*v) for k, v in tot.items()}
    return rows


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--advanced-root", default=PREVIEW)
    parser.add_argument("--advanced-limit", type=int, default=500)
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS))
    args = parser.parse_args()
    out = args.out
    bg = np.load(os.path.join(MAIN, f"background_{LABEL}.npz"))["features"]
    with np.load(os.path.join(MAIN, "databases_orient", f"{LABEL}.npz")) as d:
        orients = list(d["features"])
    protocol, advanced = load(MAIN, 20000), load(args.advanced_root, args.advanced_limit)
    protocol = {s: ({n: x for n, x in v[0].items() if n in rb.PROTOCOLS["vithash"]}, v[1]) for s, v in protocol.items()}
    advanced = {s: ({n: x for n, x in v[0].items() if n not in rb.PROTOCOLS["vithash"]}, v[1]) for s, v in advanced.items()}
    result = {}
    for name in args.configs:
        cfg = CONFIGS[name]
        result[name] = {}
        for tag, data, dbs in (("protocol_4rot", protocol, orients), ("protocol_1rot", protocol, orients[:1]),
                               ("advanced", advanced, orients[:1])):
            if name.endswith("_only") and tag == "protocol_4rot":
                continue
            rows, perq = evaluate(cfg, bg, dbs, data)
            result[name][tag] = rows
            if name == "vrihash" and tag == "advanced":
                result["cascade"] = cascade(perq, args.advanced_root, args.advanced_limit)
        print(name, {t: round(r["ALL"]["f1"], 4) for t, r in result[name].items()}, flush=True)
    print("cascade ALL", {k: round(v, 3) for k, v in result["cascade"]["ALL"].items()})
    json.dump(result, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
