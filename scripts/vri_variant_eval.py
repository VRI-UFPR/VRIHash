"""Evaluate VRIHash descriptor recipes x post-processing on the features from vri_variants.py.

Recipes combine stored components (layers, pooling, resolution); post-processing is learned on the
background set only (PCA whitening, negative embedding subtraction, score normalization, binarization);
query crops take the max similarity over the full query and five crops. Pair-level F1 (per distortion
and pooled with one threshold) and top-1 use the same counting as run_benchmark.py.
Usage (repo root): python scripts/vri_variant_eval.py <variants_dir> <out_json> [--configs name ...]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
import run_benchmark as rb  # noqa: E402

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
NBINS = 4000
RECIPES = {
    "base": ["cls12", "gem12"],
    "cls": ["cls12"],
    "gem": ["gem12"],
    "agem": ["cls12", "agem12"],
    "gemp6": ["cls12", "gem12p6"],
    "mean": ["cls12", "mean12"],
    "L11+12": ["cls11", "gem11", "cls12", "gem12"],
    "L10-12": ["cls10", "gem10", "cls11", "gem11", "cls12", "gem12"],
    "L8+12": ["cls8", "gem8", "cls12", "gem12"],
    "res320": ["cls12_320", "gem12_320"],
    "res224": ["cls12_224", "gem12_224"],
}


def l2(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


MULTISCALE = {"ms512+320": ["base", "res320"], "ms3": ["base", "res320", "res224"]}


def build(feats, recipe, blocknorm=False):
    if recipe in MULTISCALE:                                   # test-time multi-scale: average of descriptors
        return l2(sum(l2(build(feats, r, blocknorm)) for r in MULTISCALE[recipe]))
    parts = [torch.from_numpy(feats[k].astype(np.float32)) for k in RECIPES[recipe]]
    if blocknorm:
        parts = [l2(p) for p in parts]
    return torch.cat(parts, dim=-1)


class Post:
    """Background-learned transforms: whitening (dim, power), NES (k, beta), binarization."""

    def __init__(self, bg, white=None, dim=None, power=0.5, nes=None, binar=None):
        self.white, self.nes, self.binar = white, nes, binar
        bg = l2(bg)
        if white:
            self.mu = bg.mean(0, keepdim=True)
            cov = torch.cov((bg - self.mu).T.double())
            eig, vec = torch.linalg.eigh(cov)
            order = torch.argsort(eig, descending=True)[: dim or bg.shape[1]]
            self.P = (vec[:, order] / (eig[order].clamp_min(1e-9) ** power)).float()
        self.bg = self._white(bg)
        self.bg_dev = l2(self.bg).to(DEV)
        # Score normalization compares queries with the background in the final (possibly binary) space.
        self.bg_final = (torch.sign(self.bg_dev) / np.sqrt(self.bg_dev.shape[1])) if binar else self.bg_dev

    def _white(self, x):
        return l2((l2(x) - self.mu) @ self.P) if self.white else l2(x)

    def __call__(self, x):
        x = self._white(x)
        if self.nes:
            k, beta = self.nes
            out = []
            for s in range(0, len(x), 4096):
                xs = x[s:s + 4096].to(DEV)
                idx = torch.topk(xs @ self.bg_dev.T, k, dim=1).indices
                out.append(l2(xs - beta * self.bg_dev[idx].mean(1)).cpu())
            x = torch.cat(out)
        if self.binar:
            x = torch.sign(x) / np.sqrt(x.shape[1])
        return x

    def bg_kth(self, x, k):
        """Similarity of each (already transformed) vector to its k-th nearest background image."""
        out = []
        for s in range(0, len(x), 4096):
            out.append(torch.topk(x[s:s + 4096].to(DEV) @ self.bg_final.T, k, dim=1).values[:, -1].cpu())
        return torch.cat(out)


def load_queries(vdir, tag, comps):
    qdir = os.path.join(vdir, "queries")
    files = sorted(f for f in os.listdir(qdir) if f.startswith(tag + "_"))
    data = {"in": {}, "out": {}}
    for f in files:
        set_name = f.split("_")[1]
        with np.load(os.path.join(qdir, f)) as d:
            names = sorted({k.split("__")[0] for k in d.files if "__" in k})
            for n in names:
                e = data[set_name].setdefault(n, {"indices": [], **{c: [] for c in comps}})
                e["indices"].append(d["indices"])
                for c in comps:
                    e[c].append(d[f"{n}__{c}"])
    return {s: {n: {k: np.concatenate(v) for k, v in e.items()} for n, e in sd.items()} for s, sd in data.items()}


def search(db, q, crops, true_idx, qnorm, dbnorm, beta, crop_margin=0.0):
    hist = torch.zeros(NBINS, dtype=torch.int64)
    tops, topi, trueb, topb = [], [], [], []
    dbd = db.to(DEV)
    for s in range(0, len(q), 256):
        sims = q[s:s + 256].to(DEV) @ dbd.T
        if crops is not None:
            c = crops[s:s + 256].to(DEV)                       # (b, 5, d)
            sims = torch.maximum(sims, torch.einsum("bcd,nd->bcn", c, dbd).amax(1) - crop_margin)
        if qnorm is not None:
            sims = sims - beta * qnorm[s:s + 256].to(DEV)[:, None]
        bins = ((sims.clamp(-1, 1) + 1) * (NBINS / 2)).long().clamp_(0, NBINS - 1)
        hist += torch.bincount(bins.flatten().cpu(), minlength=NBINS)
        ts, ti = torch.topk(sims, 2, dim=1)
        tops.append(ts.cpu()); topi.append(ti.cpu()); topb.append(bins.amax(1).cpu())
        if true_idx is not None:
            r = torch.arange(len(sims), device=DEV)
            trueb.append(bins[r, torch.from_numpy(true_idx[s:s + 256]).to(DEV)].cpu())
    res = {"pair_hist": hist.numpy(), "top_sim": torch.cat(tops).numpy(), "top_idx": torch.cat(topi).numpy(),
           "top_bin": torch.cat(topb).numpy(), "has_pairs": True}
    if true_idx is not None:
        res["true_bin"] = torch.cat(trueb).numpy()
        res["indices"] = true_idx
    return res


def evaluate(cfg, feats_db, feats_bg, queries):
    recipe, bn = cfg.get("recipe", "base"), cfg.get("blocknorm", False)
    post = Post(build(feats_bg, recipe, bn), white=cfg.get("white"), dim=cfg.get("dim"),
                power=cfg.get("power", 0.5), nes=cfg.get("nes"), binar=cfg.get("binar"))
    db = post(build(feats_db, recipe, bn))
    sn = cfg.get("scorenorm")                                  # (k, beta)
    results = {}
    for tag, data in queries.items():
        pairs, top1 = {}, {}
        for name in sorted(data["in"]):
            per = {}
            for set_name in ("in", "out"):
                e = data[set_name][name]
                q = post(build(e, recipe, bn))
                crops = None
                if cfg.get("crops"):
                    c = torch.cat([torch.from_numpy(e["crop_cls12"].astype(np.float32)),
                                   torch.from_numpy(e["crop_gem12"].astype(np.float32))], dim=-1)
                    b, n, d = c.shape
                    crops = post(c.reshape(b * n, d)).reshape(b, n, -1)
                qn = post.bg_kth(q, sn[0]) if sn else None
                per[set_name] = search(db, q, crops, e["indices"] if set_name == "in" else None, qn, None,
                                       sn[1] if sn else 0, cfg.get("crop_margin", 0.0))
            pairs[name] = rb.pair_counts(per["in"], per["out"])
            top1[name] = float(np.mean(per["in"]["top_idx"][:, 0] == per["in"]["indices"]))
        allc = {k: sum(p[k] for p in pairs.values()) if k == "hist" else np.concatenate([p[k] for p in pairs.values()])
                for k in ("hist", "true_bin", "out_top_bin")}
        f1 = {n: float(rb.pair_curve(c)["f1"].max()) for n, c in pairs.items()}
        results[tag] = {"f1": f1, "top1": top1, "pooled_f1": float(rb.pair_curve(allc)["f1"].max()),
                        "mean_f1": float(np.mean(list(f1.values())))}
    return results


CONFIGS = {
    "base": {},
    "cls": {"recipe": "cls"}, "gem": {"recipe": "gem"}, "agem": {"recipe": "agem"},
    "gemp6": {"recipe": "gemp6"}, "mean": {"recipe": "mean"},
    "L11+12": {"recipe": "L11+12"}, "L10-12": {"recipe": "L10-12"}, "L8+12": {"recipe": "L8+12"},
    "L11+12_bn": {"recipe": "L11+12", "blocknorm": True},
    "res320": {"recipe": "res320"}, "res224": {"recipe": "res224"},
    "ms512+320": {"recipe": "ms512+320"}, "ms3": {"recipe": "ms3"},
    "white": {"white": True}, "white_p25": {"white": True, "power": 0.25},
    "white256": {"white": True, "dim": 256}, "white128": {"white": True, "dim": 128},
    "nes": {"nes": (10, 0.35)}, "white+nes": {"white": True, "nes": (10, 0.35)},
    "scorenorm": {"scorenorm": (10, 1.0)}, "white+scorenorm": {"white": True, "scorenorm": (10, 1.0)},
    "crops": {"crops": True}, "white+crops": {"white": True, "crops": True},
    "bin256": {"white": True, "dim": 256, "binar": True}, "bin512": {"white": True, "dim": 512, "binar": True},
    "white+crops+scorenorm": {"white": True, "crops": True, "scorenorm": (10, 1.0)},
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("vdir")
    parser.add_argument("out_json")
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS))
    parser.add_argument("--tags", nargs="+", default=["protocol", "advanced"])
    args = parser.parse_args()
    comps = sorted({c for r in RECIPES.values() for c in r} | {"crop_cls12", "crop_gem12"})
    feats_db = dict(np.load(os.path.join(args.vdir, "db.npz")))
    feats_bg = dict(np.load(os.path.join(args.vdir, "bg.npz")))
    queries = {t: load_queries(args.vdir, t, comps) for t in args.tags}
    results = json.load(open(args.out_json)) if os.path.exists(args.out_json) else {}
    for name in args.configs:
        cfg = dict(CONFIGS[name]) if name in CONFIGS else json.loads(name)
        name = name if name in CONFIGS else "+".join(f"{k}={v}" for k, v in cfg.items())
        if "white" in cfg and len(feats_bg[next(iter(feats_bg))]) < 1000:
            continue
        results[name] = evaluate(cfg, feats_db, feats_bg, queries)
        r = results[name]
        print(f"{name:24s} " + "  ".join(f"{t}: mean {r[t]['mean_f1']:.4f} pooled {r[t]['pooled_f1']:.4f}" for t in r), flush=True)
        json.dump(results, open(args.out_json, "w"), indent=1)


if __name__ == "__main__":
    main()
