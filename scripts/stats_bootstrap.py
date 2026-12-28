"""Statistical inference for the paper: cluster bootstrap, paired differences, and cross-fitted thresholds.

Design.
* Unit of resampling: the source image. Query i of every setting is a distortion of the same source image,
  and matching (IN) and non-matching (OUT) queries come from disjoint image sets, so IN and OUT source images
  are resampled independently, in blocks of BLOCK consecutive indices, jointly across all settings.
* Paired: every method is evaluated on the same bootstrap replicates, so differences between methods are
  computed replicate by replicate.
* Threshold selection is part of the estimator: tau maximizing the (pooled or per-setting) pair-level F1 is
  re-selected in each replicate. Cross-fitting: tau is selected on even blocks and evaluated on odd blocks and
  vice versa; the two F1-scores are averaged.
For each method, one GPU pass stores per-block histograms of all query-reference similarities (IN and OUT)
and of the similarity to the true reference (IN), from which the pair-level F1 at any threshold follows.

Usage (repo root): python scripts/stats_bootstrap.py <out_json> [--reps 1000]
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

ROOT = "../assets/benchmark/DISC21_50k"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
BLOCK = 100
PROTOCOL = rb.PROTOCOLS["vithash"]
ADVANCED = ["noise-10", "noise-25", "noise-50", "watermark-0_3", "watermark-0_5", "watermark-0_7",
            "overlay-0_3", "overlay-0_5", "overlay-0_7", "collage-2", "collage-3", "occlusion-0_3", "occlusion-0_5",
            "patch_shuffle-4", "patch_shuffle-8", "pixelate-16", "pixelate-32", "solarize-0", "solarize-64", "solarize-128"]
BENCH = {"protocol": (PROTOCOL, 20000), "advanced": (ADVANCED, 10000)}
# Queries used while designing VRIHash (variant exploration, 320 vs. 512 input, score-normalization weight):
# the first 1,000 protocol and the first 500 advanced matching/non-matching queries. "heldout" estimates
# exclude their blocks.
DESIGN_BLOCKS = {"protocol": 1000 // BLOCK, "advanced": 500 // BLOCK}
VRI_CFG = {"base": {}, "white": {"white": True}, "white+nes": {"white": True, "nes": (10, 0.35)},
           "vrihash": {"white": True, "nes": (10, 0.35), "scorenorm": (10, 1.0)}}


def load_queries(label, names, limit):
    out = {}
    for s in ("in", "out"):
        per, idx = {n: [] for n in names}, []
        folder = os.path.join(ROOT, "queries", label, s)
        for f in sorted(os.listdir(folder)):
            if not f.endswith(".npz") or f.endswith(".tmp.npz"):
                continue
            with np.load(os.path.join(folder, f)) as d:
                if d["indices"][-1] >= limit:
                    continue
                if not all(f"{n}__emb" in d.files for n in names):
                    continue
                idx.append(d["indices"])
                for n in names:
                    per[n].append(d[f"{n}__emb"])
        out[s] = ({n: np.concatenate(v) for n, v in per.items()}, np.concatenate(idx))
    return out


class Method:
    """Turns stored hashes into (query matrix, list of reference matrices, offset, sims->bins)."""

    def __init__(self, label, kind, orients=1, complement=False, vri=None):
        self.label, self.kind, self.orients, self.complement, self.vri = label, kind, orients, complement, vri

    def prepare(self, bench):
        if self.orients > 1:
            with np.load(os.path.join(ROOT, "databases_orient", f"{self.label}.npz")) as d:
                dbs = list(d["features"][: self.orients])
        else:
            dbs = [np.load(os.path.join(ROOT, "databases", f"{self.label}.npz"))["features"]]
        if self.kind == "binary":
            self.bits = dbs[0].shape[1]
            self.nbins = self.bits + 1
            self.dbs = [torch.from_numpy(d.astype(np.float32) * 2 - 1).to(DEV) for d in dbs]
            self.post = None
        else:
            self.nbins = ve.NBINS
            cfg = VRI_CFG[self.vri] if self.vri else {}
            if self.vri:
                bg = np.load(os.path.join(ROOT, f"background_{self.label}.npz"))["features"]
                self.post = ve.Post(torch.from_numpy(bg.astype(np.float32)), white=cfg.get("white"), nes=cfg.get("nes"))
            else:
                self.post = lambda x: ve.l2(x)
            self.sn = cfg.get("scorenorm")
            self.dbs = [self.post(torch.from_numpy(d.astype(np.float32))).to(DEV) for d in dbs]

    def queries(self, raw):
        if self.kind == "binary":
            q = np.unpackbits(raw, axis=1)[:, : self.bits] if raw.dtype == np.uint8 else raw
            return torch.from_numpy(q.astype(np.float32) * 2 - 1), torch.zeros(len(q))
        q = self.post(torch.from_numpy(raw.astype(np.float32)))
        off = self.post.bg_kth(q, self.sn[0]) * self.sn[1] if self.sn else torch.zeros(len(q))
        return q, off

    def bins(self, q, off):
        sims = torch.stack([q @ d.T for d in self.dbs]).amax(0)
        if self.kind == "binary":
            if self.complement:
                sims = torch.maximum(sims, -sims)
            return ((sims + self.bits) / 2).round().long(), (sims + self.bits) / (2 * self.bits)
        sims = sims - off[:, None]
        return ((sims.clamp(-1, 1) + 1) * (ve.NBINS / 2)).long().clamp_(0, ve.NBINS - 1), sims


def histograms(method, bench):
    names, limit = BENCH[bench]
    data = load_queries(method.label, names, limit)
    nblk = limit // BLOCK
    nb = method.nbins
    H = {s: np.zeros((len(names), nblk, nb), np.int32) for s in ("in", "out")}
    T = np.zeros((len(names), nblk, nb), np.int32)
    ident = {}                                       # per-query best score and correctness (identification)
    for s in ("in", "out"):
        raw, idx = data[s]
        for j, n in enumerate(names):
            q, off = method.queries(raw[n])
            best, correct = [], []
            for st in range(0, len(q), 200):
                b, sims = method.bins(q[st:st + 200].to(DEV), off[st:st + 200].to(DEV))
                # Histograms are counted on the CPU: MPS bincount with very large outputs stalls.
                blk = idx[st:st + 200] // BLOCK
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
            ident.setdefault(n, {})[s] = (np.concatenate(best), np.concatenate(correct), idx // BLOCK)
    return {"H_in": H["in"], "H_out": H["out"], "T": T, "ident": ident, "names": names}


def f1_curves(hin, hout, t, n_in):
    """hin/hout/t: (..., nb) weighted sums; returns F1 for every 'score >= bin' threshold."""
    tp = torch.flip(torch.cumsum(torch.flip(t, [-1]), -1), [-1])
    allp = torch.flip(torch.cumsum(torch.flip(hin + hout, [-1]), -1), [-1])
    fp = allp - tp
    fn = n_in[..., None] - tp
    return 2 * tp / (2 * tp + fp + fn).clamp_min(1e-9)


def replicate_f1(h, W_in, W_out):
    """Pooled and per-setting best F1 for replicate weights W (R, nblk). Returns (R,), (R, S)."""
    Hin = torch.from_numpy(h["H_in"]).float().to(DEV); Hout = torch.from_numpy(h["H_out"]).float().to(DEV)
    T = torch.from_numpy(h["T"]).float().to(DEV)
    pooled, per = [], []
    for r0 in range(0, W_in.shape[0], 50):
        wi = W_in[r0:r0 + 50].to(DEV); wo = W_out[r0:r0 + 50].to(DEV)
        hin = torch.einsum("rb,sbn->rsn", wi, Hin); hout = torch.einsum("rb,sbn->rsn", wo, Hout)
        t = torch.einsum("rb,sbn->rsn", wi, T)
        n_in = (wi.sum(1) * BLOCK)[:, None].expand(-1, Hin.shape[0])
        per.append(f1_curves(hin, hout, t, n_in).amax(-1).cpu())
        pooled.append(f1_curves(hin.sum(1), hout.sum(1), t.sum(1), n_in.sum(1)).amax(-1).cpu())
    return torch.cat(pooled).numpy(), torch.cat(per).numpy()


def crossfit(h):
    """2-fold cross-fitted pooled F1: tau from even blocks applied to odd blocks and vice versa."""
    nblk = h["T"].shape[1]
    res = []
    for sel in (0, 1):
        a = torch.tensor([(b % 2) == sel for b in range(nblk)], dtype=torch.float32)
        def curve(w):
            hin = torch.einsum("b,sbn->sn", w, torch.from_numpy(h["H_in"]).float()).sum(0)
            hout = torch.einsum("b,sbn->sn", w, torch.from_numpy(h["H_out"]).float()).sum(0)
            t = torch.einsum("b,sbn->sn", w, torch.from_numpy(h["T"]).float()).sum(0)
            n_in = torch.tensor(float(w.sum() * BLOCK * h["T"].shape[0]))
            return f1_curves(hin, hout, t, n_in)
        tau = int(torch.argmax(curve(a)))
        res.append(float(curve(1 - a)[tau]))
    return float(np.mean(res))


def ident_f1_weighted(score, correct, is_in, w, thr):
    acc = score >= thr
    tp = np.sum(w * (acc & correct & is_in)); fp = np.sum(w * (acc & ~(correct & is_in)))
    n = np.sum(w * is_in)
    p = tp / max(tp + fp, 1e-9); r = tp / max(n, 1e-9)
    return 2 * p * r / max(p + r, 1e-9)


def best_threshold(score, correct, is_in, w):
    order = np.argsort(-score, kind="stable")
    s, c, i, ww = score[order], correct[order], is_in[order], w[order]
    tp = np.cumsum(ww * (c & i)); fp = np.cumsum(ww * ~(c & i)); n = np.sum(ww * i)
    f1 = 2 * tp / np.maximum(tp + fp + n, 1e-9)
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    return s[last][np.argmax(f1[last])]


def cascade_bootstrap(stages, reps, rng, nblk):
    """Identification F1 of single stages and PDQ-first cascades with thresholds re-selected per replicate."""
    names = sorted(next(iter(stages.values())))
    def flat(st):
        sc, co, ii, bl = [], [], [], []
        for n in names:
            for s in ("in", "out"):
                a, b, c = stages[st][n][s]
                sc.append(a); co.append(b); ii.append(np.full(len(a), s == "in")); bl.append(c + (0 if s == "in" else nblk))
        return np.concatenate(sc), np.concatenate(co), np.concatenate(ii), np.concatenate(bl)
    F = {k: flat(k) for k in stages}
    blocks = F[next(iter(F))][3]
    combos = {"pdq": ["pdq"], "vrihash": ["vrihash"], "sscd": ["sscd"], "pdq>vrihash": ["pdq", "vrihash"], "pdq>sscd": ["pdq", "sscd"]}
    out = {c: [] for c in combos}
    for r in range(reps + 1):
        if r == 0:
            wb = np.ones(2 * nblk)
        else:
            wb = np.concatenate([np.bincount(rng.integers(0, nblk, nblk), minlength=nblk),
                                 np.bincount(rng.integers(0, nblk, nblk), minlength=nblk)]).astype(float)
        w = wb[blocks]
        thr = {k: best_threshold(F[k][0], F[k][1], F[k][2], w) for k in F}
        for c, chain in combos.items():
            acc = np.zeros(len(w), bool); cor = np.zeros(len(w), bool)
            for k in chain:
                a = F[k][0] >= thr[k]
                cor |= ~acc & a & F[k][1] & F[k][2]
                acc |= a
            is_in = F[chain[0]][2]
            tp = np.sum(w * cor); fp = np.sum(w * (acc & ~cor)); n = np.sum(w * is_in)
            p = tp / max(tp + fp, 1e-9); rr = tp / n
            out[c].append(2 * p * rr / max(p + rr, 1e-9))
    return {c: np.array(v) for c, v in out.items()}


def summarize(point, reps, level=95):
    lo, hi = np.percentile(reps, [(100 - level) / 2, 100 - (100 - level) / 2])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def holm(pvals):
    order = sorted(pvals, key=pvals.get)
    m, adj, run = len(order), {}, 0.0
    for i, k in enumerate(order):
        run = max(run, (m - i) * pvals[k])
        adj[k] = min(1.0, run)
    return adj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--reps", type=int, default=1000)
    parser.add_argument("--main-only", action="store_true", help="Skip the ablation variants.")
    parser.add_argument("--save-replicates", default=None,
                        help="Write per-setting replicate F1 of every method (npz) for tie analysis.")
    args = parser.parse_args()
    rng = np.random.default_rng(2026)
    methods = {
        "protocol": {"pHash": Method("Phash_256", "binary", 8), "dHash": Method("Dhash_256", "binary", 8),
                     "PDQ": Method("PDQhash", "binary", 8), "ViTHash": Method("Vit", "emb"), "SSCD": Method("SSCD", "emb"),
                     "VRIHash": Method("VRIHashFastBase", "emb", 4, vri="vrihash"),
                     "abl:base": Method("VRIHashFastBase", "emb", 1, vri="base"),
                     "abl:white": Method("VRIHashFastBase", "emb", 1, vri="white"),
                     "abl:white+nes": Method("VRIHashFastBase", "emb", 1, vri="white+nes"),
                     "abl:vrihash": Method("VRIHashFastBase", "emb", 1, vri="vrihash")},
        "advanced": {"pHash": Method("Phash_256", "binary", 1, True), "dHash": Method("Dhash_256", "binary", 1, True),
                     "PDQ": Method("PDQhash", "binary", 1, True), "ViTHash": Method("Vit", "emb"), "SSCD": Method("SSCD", "emb"),
                     "VRIHash": Method("VRIHashFastBase", "emb", 1, vri="vrihash"),
                     "abl:base": Method("VRIHashFastBase", "emb", 1, vri="base"),
                     "abl:white": Method("VRIHashFastBase", "emb", 1, vri="white"),
                     "abl:white+nes": Method("VRIHashFastBase", "emb", 1, vri="white+nes")},
    }
    result = {}
    for bench, ms in methods.items():
        names, limit = BENCH[bench]
        nblk = limit // BLOCK
        W_in = torch.zeros(args.reps + 1, nblk); W_out = torch.zeros(args.reps + 1, nblk)
        W_in[0] = 1; W_out[0] = 1
        for r in range(1, args.reps + 1):
            W_in[r] = torch.bincount(torch.from_numpy(rng.integers(0, nblk, nblk)), minlength=nblk).float()
            W_out[r] = torch.bincount(torch.from_numpy(rng.integers(0, nblk, nblk)), minlength=nblk).float()
        pooled, per, idents, cross, held = {}, {}, {}, {}, {}
        keep = torch.ones(1, nblk); keep[0, :DESIGN_BLOCKS[bench]] = 0
        for name, m in ms.items():
            if name == "abl:vrihash" and bench == "advanced":
                continue
            if args.main_only and name.startswith("abl:"):
                continue
            m.prepare(bench)
            h = histograms(m, bench)
            pooled[name], per[name] = replicate_f1(h, W_in, W_out)
            cross[name] = crossfit(h)
            held[name] = float(replicate_f1(h, keep, keep)[0][0])
            idents[name] = h["ident"]
            print(bench, name, f"pooled {pooled[name][0]:.4f} [{np.percentile(pooled[name][1:], 2.5):.4f}, "
                  f"{np.percentile(pooled[name][1:], 97.5):.4f}] cross-fitted {cross[name]:.4f}", flush=True)
        if args.save_replicates:
            np.savez(args.save_replicates.replace(".npz", f"_{bench}.npz"), names=np.array(names),
                     **{f"per__{k}": v for k, v in per.items()}, **{f"pooled__{k}": v for k, v in pooled.items()})
        if args.main_only:
            result[bench] = {"methods": {k: {"pooled": summarize(v[0], v[1:])} for k, v in pooled.items()}}
            json.dump(result, open(args.out, "w"), indent=1)
            continue
        if bench == "protocol":
            pooled["abl:vrihash"] = pooled.get("abl:vrihash")
        r = {"methods": {}, "differences": {}, "per_setting_differences": {}}
        for name in pooled:
            if pooled[name] is None:
                continue
            r["methods"][name] = {"pooled": summarize(pooled[name][0], pooled[name][1:]), "crossfit": cross.get(name),
                                  "heldout_design": held.get(name),
                                  "per_setting": {n: summarize(per[name][0, j], per[name][1:, j]) for j, n in enumerate(names)}}
        pairs = [("VRIHash", "SSCD"), ("VRIHash", "PDQ"), ("VRIHash", "ViTHash"), ("SSCD", "PDQ")]
        abl = "abl:vrihash" if bench == "protocol" else "VRIHash"
        steps = [("abl:white", "abl:base"), ("abl:white+nes", "abl:white"), (abl, "abl:white+nes"), (abl, "abl:base")]
        for a, b in pairs + steps:
            d = pooled[a] - pooled[b]
            r["differences"][f"{a} - {b}"] = {**summarize(d[0], d[1:]),
                                              "p_two_sided": float(min(1.0, 2 * min(np.mean(d[1:] <= 0), np.mean(d[1:] >= 0))))}
        for a, b in (("VRIHash", "SSCD"), ("VRIHash", "PDQ")):
            d = per[a] - per[b]
            r["per_setting_differences"][f"{a} - {b}"] = {n: summarize(d[0, j], d[1:, j]) for j, n in enumerate(names)}
        if bench == "advanced":
            cb = cascade_bootstrap({"pdq": idents["PDQ"], "vrihash": idents["VRIHash"], "sscd": idents["SSCD"]},
                                   args.reps, rng, nblk)
            r["cascade"] = {c: summarize(v[0], v[1:]) for c, v in cb.items()}
            for a, b in (("pdq>vrihash", "pdq"), ("pdq>vrihash", "pdq>sscd"), ("pdq>vrihash", "vrihash")):
                d = cb[a] - cb[b]
                r["cascade"][f"{a} - {b}"] = {**summarize(d[0], d[1:]),
                                              "p_two_sided": float(min(1.0, 2 * min(np.mean(d[1:] <= 0), np.mean(d[1:] >= 0))))}
        result[bench] = r
        json.dump(result, open(args.out, "w"), indent=1)
    if args.main_only:
        return
    # Holm correction over the pre-specified primary comparisons (both benchmarks).
    primary = {f"{b}: VRIHash - {o}": result[b]["differences"][f"VRIHash - {o}"]["p_two_sided"]
               for b in result for o in ("SSCD", "PDQ")}
    primary["advanced: cascade pdq>vrihash - pdq>sscd"] = result["advanced"]["cascade"]["pdq>vrihash - pdq>sscd"]["p_two_sided"]
    result["holm_primary"] = holm(primary)
    print("Holm-adjusted primary p-values:", {k: round(v, 4) for k, v in result["holm_primary"].items()})
    json.dump(result, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
