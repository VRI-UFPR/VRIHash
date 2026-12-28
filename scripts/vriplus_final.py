"""Final numbers for VRIHash+ (whitening + NES + score normalization [+ query crops]).

(a) Protocol, full 20k+20k queries, 4-rotation reference registration (stored base hashes;
    whitening/NES/score normalization are applied on top of the stored CLS+GeM descriptor).
(b) Advanced preview set (500+500 x 20 settings) with query crops: per-setting F1/top-1 and the
    per-query decisions needed for the PDQ-first cascade.
(c) Hashing time of the full pipeline (forward, crops, post-processing) on the current device.
Usage (repo root): python scripts/vriplus_final.py <variants_dir> <out_json>
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
import run_benchmark as rb  # noqa: E402
import vri_variant_eval as ve  # noqa: E402

ROOT = "../assets/benchmark/DISC21_50k"
CFG = {"white": True, "nes": (10, 0.35), "scorenorm": (10, 1.0)}
MARGIN = 0.15
BIN = {"white": True, "dim": 256, "binar": True, "nes": (10, 0.35), "scorenorm": (10, 1.0)}


def pair_eval(post, db_orients, queries, cfg):
    """queries: {name: {"in": (x, idx), "out": (x, None)}} of raw base descriptors."""
    pairs, per, top1 = {}, {}, {}
    sn = cfg["scorenorm"]
    for name, sets in queries.items():
        res = {}
        for set_name, (x, idx) in sets.items():
            q = post(torch.from_numpy(x.astype(np.float32)))
            qn = post.bg_kth(q, sn[0])
            hist = torch.zeros(ve.NBINS, dtype=torch.int64)
            tops, topi, trueb, topb = [], [], [], []
            for s in range(0, len(q), 256):
                qq = q[s:s + 256].to(ve.DEV)
                sims = torch.stack([qq @ d.T for d in db_orients]).amax(0) - sn[1] * qn[s:s + 256].to(ve.DEV)[:, None]
                bins = ((sims.clamp(-1, 1) + 1) * (ve.NBINS / 2)).long().clamp_(0, ve.NBINS - 1)
                hist += torch.bincount(bins.flatten().cpu(), minlength=ve.NBINS)
                ts, ti = torch.topk(sims, 2, dim=1)
                tops.append(ts.cpu()); topi.append(ti.cpu()); topb.append(bins.amax(1).cpu())
                if idx is not None:
                    r = torch.arange(len(sims), device=ve.DEV)
                    trueb.append(bins[r, torch.from_numpy(idx[s:s + 256]).to(ve.DEV)].cpu())
            res[set_name] = {"pair_hist": hist.numpy(), "top_sim": torch.cat(tops).numpy(),
                             "top_idx": torch.cat(topi).numpy(), "top_bin": torch.cat(topb).numpy(), "has_pairs": True}
            if idx is not None:
                res[set_name]["true_bin"] = torch.cat(trueb).numpy()
                res[set_name]["indices"] = idx
        pairs[name] = rb.pair_counts(res["in"], res["out"])
        top1[name] = float(np.mean(res["in"]["top_idx"][:, 0] == res["in"]["indices"]))
    allc = {k: sum(p[k] for p in pairs.values()) if k == "hist" else np.concatenate([p[k] for p in pairs.values()])
            for k in ("hist", "true_bin", "out_top_bin")}
    pairs["ALL"] = allc
    out = {}
    for name, c in pairs.items():
        curve = rb.pair_curve(c)
        imp = c["hist"].sum() - len(c["true_bin"])
        fpr, tpr = curve["fp"] / imp, curve["tp"] / len(c["true_bin"])
        b = rb.best_bin(curve)
        row = {"f1": float(curve["f1"][b]), "pair_fpr_at_best": float(fpr[b]), "top1": top1.get(name)}
        for t in (1e-6, 1e-7, 1e-8):
            ok = np.where(fpr <= t)[0]
            row[f"tpr@{t:g}"] = float(tpr[ok].max()) if len(ok) else 0.0
        out[name] = row
    return out


def protocol(vdir, cfg):
    feats_bg = dict(np.load(os.path.join(vdir, "bg.npz")))
    post = ve.Post(ve.build(feats_bg, "base"), white=cfg.get("white"), dim=cfg.get("dim"),
                   nes=cfg.get("nes"), binar=cfg.get("binar"))
    with np.load(os.path.join(ROOT, "databases_orient", "DinoV3_vits16.npz")) as d:
        orients = d["features"]
    db_orients = [post(torch.from_numpy(o.astype(np.float32))).to(ve.DEV) for o in orients]
    names = rb.PROTOCOLS["vithash"]
    queries = {}
    for set_name in ("in", "out"):
        x, idx = {n: [] for n in names}, []
        folder = os.path.join(ROOT, "queries", "DinoV3_vits16", set_name)
        for f in sorted(os.listdir(folder)):
            with np.load(os.path.join(folder, f)) as d:
                if d["indices"][-1] >= 20000:
                    continue
                idx.append(d["indices"])
                for n in names:
                    x[n].append(d[f"{n}__emb"])
        idx = np.concatenate(idx)
        for n in names:
            queries.setdefault(n, {})[set_name] = (np.concatenate(x[n]), idx if set_name == "in" else None)
    return pair_eval(post, db_orients, queries, cfg)


def advanced(vdir):
    """Final config with crops on the advanced preview set, plus per-query identification decisions."""
    feats_db = dict(np.load(os.path.join(vdir, "db.npz")))
    feats_bg = dict(np.load(os.path.join(vdir, "bg.npz")))
    comps = ["cls12", "gem12", "crop_cls12", "crop_gem12"]
    queries = {"advanced": ve.load_queries(vdir, "advanced", comps)}
    cfg = dict(CFG, crops=True, crop_margin=MARGIN)
    post = ve.Post(ve.build(feats_bg, "base"), white=True, nes=CFG["nes"])
    db = post(ve.build(feats_db, "base"))
    data = queries["advanced"]
    pairs, perq, top1 = {}, {}, {}
    for name in sorted(data["in"]):
        res = {}
        for set_name in ("in", "out"):
            e = data[set_name][name]
            q = post(ve.build(e, "base"))
            c = torch.cat([torch.from_numpy(e["crop_cls12"].astype(np.float32)),
                           torch.from_numpy(e["crop_gem12"].astype(np.float32))], dim=-1)
            b, n, d = c.shape
            crops = post(c.reshape(b * n, d)).reshape(b, n, -1)
            qn = post.bg_kth(q, CFG["scorenorm"][0])
            res[set_name] = ve.search(db, q, crops, e["indices"] if set_name == "in" else None, qn, None,
                                      CFG["scorenorm"][1], MARGIN)
        pairs[name] = rb.pair_counts(res["in"], res["out"])
        top1[name] = float(np.mean(res["in"]["top_idx"][:, 0] == res["in"]["indices"]))
        perq[name] = {"in_top_sim": res["in"]["top_sim"][:, 0], "in_correct": res["in"]["top_idx"][:, 0] == res["in"]["indices"],
                      "out_top_sim": res["out"]["top_sim"][:, 0]}
    allc = {k: sum(p[k] for p in pairs.values()) if k == "hist" else np.concatenate([p[k] for p in pairs.values()])
            for k in ("hist", "true_bin", "out_top_bin")}
    f1 = {n: float(rb.pair_curve(c)["f1"].max()) for n, c in pairs.items()}
    f1["ALL"] = float(rb.pair_curve(allc)["f1"].max())
    return f1, top1, perq


def cascade(perq):
    """PDQ first, VRIHash+ for queries PDQ does not accept; identification-level F1 as in the preview."""
    import csv
    proot = "../assets/benchmark/preview"
    rep = sorted(os.listdir(os.path.join(proot, "reports")))[-1]
    thr = {r["method"]: float(r["global_threshold"]) for r in csv.DictReader(open(os.path.join(proot, "reports", rep, "metrics.csv")))
           if r["distortion"] == "ALL"}
    names = sorted(perq)
    pdq = rb.load_method(proot, "PDQhash", names)
    # VRIHash+ identification threshold: best pooled identification F1 over all settings.
    allin = {"score": np.concatenate([perq[n]["in_top_sim"] for n in names]),
             "correct": np.concatenate([perq[n]["in_correct"] for n in names])}
    allin["true_sim"] = allin["score"]; allin["best_other"] = allin["score"]
    t_v = rb.curve_metrics(allin, np.concatenate([perq[n]["out_top_sim"] for n in names]))["best_threshold"]

    def f1(tp, fp, n):
        p = tp / max(tp + fp, 1); r = tp / n
        return 2 * p * r / max(p + r, 1e-9)
    rows, tot = {}, {"pdq": [0, 0, 0], "vri": [0, 0, 0], "cascade": [0, 0, 0]}
    for n in names:
        pi, po = pdq["in"][n], pdq["out"][n]
        p_acc_in = pi["top_sim"][:, 0] >= thr["PDQhash"]; p_cor_in = pi["top_idx"][:, 0] == pi["indices"]
        p_acc_out = po["top_sim"][:, 0] >= thr["PDQhash"]
        v_acc_in = perq[n]["in_top_sim"] >= t_v; v_cor_in = perq[n]["in_correct"]
        v_acc_out = perq[n]["out_top_sim"] >= t_v
        N = len(p_acc_in)
        for key, (acc_in, cor_in, acc_out) in {
            "pdq": (p_acc_in, p_acc_in & p_cor_in, p_acc_out),
            "vri": (v_acc_in, v_acc_in & v_cor_in, v_acc_out),
            "cascade": (p_acc_in | v_acc_in, (p_acc_in & p_cor_in) | (~p_acc_in & v_acc_in & v_cor_in), p_acc_out | v_acc_out),
        }.items():
            tp = int(cor_in.sum()); fp = int((acc_in & ~cor_in).sum() + acc_out.sum())
            rows.setdefault(n, {})[key] = f1(tp, fp, N)
            tot[key][0] += tp; tot[key][1] += fp; tot[key][2] += N
    rows["ALL"] = {k: f1(*v) for k, v in tot.items()}
    return rows


def timing(model_name="facebook/dinov3-vits16-pretrain-lvd1689m"):
    from transformers import AutoImageProcessor, AutoModel
    m = AutoModel.from_pretrained(model_name).to(ve.DEV).eval()
    proc = AutoImageProcessor.from_pretrained(model_name, size={"height": 512, "width": 512})
    man = json.load(open(os.path.join(ROOT, "manifest.json")))
    ims = [rb.load_rgb(p) for p in man["in"][:60]]
    sync = torch.mps.synchronize if ve.DEV == "mps" else (lambda: None)
    t_full, t_crop = [], []
    for im in ims:
        w, h = im.size
        boxes = [(0, 0, w // 2, h // 2), (w // 2, 0, w, h // 2), (0, h // 2, w // 2, h), (w // 2, h // 2, w, h),
                 (w // 4, h // 4, 3 * w // 4, 3 * h // 4)]
        t = time.perf_counter()
        with torch.no_grad():
            m(pixel_values=proc(images=im, return_tensors="pt")["pixel_values"].to(ve.DEV))
        sync(); t_full.append(time.perf_counter() - t)
        t = time.perf_counter()
        with torch.no_grad():
            m(pixel_values=proc(images=[im.crop(b) for b in boxes], return_tensors="pt")["pixel_values"].to(ve.DEV))
        sync(); t_crop.append(time.perf_counter() - t)
    return {"full_ms": float(np.mean(t_full[10:]) * 1000), "crops_ms": float(np.mean(t_crop[10:]) * 1000)}


def main():
    vdir, out = sys.argv[1], sys.argv[2]
    result = {"protocol_vriplus_4or": protocol(vdir, CFG)}
    print("protocol VRIHash+ (4 rot):", {k: round(v["f1"], 4) for k, v in result["protocol_vriplus_4or"].items()}, flush=True)
    result["protocol_vriplus_bin256_4or"] = protocol(vdir, BIN)
    print("protocol VRIHash+ bin256 (4 rot):", {k: round(v["f1"], 4) for k, v in result["protocol_vriplus_bin256_4or"].items()}, flush=True)
    f1, top1, perq = advanced(vdir)
    result["advanced_f1"], result["advanced_top1"] = f1, top1
    print("advanced:", {k: round(v, 3) for k, v in f1.items()}, flush=True)
    result["cascade"] = cascade(perq)
    print("cascade ALL:", result["cascade"]["ALL"], flush=True)
    result["timing"] = timing()
    print("timing:", result["timing"], flush=True)
    json.dump(result, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
