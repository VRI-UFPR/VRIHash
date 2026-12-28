"""Partial copies (collages, image-in-image, padding): query-crop matching for every method.

A partial copy covers only part of the query, so a global descriptor of the whole query misses it.
Query-crop matching also describes crops of the query and scores a pair by
    s(q, r) = max( s_full(q, r), max_j s_crop_j(q, r) - delta ),
applied identically to VRIHash (with its background post-processing; score normalization uses the full
query), SSCD (cosine), and hardened PDQ (complement matching). Crop sets: C5 = four quadrants + center,
C14 = C5 + 3x3 grid. Controls are non-partial edits from the paper, to measure what crops cost elsewhere.

Held-out design: queries from --start (default 45000, after the background set 25000-44999 of the
non-matching partition, so no query or collage distractor is a background image); delta is chosen per method and crop set on the
first --tune images and every reported number uses the remaining images.

Stages:
  hash   render + hash (full query and 14 crops) for all methods, resumable chunks
  eval   delta selection on the tuning split; per-query histograms on the evaluation split; paired
         image-level cluster bootstrap (tau re-selected per replicate); JSON summary
  time   per-image hashing time of full query + C5 / C14 crops (idle machine, batch of the crops)
Usage (repo root): python scripts/partial_copies.py hash|eval|time
"""
import argparse
import io
import json
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
import run_benchmark as rb  # noqa: E402
from ImageDistorter import apply_distortion, pick_distractor  # noqa: E402

ROOT = "../assets/benchmark/DISC21_50k"
OUT_DIR = "../assets/benchmark/partial_copies"
SEED = 20261025
CHUNK = 250
BIC = Image.BICUBIC


def picture_in_picture(im, rng, d):
    with Image.open(d(0)) as raw:
        canvas = raw.convert("RGB").resize(im.size, BIC)
    small = im.resize((max(1, im.width // 2), max(1, im.height // 2)), BIC)
    canvas.paste(small, (int(rng.integers(0, im.width - small.width + 1)), int(rng.integers(0, im.height - small.height + 1))))
    return canvas


def side_by_side(im, rng, d):
    with Image.open(d(0)) as raw:
        other = raw.convert("RGB").resize(im.size, BIC)
    canvas = Image.new("RGB", (2 * im.width, im.height))
    left = int(rng.integers(0, 2))
    canvas.paste(im, (0 if left else im.width, 0)); canvas.paste(other, (im.width if left else 0, 0))
    return canvas


def pad(im, rng, d):
    canvas = Image.new("RGB", (im.width * 2, im.height * 2))
    canvas.paste(im, (im.width // 2, im.height // 2))
    return canvas


def from_distorter(key, param):
    return lambda im, rng, d: apply_distortion(im, key, param, int(rng.integers(0, 2**31)), d)


EDITS = {
    "collage-2": ("partial", from_distorter("collage", 2)),
    "collage-3": ("partial", from_distorter("collage", 3)),
    "pip-0_5": ("partial", picture_in_picture),
    "side-by-side": ("partial", side_by_side),
    "pad-2x": ("partial", pad),
    "compression-50": ("control", lambda im, rng, d: im),          # JPEG 50 applied at encoding
    "noise-25": ("control", from_distorter("noise", 25)),
    "solarize-128": ("control", from_distorter("solarize", 128)),
    "patch_shuffle-4": ("control", from_distorter("patch_shuffle", 4)),
    "occlusion-0_3": ("control", from_distorter("occlusion", 0.3)),
}
NAMES = list(EDITS)
QUALITY = {"compression-50": 50}


def crop_boxes(w, h):
    boxes = [(0, 0, w // 2, h // 2), (w // 2, 0, w, h // 2), (0, h // 2, w // 2, h), (w // 2, h // 2, w, h),
             (w // 4, h // 4, 3 * w // 4, 3 * h // 4)]
    for j in range(3):
        for i in range(3):
            boxes.append((i * w // 3, j * h // 3, (i + 1) * w // 3, (j + 1) * h // 3))
    return boxes


# ----------------------------------------------------------------------------- hashing

_W = {}


def _init(distractors):
    from perception.hashers import PDQHash
    _W["distractors"] = distractors
    _W["pdq"] = PDQHash()


def _render(path, index, names):
    """JPEG of each edit, and PDQ bits of the decoded JPEG and of its 14 crops."""
    jpegs, bits = [], []
    with Image.open(path) as raw:
        image = raw.convert("RGB")
    for name in names:
        rng = np.random.default_rng([SEED, zlib.crc32(name.encode()), index])
        out = EDITS[name][1](image, rng, lambda o: pick_distractor(_W["distractors"], index, o, exclude=path))
        buf = io.BytesIO()
        out.convert("RGB").save(buf, format="JPEG", quality=QUALITY.get(name, 75))
        with Image.open(io.BytesIO(buf.getvalue())) as dec:
            dec = dec.convert("RGB")
            parts = [dec] + [dec.crop(b) for b in crop_boxes(*dec.size)]
            bits.append(np.stack([np.asarray(_W["pdq"].compute(p, hash_format="vector"), bool).reshape(-1) for p in parts]))
        jpegs.append(buf.getvalue())
    return jpegs, bits


def hash_stage(args):
    import attack_sweep as asw
    manifest = json.load(open(os.path.join(ROOT, "manifest.json")))
    distractors = manifest["out"][args.start + args.n:]          # disjoint from queries and background
    nets = asw.Nets()
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(distractors,)) as pool:
        for set_name in ("in", "out"):
            for c0 in range(args.start, args.start + args.n, CHUNK):
                idx = np.arange(c0, min(c0 + CHUNK, args.start + args.n))
                path = os.path.join(args.out_dir, "chunks", set_name, f"{c0:08d}.npz")
                if os.path.exists(path):
                    continue
                os.makedirs(os.path.dirname(path), exist_ok=True)
                rendered = list(pool.map(_render, [manifest[set_name][i] for i in idx], idx.tolist(),
                                         [NAMES] * len(idx), chunksize=4))
                arrays = {"indices": idx}
                for a, name in enumerate(NAMES):
                    sscd, vri = [], []
                    for r in rendered:
                        dec = Image.open(io.BytesIO(r[0][a])).convert("RGB")
                        parts = [dec] + [dec.crop(b) for b in crop_boxes(*dec.size)]
                        s, v = nets(parts)
                        sscd.append(s); vri.append(v)
                    arrays[f"{name}__sscd"] = np.stack(sscd).astype(np.float16)      # (n, 15, 512)
                    arrays[f"{name}__vri"] = np.stack(vri).astype(np.float16)        # (n, 15, 768)
                    arrays[f"{name}__pdq"] = np.stack([r[1][a] for r in rendered])    # (n, 15, 256)
                rb.save_npz(path, **arrays)
                print(f"[{set_name}] {c0} done", flush=True)


# ----------------------------------------------------------------------------- evaluation

DELTAS = [0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3]
CROPSETS = {"none": 0, "C5": 5, "C14": 14}
LO, NB = -0.2, 600                                     # similarity grid; scores below LO share the first bin


def load(out_dir, kind):
    data = {}
    for s in ("in", "out"):
        per, idx = {}, []
        folder = os.path.join(out_dir, "chunks", s)
        for f in sorted(os.listdir(folder)):
            if f.endswith(".tmp.npz"):
                continue
            with np.load(os.path.join(folder, f)) as d:
                idx.append(d["indices"])
                for n in NAMES:
                    per.setdefault(n, []).append(d[f"{n}__{kind}"])
        data[s] = ({n: np.concatenate(v) for n, v in per.items()}, np.concatenate(idx))
    return data


class Scorer:
    """Turns stored hashes of the full query and its crops into similarities against all references."""

    def __init__(self, method):
        import torch
        import vri_variant_eval as ve
        self.torch, self.ve, self.method = torch, ve, method
        dev = ve.DEV
        if method == "VRIHash":
            bg = np.load(os.path.join(ROOT, "background_VRIHashFastBase.npz"))["features"]
            self.post = ve.Post(torch.from_numpy(bg.astype(np.float32)), white=True, nes=(10, 0.35))
            db = np.load(rb.database_path(ROOT, "VRIHashFastBase"))["features"]
            self.db = self.post(torch.from_numpy(db.astype(np.float32))).to(dev)
        elif method == "SSCD":
            db = np.load(rb.database_path(ROOT, "SSCD"))["features"]
            self.db = ve.l2(torch.from_numpy(db.astype(np.float32))).to(dev)
        else:
            db = np.load(rb.database_path(ROOT, "PDQhash"))["features"]
            self.db = torch.from_numpy(db.astype(np.float32) * 2 - 1).to(dev)

    def sims(self, x):
        """x: (b, 15, d) stored hashes of full query + crops -> full (b, N), crop maxima for C5 and C14, offset."""
        torch, ve = self.torch, self.ve
        b = x.shape[0]
        if self.method == "PDQ":
            q = torch.from_numpy(x.astype(np.float32) * 2 - 1).to(ve.DEV)
            s = q.reshape(b * 15, -1) @ self.db.T
            s = (torch.maximum(s, -s) + 256) / 512                       # complement matching, 1 - Hamming/256
        else:
            q = torch.from_numpy(x.astype(np.float32)).reshape(b * 15, -1)
            q = (self.post(q) if self.method == "VRIHash" else ve.l2(q)).to(ve.DEV)
            s = q @ self.db.T
        s = s.reshape(b, 15, -1)
        off = torch.zeros(b, device=ve.DEV)
        if self.method == "VRIHash":
            off = self.post.bg_kth(q.reshape(b, 15, -1)[:, 0].cpu(), 10).to(ve.DEV)
        return s[:, 0], s[:, 1:6].amax(1), s[:, 1:15].amax(1), off

    def bins(self, scores):
        return ((scores - LO) / (1 - LO) * (NB - 1)).clamp(0, NB - 1).long()


def histograms(scorer, data, sel, deltas, per_query):
    """Pair histograms for every (crop set, delta). per_query=True keeps one histogram per query."""
    torch = scorer.torch
    out = {}
    for s in ("in", "out"):
        per, idx = data[s]
        rows = np.where(sel(idx))[0]
        for name in NAMES:
            x = per[name][rows]
            for st in range(0, len(x), 64):
                full, c5, c14, off = scorer.sims(x[st:st + 64])
                t = torch.from_numpy(idx[rows][st:st + 64]).to(full.device)
                r = torch.arange(len(t), device=full.device)
                for cs, crop in (("none", None), ("C5", c5), ("C14", c14)):
                    for delta in (deltas if crop is not None else [0.0]):
                        sc = full if crop is None else torch.maximum(full, crop - delta)
                        b = scorer.bins(sc - off[:, None])
                        key = (cs, delta, name, s)
                        if per_query:
                            h = torch.zeros(len(b), NB, dtype=torch.int32, device="cpu")
                            bn = b.cpu()
                            h.scatter_add_(1, bn, torch.ones_like(bn, dtype=torch.int32))
                            out.setdefault(key, []).append(h.numpy())
                        else:
                            out[key] = out.get(key, 0) + torch.bincount(b.flatten().cpu(), minlength=NB).numpy()
                        if s == "in":
                            tb = b[r, t].cpu().numpy()
                            out.setdefault(key + ("true",), []).append(tb)
    return {k: (np.concatenate(v) if isinstance(v, list) else v) for k, v in out.items()}


def f1_from(hin, hout, tb_counts, n_in):
    tp = np.flip(np.cumsum(np.flip(tb_counts, -1), -1), -1)
    allp = np.flip(np.cumsum(np.flip(hin + hout, -1), -1), -1)
    fp = allp - tp; fn = n_in[..., None] - tp
    return (2 * tp / np.maximum(2 * tp + fp + fn, 1e-9)).max(-1)


def eval_stage(args):
    rng = np.random.default_rng(SEED)
    tune = lambda idx: idx < args.start + args.tune
    test = lambda idx: idx >= args.start + args.tune
    result = {"tune_images": args.tune, "eval_images": args.n - args.tune, "deltas": {}, "methods": {}}
    n_eval = args.n - args.tune
    W_in = np.vstack([np.ones(n_eval)] + [np.bincount(rng.integers(0, n_eval, n_eval), minlength=n_eval) for _ in range(args.reps)])
    W_out = np.vstack([np.ones(n_eval)] + [np.bincount(rng.integers(0, n_eval, n_eval), minlength=n_eval) for _ in range(args.reps)])
    groups = {"partial": [n for n in NAMES if EDITS[n][0] == "partial"], "control": [n for n in NAMES if EDITS[n][0] == "control"],
              "all": NAMES}
    reps = {}
    for method, kind in (("VRIHash", "vri"), ("SSCD", "sscd"), ("PDQ", "pdq")):
        data = load(args.out_dir, kind)
        scorer = Scorer(method)
        # 1) delta on the tuning split: maximize the pooled F1 over all ten edits, per crop set.
        h = histograms(scorer, data, tune, DELTAS, per_query=False)
        chosen = {"none": 0.0}
        for cs in ("C5", "C14"):
            best = None
            for delta in DELTAS:
                hin = sum(h[(cs, delta, n, "in")] for n in NAMES); hout = sum(h[(cs, delta, n, "out")] for n in NAMES)
                tb = np.bincount(np.concatenate([h[(cs, delta, n, "in", "true")] for n in NAMES]), minlength=NB)
                n_in = len(np.concatenate([h[(cs, delta, n, "in", "true")] for n in NAMES]))
                f = f1_from(hin, hout, tb, np.array(n_in, float))
                if best is None or f > best[0]:
                    best = (float(f), delta)
            chosen[cs] = best[1]
        result["deltas"][method] = chosen
        print(method, "deltas", chosen, flush=True)
        # 2) evaluation split, per-query histograms with the chosen deltas, bootstrap.
        for cs, delta in chosen.items():
            h = histograms(scorer, data, test, [delta], per_query=True)
            key = f"{method}/{cs}"
            per = {}
            for g, names in groups.items():
                hin = sum(W_in @ h[(cs, delta, n, "in")] for n in names)
                hout = sum(W_out @ h[(cs, delta, n, "out")] for n in names)
                T = 0
                for n in names:
                    one = np.zeros((n_eval, NB)); one[np.arange(n_eval), h[(cs, delta, n, "in", "true")]] = 1
                    T = T + W_in @ one
                per[g] = f1_from(hin, hout, T, W_in.sum(1) * len(names))
            for n in NAMES:
                one = np.zeros((n_eval, NB)); one[np.arange(n_eval), h[(cs, delta, n, "in", "true")]] = 1
                per[n] = f1_from(W_in @ h[(cs, delta, n, "in")], W_out @ h[(cs, delta, n, "out")], W_in @ one, W_in.sum(1))
            reps[key] = per
            result["methods"][key] = {k: {"point": float(v[0]), "lo": float(np.percentile(v[1:], 2.5)),
                                          "hi": float(np.percentile(v[1:], 97.5))} for k, v in per.items()}
            print(key, {g: round(per[g][0], 4) for g in groups}, flush=True)
    diffs = {}
    for a, b in (("VRIHash/C5", "VRIHash/none"), ("VRIHash/C14", "VRIHash/none"), ("VRIHash/C14", "VRIHash/C5"),
                 ("SSCD/C5", "SSCD/none"), ("VRIHash/C5", "SSCD/C5"), ("VRIHash/C14", "SSCD/C14"), ("VRIHash/C5", "PDQ/C5")):
        for g in list(groups) + NAMES:
            d = reps[a][g] - reps[b][g]
            diffs.setdefault(f"{a} - {b}", {})[g] = {
                "point": float(d[0]), "lo": float(np.percentile(d[1:], 2.5)), "hi": float(np.percentile(d[1:], 97.5)),
                "p_two_sided": float(min(1.0, 2 * min(np.mean(d[1:] <= 0), np.mean(d[1:] >= 0))))}
    result["differences"] = diffs
    json.dump(result, open(args.out, "w"), indent=1)


def time_stage(args):
    import attack_sweep as asw
    import torch
    manifest = json.load(open(os.path.join(ROOT, "manifest.json")))
    ims = [rb.load_rgb(p) for p in manifest["out"][48000:48200]]
    nets = asw.Nets()
    sync = torch.mps.synchronize if torch.backends.mps.is_available() else (lambda: None)
    res = {}
    for label, k in (("full", 0), ("full+C5", 5), ("full+C14", 14)):
        for im in ims[:10]:
            nets([im] + [im.crop(b) for b in crop_boxes(*im.size)[:k]])
        times = []
        for im in ims:
            t = time.perf_counter()
            nets([im] + [im.crop(b) for b in crop_boxes(*im.size)[:k]])
            sync(); times.append(time.perf_counter() - t)
        res[label] = float(np.mean(times) * 1000)
        print(label, f"{res[label]:.1f} ms (SSCD + VRIHash together, batched)", flush=True)
    json.dump(res, open(args.out.replace(".json", "_time.json"), "w"), indent=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["hash", "eval", "time"])
    parser.add_argument("--start", type=int, default=45000)
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--tune", type=int, default=500)
    parser.add_argument("--reps", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--out", default="paper/results/partial_copies.json")
    args = parser.parse_args()
    {"hash": hash_stage, "eval": eval_stage, "time": time_stage}[args.stage](args)


if __name__ == "__main__":
    main()
