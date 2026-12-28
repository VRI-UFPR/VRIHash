"""Cheap attacker edits outside the paper's settings: off-axis rotations and non-conventional variants.

Every attack is something a casual attacker can apply in any image editor in one step (or a short
chain of them). Queries are held out from every design choice: IN and OUT images from index
--start onward (default 40000). Each query is distorted in memory, JPEG-encoded at quality 75 like
run_benchmark, and hashed by PDQ, SSCD and the raw VRIHash descriptor (VRIHashFastBase).

Stages:
  hash   render + hash, resumable chunks under <out_dir>/chunks
  eval   pair-level F1 (best threshold per attack and one pooled threshold), TPR at low pair FPR and
         top-1, against the full 50k reference database:
           PDQ        8 dihedral forms + complement matching (hardened, as in the paper)
           SSCD       1 hash per reference (paper setting) and 4 rotations (needs databases_orient/SSCD.npz)
           VRIHash    background post-processing, 1 and 4 rotations, and the 256-bit binary variant
Usage (repo root): python scripts/attack_sweep.py hash|eval [--n 2000] [--out paper/results/attack_sweep.json]
"""
import argparse
import io
import json
import math
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageFilter, ImageOps

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
import run_benchmark as rb  # noqa: E402
from ImageDistorter import _elastic, _perspective, pick_distractor, rotated_rect_with_max_area  # noqa: E402

ROOT = "../assets/benchmark/DISC21_50k"
OUT_DIR = "../assets/benchmark/attack_sweep"
SEED = 20261024
CHUNK = 250
BIC = Image.BICUBIC


# ----------------------------------------------------------------------------- attacks

def rot(a):
    return lambda im, rng, d: im.rotate(a, resample=BIC, expand=True)


def rot_keep(a):
    return lambda im, rng, d: im.rotate(a, resample=BIC, expand=False)


def rot_crop(a):
    def f(im, rng, d):
        w, h = im.size
        r = im.rotate(a, resample=BIC, expand=True)
        nw, nh = rotated_rect_with_max_area(w, h, math.radians(a))
        left, top = (r.width - nw) / 2, (r.height - nh) / 2
        return r.crop((left, top, left + nw, top + nh))
    return f


def lut(fn):
    table = [int(np.clip(round(fn(v)), 0, 255)) for v in range(256)] * 3
    return lambda im, rng, d: im.point(table)


def hue(shift):
    def f(im, rng, d):
        h, s, v = im.convert("HSV").split()
        return Image.merge("HSV", (h.point(lambda x: (x + shift) % 256), s, v)).convert("RGB")
    return f


def channels(order):
    return lambda im, rng, d: Image.merge("RGB", tuple(dict(zip("rgb", im.split()))[c] for c in order))


def invert_half(im, rng, d):
    w, h = im.size
    out = im.copy()
    out.paste(ImageOps.invert(im.crop((w // 2, 0, w, h))), (w // 2, 0))
    return out


def channel_luts(fns):
    tables = [[int(np.clip(round(fn(v)), 0, 255)) for v in range(256)] for fn in fns]
    return lambda im, rng, d: im.point(sum(tables, []))


def invert_value(im, rng, d):
    h, s, v = im.convert("HSV").split()
    return Image.merge("HSV", (h, s, ImageOps.invert(v))).convert("RGB")


def binarize(im, rng, d):
    return im.convert("L").point(lambda v: 255 if v >= 128 else 0).convert("RGB")


def stretch(im, rng, d):
    return im.resize((im.width * 2, im.height), BIC)


def pad(im, rng, d):
    canvas = Image.new("RGB", (im.width * 2, im.height * 2))
    canvas.paste(im, (im.width // 2, im.height // 2))
    return canvas


def picture_in_picture(im, rng, d):
    with Image.open(d(0)) as raw:
        canvas = raw.convert("RGB").resize(im.size, BIC)
    small = im.resize((max(1, im.width // 2), max(1, im.height // 2)), BIC)
    x = int(rng.integers(0, im.width - small.width + 1))
    y = int(rng.integers(0, im.height - small.height + 1))
    canvas.paste(small, (x, y))
    return canvas


def shear(s):
    def f(im, rng, d):
        w, h = im.size
        return im.transform((w + int(s * h), h), Image.AFFINE, (1, s, -s * h, 0, 1, 0), BIC)
    return f


def tile2(im, rng, d):
    w, h = im.size
    small = im.resize((max(1, w // 2), max(1, h // 2)), BIC)
    canvas = Image.new("RGB", (small.width * 2, small.height * 2))
    for x, y in ((0, 0), (1, 0), (0, 1), (1, 1)):
        canvas.paste(small, (x * small.width, y * small.height))
    return canvas


def kaleido(im, rng, d):
    w, h = im.size
    left = im.crop((0, 0, w // 2, h))
    canvas = Image.new("RGB", (2 * (w // 2), h))
    canvas.paste(left, (0, 0))
    canvas.paste(left.transpose(Image.FLIP_LEFT_RIGHT), (w // 2, 0))
    return canvas


def chain(*fns):
    def f(im, rng, d):
        for fn in fns:
            im = fn(im, rng, d)
        return im
    return f


def mirror(im, rng, d):
    return im.transpose(Image.FLIP_LEFT_RIGHT)


ATTACKS = {}
for a in (5, 15, 30, 42, 45, 87, 142, 222, 317):
    ATTACKS[f"rot-{a}"] = ("rotation", rot(a))
for a in (42, 87, 142):
    ATTACKS[f"rotcrop-{a}"] = ("rotation", rot_crop(a))
for a in (42, 142):
    ATTACKS[f"rotkeep-{a}"] = ("rotation", rot_keep(a))
ATTACKS["mirror+rot-42"] = ("rotation", chain(mirror, rot(42)))
ATTACKS.update({
    "hue-90": ("color", hue(64)),
    "hue-180": ("color", hue(128)),
    "grayscale": ("color", lambda im, rng, d: im.convert("L").convert("RGB")),
    "channels-bgr": ("color", channels("bgr")),
    "channels-gbr": ("color", channels("gbr")),
    "invert-half": ("color", invert_half),
    "gamma-0_4": ("color", lut(lambda v: 255 * (v / 255) ** 0.4)),
    "gamma-2_5": ("color", lut(lambda v: 255 * (v / 255) ** 2.5)),
    "posterize-2": ("color", lambda im, rng, d: ImageOps.posterize(im, 2)),
    "binarize": ("color", binarize),
    "equalize": ("color", lambda im, rng, d: ImageOps.equalize(im)),
    "wave-1": ("color", lut(lambda v: 127.5 * (1 - math.cos(2 * math.pi * v / 255)))),
    "wave-2": ("color", lut(lambda v: 127.5 * (1 - math.cos(4 * math.pi * v / 255)))),
    "solarize-192": ("color", lambda im, rng, d: ImageOps.solarize(im, 192)),
    "rsolarize-128": ("color", lut(lambda v: 255 - v if v < 128 else v)),
    "edges": ("color", lambda im, rng, d: im.filter(ImageFilter.FIND_EDGES)),
    "stretch-2x": ("geometry", stretch),
    "pad-2x": ("geometry", pad),
    "pip-0_5": ("geometry", picture_in_picture),
    "shear-0_3": ("geometry", shear(0.3)),
    "tile-2x2": ("geometry", tile2),
    "kaleido": ("geometry", kaleido),
    "warp-0_15": ("geometry", lambda im, rng, d: _perspective(im, 0.15, rng, d)),
    "elastic-0_05": ("geometry", lambda im, rng, d: _elastic(im, 0.05, rng, d)),
    # Non-monotonic tone curves and filters: one "Curves" or filter step in any editor.
    "wave-3": ("curves", lut(lambda v: 127.5 * (1 - math.cos(6 * math.pi * v / 255)))),
    "rsolarize-64": ("curves", lut(lambda v: 255 - v if v < 64 else v)),
    "rsolarize-192": ("curves", lut(lambda v: 255 - v if v < 192 else v)),
    "solarize-rgb-64-128-192": ("curves", channel_luts([lambda v, t=t: 255 - v if v >= t else v for t in (64, 128, 192)])),
    "invert-value": ("curves", invert_value),
    "invert+hue-180": ("curves", chain(lambda im, rng, d: ImageOps.invert(im), hue(128))),
    "sketch": ("curves", lambda im, rng, d: ImageOps.invert(im.convert("L").filter(ImageFilter.FIND_EDGES)).convert("RGB")),
    "emboss": ("curves", lambda im, rng, d: im.filter(ImageFilter.EMBOSS)),
    "contour": ("curves", lambda im, rng, d: im.filter(ImageFilter.CONTOUR)),
    "combo-wave1+rotcrop15": ("combo", chain(lut(lambda v: 127.5 * (1 - math.cos(2 * math.pi * v / 255))), rot_crop(15))),
    "combo-solarize128+rotcrop15": ("combo", chain(lambda im, rng, d: ImageOps.solarize(im, 128), rot_crop(15))),
    "combo-rot42+hue180+mirror": ("combo", chain(rot(42), hue(128), mirror)),
    "combo-rotcrop30+gamma0_5": ("combo", chain(rot_crop(30), lut(lambda v: 255 * (v / 255) ** 0.5))),
})

# ----------------------------------------------------------------------------- tone suite
# Edits that keep the image recognizable but remap its tones non-monotonically, or redraw it with a
# filter, so the low-frequency luminance signs that classical hashes encode change. Strengths vary
# the same one-step edit; "combined" adds one cheap geometric edit on top.


def wave(periods):
    return lut(lambda v: 127.5 * (1 - math.cos(2 * math.pi * periods * v / 255)))


def false_color(im, rng, d):
    jet = [[int(255 * min(1, max(0, 1.5 - abs(4 * v / 255 - c)))) for v in range(256)] for c in (3, 2, 1)]
    return im.convert("L").convert("RGB").point(sum(jet, []))


def solarize_value(im, rng, d):
    h, s, v = im.convert("HSV").split()
    return Image.merge("HSV", (h, s, ImageOps.solarize(v, 128))).convert("RGB")


def pencil(im, rng, d):
    gray = np.asarray(im.convert("L"), dtype=np.float32)
    blur = np.asarray(ImageOps.invert(im.convert("L")).filter(ImageFilter.GaussianBlur(8)), dtype=np.float32)
    return Image.fromarray(np.clip(gray * 255 / (256 - blur), 0, 255).astype(np.uint8)).convert("RGB")


def edges(im, rng, d):
    return im.filter(ImageFilter.FIND_EDGES)


def solarize(t):
    return lambda im, rng, d: ImageOps.solarize(im, t)


def rsolarize(t):
    return lut(lambda v: 255 - v if v < t else v)


TONE = {
    "wave-1": ("curve", wave(1)),
    "wave-2": ("curve", wave(2)),
    "wave-3": ("curve", wave(3)),
    "rsolarize-64": ("curve", rsolarize(64)),
    "rsolarize-128": ("curve", rsolarize(128)),
    "rsolarize-192": ("curve", rsolarize(192)),
    "solarize-192": ("curve", solarize(192)),
    "solarize-rgb": ("curve", channel_luts([lambda v, t=t: 255 - v if v >= t else v for t in (64, 128, 192)])),
    "solarize-value-128": ("curve", solarize_value),
    "difference-gray": ("curve", lut(lambda v: abs(2 * v - 255))),
    "sawtooth-2": ("curve", lut(lambda v: (2 * v) % 256)),
    "xor-128": ("curve", lut(lambda v: v ^ 128)),
    "false-color": ("curve", false_color),
    "edges": ("filter", edges),
    "neon": ("filter", chain(edges, lambda im, rng, d: ImageOps.autocontrast(im, cutoff=1))),
    "sketch": ("filter", lambda im, rng, d: ImageOps.invert(im.convert("L").filter(ImageFilter.FIND_EDGES)).convert("RGB")),
    "pencil": ("filter", pencil),
    "contour": ("filter", lambda im, rng, d: im.filter(ImageFilter.CONTOUR)),
    "emboss": ("filter", lambda im, rng, d: im.filter(ImageFilter.EMBOSS)),
    "invert-value": ("inversion", invert_value),
    "invert+hue-180": ("inversion", chain(lambda im, rng, d: ImageOps.invert(im), hue(128))),
    "wave-2+rotcrop-15": ("combined", chain(wave(2), rot_crop(15))),
    "solarize-128+rotcrop-15": ("combined", chain(solarize(128), rot_crop(15))),
    "rsolarize-128+mirror": ("combined", chain(rsolarize(128), mirror)),
}
SUITES = {"sweep": ATTACKS, "tone": TONE}
NAMES = list(ATTACKS)


def select(suite):
    global ATTACKS, NAMES
    ATTACKS = SUITES[suite]
    NAMES = list(ATTACKS)


# ----------------------------------------------------------------------------- hashing

_W = {}


def _init(distractors, suite):
    from perception.hashers import DHash, PDQHash, PHash
    select(suite)
    _W["distractors"] = distractors
    _W["hashers"] = {"pdq": PDQHash(), "phash": PHash(hash_size=16), "dhash": DHash(hash_size=16)}


def _render(path, index, names):
    """Attacks of one source image: JPEG bytes and classical-hash bits of the decoded JPEG."""
    jpegs, bits = [], {k: [] for k in _W["hashers"]}
    with Image.open(path) as raw:
        image = raw.convert("RGB")
    for name in names:
        rng = np.random.default_rng([SEED, zlib.crc32(name.encode()), index])
        out = ATTACKS[name][1](image, rng, lambda o: pick_distractor(_W["distractors"], index, o, exclude=path))
        buf = io.BytesIO()
        out.convert("RGB").save(buf, format="JPEG", quality=75)
        with Image.open(io.BytesIO(buf.getvalue())) as decoded:
            decoded = decoded.convert("RGB")
            for k, hasher in _W["hashers"].items():
                bits[k].append(np.asarray(hasher.compute(decoded, hash_format="vector"), dtype=bool).reshape(-1))
        jpegs.append(buf.getvalue())
    return jpegs, {k: np.stack(v) for k, v in bits.items()}


class Nets:
    """Batched SSCD and VRIHashFastBase descriptors, numerically the same as the per-image methods."""

    def __init__(self):
        import torch
        from hash_methods import SSCD, VRIHashFastBase
        self.torch = torch
        self.sscd, self.vri = SSCD(), VRIHashFastBase()
        self.sscd.load_ci()
        self.vri.load_ci()

    def __call__(self, images):
        torch, v = self.torch, self.vri
        with torch.no_grad():
            x = torch.stack([self.sscd.preprocess(im) for im in images]).to(self.sscd.device)
            s = self.sscd.model(x)
            s = (s / s.norm(dim=-1, keepdim=True)).float().cpu().numpy()
            inputs = v.processor(images=images, return_tensors="pt")
            inputs = {k: t.to(v.device, v.DTYPE if t.is_floating_point() else t.dtype) for k, t in inputs.items()}
            out = v.model(**inputs)
            reg = getattr(v.model.config, "num_register_tokens", 0)
            f = torch.cat([out.pooler_output.float(), v.gem_pool(out.last_hidden_state[:, 1 + reg:, :].float())], -1)
            f = (f / f.norm(dim=-1, keepdim=True)).cpu().numpy()
        return s, f


# Held-out query ranges for the tone suite (inclusive, in hashing order). Excluded: indices below 1,000 (design
# subset), non-matching 25,000-44,999 (VRIHash's background set), and 40,000-41,999 (pilot that chose the edits).
TONE_IN_RANGES = "1000-29899"
TONE_OUT_RANGES = "45000-49899,1000-24999"
STEP = 500                                                     # images per set between checkpoints


def parse_ranges(text):
    """'45000-49899,1000-24999' -> array of the inclusive indices, in the given order."""
    return np.concatenate([np.arange(int(a), int(b) + 1) for a, b in (r.split("-") for r in text.split(","))])


def range_chunks(text, size):
    """Chunk starts and index arrays covering the ranges, in order (chunks never cross a range end)."""
    out = []
    for a, b in (r.split("-") for r in text.split(",")):
        out += [(c0, np.arange(c0, min(c0 + CHUNK, int(b) + 1, size))) for c0 in range(int(a), int(b) + 1, CHUNK)]
    return out


def hash_stage(args):
    manifest = json.load(open(os.path.join(ROOT, "manifest.json")))
    distractors = manifest["out"][:30000]                      # partner images of the sweep suite's insertion edits
    nets = Nets()

    def hash_chunk(pool, set_name, c0, idx):
        """Hash every attack missing from one chunk file; returns True if anything was hashed."""
        path = os.path.join(args.out_dir, "chunks", set_name, f"{c0:08d}.npz")
        arrays = {"indices": idx}
        if os.path.exists(path):                               # only hash attacks added since the chunk was written
            with np.load(path) as d:
                arrays = {k: d[k] for k in d.files}
        names = [n for n in NAMES if f"{n}__pdq" not in arrays]
        if not names:
            return False
        paths = [manifest[set_name][i] for i in idx]
        rendered = list(pool.map(_render, paths, idx.tolist(), [names] * len(idx), chunksize=4))
        for a, name in enumerate(names):
            images = [Image.open(io.BytesIO(r[0][a])).convert("RGB") for r in rendered]
            sscd, vri = [], []
            for s in range(0, len(images), 32):
                o = nets(images[s:s + 32])
                sscd.append(o[0]); vri.append(o[1])
            arrays[f"{name}__sscd"] = np.concatenate(sscd).astype(np.float16)
            arrays[f"{name}__vri"] = np.concatenate(vri).astype(np.float16)
            for k in rendered[0][1]:
                arrays[f"{name}__{k}"] = np.stack([r[1][k][a] for r in rendered])
        rb.save_npz(path, **arrays)
        print(f"[{set_name}] {c0} done", flush=True)
        return True

    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(distractors, args.suite)) as pool:
        if args.in_ranges or args.out_ranges:
            # Interleaved: STEP matching and STEP non-matching images per step, so an early stop leaves a balanced set.
            chunks = {s: range_chunks(r, len(manifest[s])) for s, r in (("in", args.in_ranges or TONE_IN_RANGES),
                                                                       ("out", args.out_ranges or TONE_OUT_RANGES))}
            per_step = STEP // CHUNK
            done = {"in": 0, "out": 0}
            for k in range(0, max(len(c) for c in chunks.values()), per_step):
                for set_name in ("in", "out"):
                    for c0, idx in chunks[set_name][k:k + per_step]:
                        hash_chunk(pool, set_name, c0, idx)
                        done[set_name] += len(idx)
                print(f"checkpoint: {done['in']} matching + {done['out']} non-matching queries hashed", flush=True)
            return
        for set_name in args.sets:
            for c0 in range(args.start, args.start + args.n, CHUNK):
                idx = np.arange(c0, min(c0 + CHUNK, args.start + args.n, len(manifest[set_name])))
                if len(idx):
                    hash_chunk(pool, set_name, c0, idx)


# ----------------------------------------------------------------------------- evaluation

def load_chunks(out_dir):
    data = {}
    for set_name in ("in", "out"):
        folder = os.path.join(out_dir, "chunks", set_name)
        per, idx = {}, []
        for f in sorted(os.listdir(folder)):
            if f.endswith(".tmp.npz"):
                continue
            with np.load(os.path.join(folder, f)) as d:
                idx.append(d["indices"])
                for k in d.files:
                    if "__" in k:
                        per.setdefault(k, []).append(d[k])
        data[set_name] = ({k: np.concatenate(v) for k, v in per.items()}, np.concatenate(idx))
    return data


def subset(data, kind):
    return {s: ({k.split("__")[0]: v for k, v in d.items() if k.endswith("__" + kind) and k.split("__")[0] in ATTACKS}, idx)
            for s, (d, idx) in data.items()}


def pdq_eval(orients, data):
    """Hardened PDQ: max similarity over 8 dihedral reference forms and the query's complement."""
    import torch
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    db = torch.from_numpy(orients.reshape(-1, orients.shape[-1])).to(dev, torch.float16)   # (8N, 256) in {0,1}
    n_ref, bits = orients.shape[1], orients.shape[-1]
    (q_in, idx_in), (q_out, _) = data["in"], data["out"]
    rows, pairs = {}, {}
    for name in sorted(q_in):
        res = {}
        for set_name, x, idx in (("in", q_in[name], idx_in), ("out", q_out[name], None)):
            hist = np.zeros(bits + 1, dtype=np.int64)
            topb, topi, trueb = [], [], []
            for s in range(0, len(x), 64):
                q = torch.from_numpy(x[s:s + 64]).to(dev, torch.float16)
                # Hamming = |q| + |d| - 2 q.d ; complement distance = bits - Hamming.
                ham = q.sum(1, keepdim=True) + db.sum(1)[None] - 2 * (q @ db.T)
                ham = torch.minimum(ham, bits - ham).view(len(q), -1, n_ref).amin(1)
                b = (bits - ham).round().long()
                hist += torch.bincount(b.flatten(), minlength=bits + 1).cpu().numpy()
                tb, ti = b.max(1)
                topb.append(tb.cpu().numpy()); topi.append(ti.cpu().numpy())
                if idx is not None:
                    r = torch.arange(len(q), device=dev)
                    trueb.append(b[r, torch.from_numpy(idx[s:s + 64]).to(dev)].cpu().numpy())
            res[set_name] = {"pair_hist": hist, "top_bin": np.concatenate(topb), "top_idx": np.concatenate(topi)}
            if idx is not None:
                res[set_name]["true_bin"] = np.concatenate(trueb)
        pairs[name] = {"hist": res["in"]["pair_hist"] + res["out"]["pair_hist"], "true_bin": res["in"]["true_bin"],
                       "out_top_bin": res["out"]["top_bin"]}
        rows[name] = {"top1": float(np.mean(res["in"]["top_idx"] == idx_in))}
    return finish(rows, pairs)


def finish(rows, pairs):
    """Per-attack best-threshold F1 and low-FPR TPR; pooled rows per attack family with one threshold."""
    for fam in sorted({f for f, _ in ATTACKS.values()}) + ["ALL"]:
        names = [n for n in pairs if not n.startswith("ALL") and (fam == "ALL" or ATTACKS[n][0] == fam)]
        if not names:
            continue
        pairs[f"ALL:{fam}"] = {k: sum(pairs[n][k] for n in names) if k == "hist" else
                               np.concatenate([pairs[n][k] for n in names]) for k in ("hist", "true_bin", "out_top_bin")}
    for name, c in pairs.items():
        curve = rb.pair_curve(c)
        imp = c["hist"].sum() - len(c["true_bin"])
        fpr, tpr = curve["fp"] / imp, curve["tp"] / len(c["true_bin"])
        row = rows.setdefault(name, {})
        row["f1"] = float(curve["f1"][rb.best_bin(curve)])
        for t in (1e-6, 1e-7):
            ok = np.where(fpr <= t)[0]
            row[f"tpr@{t:g}"] = float(tpr[ok].max()) if len(ok) else 0.0
    return rows


def search(dbs, q, off, idx):
    """Max similarity over reference orientations minus the score-normalization offset (eval_vrihash_fast)."""
    import torch
    import vri_variant_eval as ve
    hist = torch.zeros(ve.NBINS, dtype=torch.int64)
    topi, topb, trueb = [], [], []
    for s in range(0, len(q), 256):
        qq = q[s:s + 256].to(ve.DEV)
        sims = torch.stack([qq @ d.T for d in dbs]).amax(0) - off[s:s + 256].to(ve.DEV)[:, None]
        bins = ((sims.clamp(-1, 1) + 1) * (ve.NBINS / 2)).long().clamp_(0, ve.NBINS - 1)
        hist += torch.bincount(bins.flatten().cpu(), minlength=ve.NBINS)
        topi.append(torch.topk(sims, 1, dim=1).indices.cpu()); topb.append(bins.amax(1).cpu())
        if idx is not None:
            r = torch.arange(len(sims), device=ve.DEV)
            trueb.append(bins[r, torch.from_numpy(idx[s:s + 256]).to(ve.DEV)].cpu())
    res = {"pair_hist": hist.numpy(), "top_idx": torch.cat(topi).numpy(), "top_bin": torch.cat(topb).numpy(),
           "has_pairs": True}
    if idx is not None:
        res["true_bin"] = torch.cat(trueb).numpy()
    return res


def eval_stage(args):
    import torch
    import eval_vrihash_fast as ev
    import vri_variant_eval as ve
    data = load_chunks(args.out_dir)
    result = {}

    with np.load(os.path.join(ROOT, "databases_orient", "PDQhash.npz")) as d:
        result["PDQ (8 dihedral + complement)"] = pdq_eval(d["features"], subset(data, "pdq"))
    print("PDQ done", flush=True)

    def run(label, cfg, bg, dbs, kind):
        # Same scoring as eval_vrihash_fast.evaluate, with the post-processing fitted once per configuration.
        post = ve.Post(torch.from_numpy(bg.astype(np.float32)), white=cfg.get("white"), dim=cfg.get("dim"),
                       nes=cfg.get("nes"), binar=cfg.get("binar"))
        dbs = [post(torch.from_numpy(o.astype(np.float32))).to(ve.DEV) for o in dbs]
        sn = cfg.get("scorenorm")
        (q_in, idx_in), (q_out, _) = subset(data, kind).values()
        rows, pairs = {}, {}
        for name in NAMES:
            res = {}
            for set_name, x, idx in (("in", q_in[name], idx_in), ("out", q_out[name], None)):
                q = post(torch.from_numpy(x.astype(np.float32)))
                off = post.bg_kth(q, sn[0]) * sn[1] if sn else torch.zeros(len(q))
                res[set_name] = search(dbs, q, off, idx)
            pairs[name] = rb.pair_counts(res["in"], res["out"])
            rows[name] = {"top1": float(np.mean(res["in"]["top_idx"][:, 0] == idx_in))}
        result[label] = finish(rows, pairs)
        print(label, "done", flush=True)

    bg = np.load(os.path.join(ROOT, "background_VRIHashFastBase.npz"))["features"]
    with np.load(os.path.join(ROOT, "databases_orient", "VRIHashFastBase.npz")) as d:
        vri = list(d["features"])
    run("VRIHash (4 rot)", ev.CONFIGS["vrihash"], bg, vri, "vri")
    run("VRIHash (1 rot)", ev.CONFIGS["vrihash"], bg, vri[:1], "vri")
    run("VRIHash 32 B binary (4 rot)", ev.CONFIGS["vrihash_bin256"], bg, vri, "vri")

    sscd_db = np.load(rb.database_path(ROOT, "SSCD"))["features"]
    run("SSCD (1 rot)", {}, sscd_db[:1000], [sscd_db], "sscd")
    orient = os.path.join(ROOT, "databases_orient", "SSCD.npz")
    if os.path.exists(orient):
        with np.load(orient) as d:
            run("SSCD (4 rot)", {}, sscd_db[:1000], list(d["features"]), "sscd")
    json.dump(result, open(args.out, "w"), indent=1)
    print_table(result)


def print_table(result):
    methods = list(result)
    short = [m.split(" (")[0].replace(" 32 B binary", "-bin") + ("" if "(" not in m else "/" + m.split("(")[1][0])
             for m in methods]
    print(f"{'attack':28s}" + "".join(f"{s:>12s}" for s in short))
    for name in NAMES + [k for k in result[methods[0]] if k.startswith("ALL")]:
        vals = [result[m][name]["f1"] for m in methods]
        best = max(vals)
        print(f"{name:28s}" + "".join(f"{v:>11.3f}{'*' if v == best else ' '}" for v in vals))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["hash", "eval", "table"])
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--start", type=int, default=40000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--suite", choices=SUITES, default="sweep")
    parser.add_argument("--sets", nargs="+", choices=["in", "out"], default=["in", "out"])
    parser.add_argument("--in-ranges", default=None, help=f"Interleaved mode, e.g. {TONE_IN_RANGES}")
    parser.add_argument("--out-ranges", default=None, help=f"Interleaved mode, e.g. {TONE_OUT_RANGES}")
    parser.add_argument("--out-dir", default=None, help=f"Default: {OUT_DIR} (sweep) or {OUT_DIR}_tone.")
    parser.add_argument("--out", default=None, help="Default: paper/results/attack_sweep[_tone].json")
    args = parser.parse_args()
    select(args.suite)
    suffix = "" if args.suite == "sweep" else f"_{args.suite}"
    args.out_dir = args.out_dir or OUT_DIR + suffix
    args.out = args.out or f"paper/results/attack_sweep{suffix}.json"
    if args.stage == "hash":
        hash_stage(args)
    elif args.stage == "eval":
        eval_stage(args)
    else:
        print_table(json.load(open(args.out)))


if __name__ == "__main__":
    main()
