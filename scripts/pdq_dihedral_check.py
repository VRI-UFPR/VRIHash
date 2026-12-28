"""Small-scale check: PDQ with dihedral (8-orientation) reference hashes vs plain PDQ.

Uses the first N matching / N non-matching images of the DISC21_50k manifest and the same
in-memory distortions as run_benchmark.py. Pair-level F1 against an N-image database.
Usage (repo root): python scripts/pdq_dihedral_check.py [N]
Result on 22 Oct 2026, N=2000: rotate-90 F1 0.0010 -> 1.0000, mirror 0.0005 -> 1.0000,
crop_rotation-15 0.0078 -> 0.0063, compression-50 and scale-0.5 unchanged at 1.0000.
"""
import io
import json
import os
import sys

import numpy as np
import pdqhash
from PIL import Image

sys.path.insert(0, os.getcwd())
from ImageDistorter import apply_distortion, encode_jpeg, pick_distractor  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
man = json.load(open('../assets/benchmark/DISC21_50k/manifest.json'))
ins, outs = man['in'][:N], man['out'][:N]


def pdq(img):
    v, _ = pdqhash.compute(np.asarray(img.convert('RGB')))
    return np.asarray(v, bool)


def pdq8(img):
    vs, _ = pdqhash.compute_dihedral(np.asarray(img.convert('RGB')))
    return np.asarray(vs, bool)


def render(path, idx, key, param):
    with Image.open(path) as im:
        im.load()
        d = apply_distortion(im, key, param, idx, lambda o: pick_distractor(man['out'], idx, o, exclude=path))
        return Image.open(io.BytesIO(encode_jpeg(d, key, param)))


def evaluate(q_in, q_out, db):
    def dist(q):
        if db.ndim == 3:
            return np.min((q[:, None, None, :] != db[None]).sum(-1), axis=2)
        return (q[:, None, :] != db[None]).sum(-1)
    di, do = dist(q_in), dist(q_out)
    best = (0.0, 0)
    for t in range(129):
        tp = int((di[np.arange(N), np.arange(N)] <= t).sum())
        fp = int((di <= t).sum() - tp + (do <= t).sum())
        f1 = 2 * tp / max(2 * tp + fp + (N - tp), 1)
        best = max(best, (f1, t))
    return best, float(np.mean(di.argmin(1) == np.arange(N)))


db8 = np.stack([pdq8(Image.open(p)) for p in ins])
for key, param in [('rotate', 90), ('mirror', None), ('crop_rotation', 15), ('compression', 50), ('scale', 0.5)]:
    qi = np.stack([pdq(render(p, i, key, param)) for i, p in enumerate(ins)])
    qo = np.stack([pdq(render(p, i, key, param)) for i, p in enumerate(outs)])
    (f1a, ta), t1a = evaluate(qi, qo, db8[:, 0, :])
    (f1b, tb), t1b = evaluate(qi, qo, db8)
    print(f"{key:14s} plain F1={f1a:.4f} (t={ta}) top1={t1a:.4f} | dihedral F1={f1b:.4f} (t={tb}) top1={t1b:.4f}")
