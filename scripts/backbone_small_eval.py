"""Small-set evaluation of one backbone: original descriptor vs VRIHash+ (no crops / with crops),
PDQ-first cascade on the advanced preview set, and hashing time.
Usage (repo root): python scripts/backbone_small_eval.py <variants_dir> <model_name> <out_json>
"""
import json
import os
import sys

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
import numpy as np  # noqa: E402
import vri_variant_eval as ve  # noqa: E402
import vriplus_final as vf  # noqa: E402

vdir, model_name, out = sys.argv[1:4]
comps = sorted({c for r in ve.RECIPES.values() for c in r} | {"crop_cls12", "crop_gem12"})
feats_db = dict(np.load(os.path.join(vdir, "db.npz")))
feats_bg = dict(np.load(os.path.join(vdir, "bg.npz")))
queries = {t: ve.load_queries(vdir, t, comps) for t in ("protocol", "advanced")}
configs = {"base": {}, "white+nes+scorenorm": {"white": True, "nes": (10, 0.35), "scorenorm": (10, 1.0)},
           "vrihash_plus": {"white": True, "nes": (10, 0.35), "scorenorm": (10, 1.0), "crops": True, "crop_margin": 0.15}}
result = {}
for name, cfg in configs.items():
    result[name] = ve.evaluate(cfg, feats_db, feats_bg, queries)
    r = result[name]
    print(name, {t: (round(r[t]["mean_f1"], 4), round(r[t]["pooled_f1"], 4)) for t in r}, flush=True)
f1, top1, perq = vf.advanced(vdir)
result["advanced_top1"] = top1
result["cascade"] = vf.cascade(perq)
print("cascade ALL", result["cascade"]["ALL"], flush=True)
result["timing"] = vf.timing(model_name)
print("timing", result["timing"], flush=True)
json.dump(result, open(out, "w"), indent=1, default=float)
