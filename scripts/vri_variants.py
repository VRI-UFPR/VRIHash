"""Extract many VRIHash descriptor variants from one DINOv3 forward pass, for ablation.

For every image it stores (fp16) the CLS token and GeM(p=3) patch pooling of several layers,
mean pooling, CLS-attention-weighted GeM, GeM with p=1/6, the same CLS+GeM at 320 and 224
input, and (queries only) CLS+GeM of five query crops (four quadrants and the center).
Sets: db (50k references), bg (20k unused DISC21 training images = background),
protocol (first 1000 in/out queries x 7 distortions), advanced (first 500 in/out x 20 settings).
Every stage is chunked and resumable.
Usage (repo root): python scripts/vri_variants.py <out_dir> [--stages db bg protocol advanced]
"""
import argparse
import io
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, os.getcwd())
import run_benchmark as rb  # noqa: E402

MODEL = "facebook/dinov3-vits16-pretrain-lvd1689m"
LAYERS = (8, 10, 11, 12)          # as a fraction of 12 layers; rescaled for deeper models
ADVANCED = ["noise", "watermark", "overlay", "collage", "occlusion", "patch_shuffle", "pixelate", "solarize"]
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
CHUNK = 1000


def gem(x, p):
    return x.clamp(min=1e-6).pow(p).mean(dim=1).pow(1.0 / p)


class Extractor:
    def __init__(self, model_name=MODEL):
        from transformers import AutoImageProcessor, AutoModel
        self.model = AutoModel.from_pretrained(model_name, attn_implementation="eager").to(DEV).eval()
        self.reg = self.model.config.num_register_tokens
        depth = self.model.config.num_hidden_layers
        # Stored under 12-layer names (cls12 = last layer) so every backbone shares the same recipes.
        self.layers = {name: name * depth // 12 for name in LAYERS}
        self.proc = {s: AutoImageProcessor.from_pretrained(model_name, size={"height": s, "width": s}) for s in (512, 320, 224)}

    def _pixels(self, images, size):
        return self.proc[size](images=images, return_tensors="pt")["pixel_values"].to(DEV)

    @torch.no_grad()
    def full(self, images):
        """All 512 variants plus CLS+GeM at 320 and 224, for a list of RGB images."""
        out = self.model(pixel_values=self._pixels(images, 512), output_hidden_states=True, output_attentions=True)
        feats = {}
        for name, layer in self.layers.items():
            h = self.model.norm(out.hidden_states[layer])
            feats[f"cls{name}"] = h[:, 0]
            feats[f"gem{name}"] = gem(h[:, 1 + self.reg:], 3)
        patches = out.last_hidden_state[:, 1 + self.reg:]
        feats["mean12"] = patches.mean(dim=1)
        feats["gem12p6"] = gem(patches, 6)
        att = out.attentions[-1][:, :, 0, 1 + self.reg:].mean(dim=1)            # CLS -> patch, mean over heads
        att = att / att.mean(dim=1, keepdim=True)
        feats["agem12"] = gem(patches * att.unsqueeze(-1), 3)
        for size in (320, 224):
            o = self.model(pixel_values=self._pixels(images, size))
            feats[f"cls12_{size}"] = o.pooler_output
            feats[f"gem12_{size}"] = gem(o.last_hidden_state[:, 1 + self.reg:], 3)
        return {k: v.float().cpu().numpy().astype(np.float16) for k, v in feats.items()}

    @torch.no_grad()
    def crops(self, image):
        w, h = image.size
        boxes = [(0, 0, w // 2, h // 2), (w // 2, 0, w, h // 2), (0, h // 2, w // 2, h), (w // 2, h // 2, w, h),
                 (w // 4, h // 4, 3 * w // 4, 3 * h // 4)]
        o = self.model(pixel_values=self._pixels([image.crop(b) for b in boxes], 512))
        cls = o.pooler_output
        g = gem(o.last_hidden_state[:, 1 + self.reg:], 3)
        return {"crop_cls12": cls.float().cpu().numpy().astype(np.float16)[None],
                "crop_gem12": g.float().cpu().numpy().astype(np.float16)[None]}


def stack(rows):
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


def run_images(ext, paths, out_path, batch=8):
    if os.path.exists(out_path):
        return
    rows = []
    for s in tqdm(range(0, len(paths), batch), desc=os.path.basename(out_path)):
        rows.append(ext.full([rb.load_rgb(p) for p in paths[s:s + batch]]))
    np.savez(out_path, **stack(rows))


def run_queries(ext, manifest, folders, n, out_dir, tag):
    names = [name for _, _, name in folders]
    task = [(key, param) for key, param, _ in folders]
    os.makedirs(out_dir, exist_ok=True)
    with ProcessPoolExecutor(6, initializer=rb._init_render, initargs=(manifest["out"], task)) as pool:
        for set_name in ("in", "out"):
            paths = manifest[set_name][:n]
            for start in range(0, n, CHUNK):
                path = os.path.join(out_dir, f"{tag}_{set_name}_{start:06d}.npz")
                if os.path.exists(path):
                    continue
                stop = min(start + CHUNK, n)
                per = {name: [] for name in names}
                jobs = ((paths[i], i, list(range(len(names)))) for i in range(start, stop))
                for blobs in tqdm(rb.ordered_imap(pool, rb._render, jobs, 24), total=stop - start,
                                  desc=f"{tag} {set_name} {start}"):
                    for name, blob in zip(names, blobs):
                        image = Image.open(io.BytesIO(blob)).convert("RGB")
                        row = ext.full([image])
                        row.update(ext.crops(image))
                        per[name].append(row)
                arrays = {"indices": np.arange(start, stop)}
                for name, rows in per.items():
                    for k, v in stack(rows).items():
                        arrays[f"{name}__{k}"] = v
                np.savez(path, **arrays)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir")
    parser.add_argument("--stages", nargs="+", default=["db", "bg", "protocol", "advanced"])
    parser.add_argument("--root", default="../assets/benchmark/DISC21_50k")
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    manifest = json.load(open(os.path.join(args.root, "manifest.json")))
    settings = json.load(open("Settings.json"))
    ext = Extractor(args.model)

    if "db" in args.stages:
        run_images(ext, manifest["in"], os.path.join(args.out_dir, "db.npz"))
    if "bg" in args.stages:
        # Background: DISC21 training images never used as queries (queries use out[:20000]).
        run_images(ext, manifest["out"][25000:45000], os.path.join(args.out_dir, "bg.npz"))
    if "protocol" in args.stages:
        run_queries(ext, manifest, rb.selected_folders(settings, [], ["vithash"]), 1000,
                    os.path.join(args.out_dir, "queries"), "protocol")
    if "advanced" in args.stages:
        run_queries(ext, manifest, rb.selected_folders(settings, ADVANCED, None), 500,
                    os.path.join(args.out_dir, "queries"), "advanced")


if __name__ == "__main__":
    main()
