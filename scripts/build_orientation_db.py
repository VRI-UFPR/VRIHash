"""Hash every database image in extra orientations (reference-side orientation registration).

For each method, writes <root>/databases_orient/<label>.npz with `features` of shape
(V, N, dim) and `orientations` naming each slice. Slice 0 is the identity and is taken from
the existing database, so only the extra orientations are hashed. Resumable per orientation.
Usage (repo root): python scripts/build_orientation_db.py <entry> [<entry> ...] [--set dihedral|rot4]
Entries are run_benchmark method keys, e.g. phash_256 dhash_256 pdqhash vit DinoV3_vits16.
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, os.getcwd())
import run_benchmark as rb  # noqa: E402

ORIENTATIONS = {
    "rot90": lambda im: im.rotate(90, expand=True),
    "rot180": lambda im: im.rotate(180, expand=True),
    "rot270": lambda im: im.rotate(270, expand=True),
    "flip": lambda im: im.transpose(Image.FLIP_LEFT_RIGHT),
    "flip_rot90": lambda im: im.transpose(Image.FLIP_LEFT_RIGHT).rotate(90, expand=True),
    "flip_rot180": lambda im: im.transpose(Image.FLIP_LEFT_RIGHT).rotate(180, expand=True),
    "flip_rot270": lambda im: im.transpose(Image.FLIP_LEFT_RIGHT).rotate(270, expand=True),
}
SETS = {"rot4": ["rot90", "rot180", "rot270"], "dihedral": list(ORIENTATIONS)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("entries", nargs="+")
    parser.add_argument("--set", choices=SETS, default=None,
                        help="Default: dihedral for binary hashes, rot4 for embeddings.")
    parser.add_argument("--root", default="../assets/benchmark/DISC21_50k")
    args = parser.parse_args()

    manifest = rb.json.load(open(os.path.join(args.root, "manifest.json")))
    paths = manifest["in"]
    out_dir = os.path.join(args.root, "databases_orient")
    os.makedirs(out_dir, exist_ok=True)

    for label, method_class in rb.resolve_methods(args.entries).items():
        descriptor = rb.Descriptor(label, method_class)
        names = SETS[args.set or ("dihedral" if descriptor.kind == "binary" else "rot4")]
        with np.load(rb.database_path(args.root, label)) as data:
            identity = data["features"]
        for name in names:
            part = os.path.join(out_dir, f"{label}__{name}.npy")
            if os.path.exists(part):
                continue
            vectors = []
            with ThreadPoolExecutor(4) as pool:
                images = rb.ordered_imap(pool, rb.load_rgb, ((p,) for p in paths), 64)
                for image in tqdm(images, total=len(paths), desc=f"[{label}] {name}"):
                    vectors.append(descriptor(ORIENTATIONS[name](image))[0])
            np.save(part + ".tmp.npy", np.stack(vectors))
            os.replace(part + ".tmp.npy", part)
        features = np.stack([identity] + [np.load(os.path.join(out_dir, f"{label}__{n}.npy")) for n in names])
        np.savez(os.path.join(out_dir, f"{label}.npz"), features=features,
                 orientations=np.array(["identity"] + names), kind=np.array(descriptor.kind))
        print(f"[{label}] wrote {features.shape}", flush=True)


if __name__ == "__main__":
    main()
