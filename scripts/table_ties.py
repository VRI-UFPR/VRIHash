"""Tables II and III with statistical-tie bolding.

A cell is bold when the method is not significantly worse than the row's best method: the 95% paired
bootstrap interval of (best - method) contains 0 (pointwise, descriptive). Replicates come from
scripts/stats_bootstrap.py --save-replicates (same cluster bootstrap as the paper).
Table III rows are ordered by the edit groups of Section III.
Usage (repo root): python scripts/table_ties.py
"""
import numpy as np

METHODS = ["pHash", "dHash", "PDQ", "ViTHash", "SSCD", "VRIHash"]
GROUPS = [
    ("Invariant", [("noise-10", "Gaussian noise", r"$\sigma$=10"), ("noise-25", "", r"$\sigma$=25"), ("noise-50", "", r"$\sigma$=50"),
                   ("watermark-0_3", "Text watermark", "opacity 0.3"), ("watermark-0_5", "", "opacity 0.5"), ("watermark-0_7", "", "opacity 0.7"),
                   ("pixelate-16", "Pixelation", "16 px wide"), ("pixelate-32", "", "32 px wide"),
                   ("overlay-0_3", "Image overlay", r"$\alpha$=0.3"), ("overlay-0_5", "", r"$\alpha$=0.5")]),
    ("Registrable", [("solarize-0", "Color inversion", "solarize thr. 0")]),
    ("Non-registrable", [("solarize-64", "Partial solarization", "thr. 64"), ("solarize-128", "", "thr. 128"),
                         ("occlusion-0_3", "Occlusion", r"30\% area"), ("occlusion-0_5", "", r"50\% area"),
                         ("patch_shuffle-4", "Patch shuffle", r"4$\times$4 grid"), ("patch_shuffle-8", "", r"8$\times$8 grid"),
                         ("collage-2", "Collage", r"2$\times$2 grid"), ("collage-3", "", r"3$\times$3 grid"),
                         ("overlay-0_7", "Image overlay", r"$\alpha$=0.7")]),
]


def ties(values, reps):
    """values: (M,) point estimates; reps: (R, M). Returns bool mask of methods tied with the best."""
    best = int(np.argmax(values))
    lo = np.percentile(reps[:, [best]] - reps, 2.5, axis=0)
    return (lo <= 0) | (np.arange(len(values)) == best)


def fmt(v, bold, digits):
    s = f"{v:.{digits}f}"
    return rf"\textbf{{{s}}}" if bold else s


def load(bench):
    d = np.load(f"paper/results/replicates_{bench}.npz")
    names = list(d["names"])
    per = {m: d[f"per__{m}"] for m in METHODS}
    pooled = {m: d[f"pooled__{m}"] for m in METHODS}
    return names, per, pooled


def row(per, j, digits):
    vals = np.array([per[m][0, j] for m in METHODS])
    reps = np.stack([per[m][1:, j] for m in METHODS], 1)
    mask = ties(vals, reps)
    return " & ".join(fmt(v, b, digits) for v, b in zip(vals, mask)), int(mask[METHODS.index("VRIHash")])


def pooled_row(pooled, digits):
    vals = np.array([pooled[m][0] for m in METHODS])
    reps = np.stack([pooled[m][1:] for m in METHODS], 1)
    mask = ties(vals, reps)
    return " & ".join(fmt(v, b, digits) for v, b in zip(vals, mask))


def exact_values():
    """Point estimates from the evaluation files (full precision), keyed by setting; bootstrap only sets bold."""
    import csv, json, os
    sys_path = os.getcwd()
    comp = json.load(open("paper/results/classical_complement_10k.json"))
    vri = json.load(open("paper/results/vrihash_fast_10k.json"))["vrihash"]["advanced"]
    root = "../assets/benchmark/DISC21_50k/reports"
    rep = next(r for r in sorted(os.listdir(root), reverse=True)
               if any(x["distortion"] == "solarize-0" and x["method"] == "SSCD" for x in csv.DictReader(open(f"{root}/{r}/metrics.csv"))))
    rows = {(x["method"], x["distortion"]): float(x["pair_best_f1"]) for x in csv.DictReader(open(f"{root}/{rep}/metrics.csv"))}
    keys = set(vri)
    return {k: [comp["Phash_256"][k], comp["Dhash_256"][k], comp["PDQhash"][k], rows[("Vit", k)], rows[("SSCD", k)], vri[k]["f1"]]
            for k in keys}


def main():
    exact = exact_values()
    names, per, pooled = load("advanced")
    print("% ---- Table III body (advanced) ----")
    bold_count = {m: 0 for m in METHODS}
    for group, rows in GROUPS:
        print(rf"\multicolumn{{8}}{{|l|}}{{\emph{{{group}}}}} \\")
        print(r"\hline")
        for key, family, strength in rows:
            j = names.index(key)
            vals = np.array([per[m][0, j] for m in METHODS]); reps = np.stack([per[m][1:, j] for m in METHODS], 1)
            mask = ties(vals, reps)
            cells = " & ".join(fmt(v, b, 3) for v, b in zip(exact[key], mask))
            for m, b in zip(METHODS, mask):
                bold_count[m] += int(b)
            print(f"{family} & {strength} & {cells} \\\\")
        print(r"\hline")
    print(r"\hline")
    vals = np.array([pooled[m][0] for m in METHODS]); reps = np.stack([pooled[m][1:] for m in METHODS], 1)
    print(f"Pooled (one $\\tau$) & & " + " & ".join(fmt(v, b, 3) for v, b in zip(exact["ALL"], ties(vals, reps))) + " \\\\")
    print("% bold cells per method (of 20):", bold_count)

    names, per, pooled = load("protocol")
    print("\n% ---- Table II rows (protocol; first 6 method columns) ----")
    order = [("blur-2", "Blur"), ("color_distortion-0_5", "Color distortion"), ("compression-50", "Compression"),
             ("scale-0_5", "Rescaling"), ("crop_rotation-15", "Crop rotation"), ("mirror", "Mirroring"), ("rotate-90", r"Rotation $90^\circ$")]
    for key, label in order:
        cells, _ = row(per, names.index(key), 4)
        print(f"{label} & {cells} \\\\")
    print(f"Pooled (one $\\tau$) & {pooled_row(pooled, 4)} \\\\")


if __name__ == "__main__":
    main()
