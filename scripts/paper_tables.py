"""Build the manipulation table (Table V body), the ablation 'Beyond' column, and the cascade summary
from the result files of a given query count, so the paper can be updated without hand-copying.

Usage (repo root): python scripts/paper_tables.py <N>   (N = 2k, 10k, ...; reads paper/results/*_<N>.json
and the latest DISC21_50k report that contains the advanced folders)
"""
import csv
import json
import os
import sys

ROOT = "../assets/benchmark/DISC21_50k"
ROWS = [
    ("Gaussian noise", [("noise-10", r"$\sigma$=10"), ("noise-25", r"$\sigma$=25"), ("noise-50", r"$\sigma$=50")]),
    ("Text watermark", [("watermark-0_3", "opacity 0.3"), ("watermark-0_5", "opacity 0.5"), ("watermark-0_7", "opacity 0.7")]),
    ("Image overlay", [("overlay-0_3", r"$\alpha$=0.3"), ("overlay-0_5", r"$\alpha$=0.5"), ("overlay-0_7", r"$\alpha$=0.7")]),
    ("Collage", [("collage-2", r"2$\times$2 grid"), ("collage-3", r"3$\times$3 grid")]),
    ("Occlusion", [("occlusion-0_3", r"30\% area"), ("occlusion-0_5", r"50\% area")]),
    ("Patch shuffle", [("patch_shuffle-4", r"4$\times$4 grid"), ("patch_shuffle-8", r"8$\times$8 grid")]),
    ("Pixelation", [("pixelate-16", "16 px wide"), ("pixelate-32", "32 px wide")]),
    ("Solarize", [("solarize-0", "thr. 0 (inversion)"), ("solarize-64", "thr. 64"), ("solarize-128", "thr. 128")]),
]


def latest_report():
    for rep in sorted(os.listdir(os.path.join(ROOT, "reports")), reverse=True):
        rows = list(csv.DictReader(open(os.path.join(ROOT, "reports", rep, "metrics.csv"))))
        if any(r["distortion"] == "solarize-0" and r["method"] == "SSCD" for r in rows):
            return rep, rows
    raise SystemExit("no report with the advanced folders")


def main():
    n = sys.argv[1]
    rep, rows = latest_report()
    report = {(r["method"], r["distortion"]): float(r["pair_best_f1"]) for r in rows}
    n_in = {r["n_in"] for r in rows if r["distortion"] == "noise-10"}
    comp = json.load(open(f"paper/results/classical_complement_{n}.json"))
    vri = json.load(open(f"paper/results/vrihash_fast_{n}.json"))
    casc = json.load(open(f"paper/results/cascade_complement_{n}.json"))["f1"]
    print(f"% report {rep}, matching queries per setting: {n_in}")

    def cells(d):
        vals = [comp["Phash_256"][d], comp["Dhash_256"][d], comp["PDQhash"][d], report[("Vit", d)],
                report[("SSCD", d)], vri["vrihash"]["advanced"][d]["f1"]]
        best = max(round(v, 3) for v in vals)
        return " & ".join(rf"\textbf{{{v:.3f}}}" if round(v, 3) == best else f"{v:.3f}" for v in vals)
    for family, settings in ROWS:
        for i, (d, label) in enumerate(settings):
            print(f"{family if i == 0 else ''} & {label} & {cells(d)} \\\\")
        print(r"\hline")
    print(r"\hline")
    print(f"Pooled (one $\\tau$) & & {cells('ALL')} \\\\")
    print("\n% ablation 'Beyond' column")
    for k in ("base", "white", "white+nes", "vrihash", "cls_only", "gem_only", "vrihash_bin512", "vrihash_bin256"):
        print(f"%   {k:16s} {vri[k]['advanced']['ALL']['f1']:.3f}")
    print("\n% top-1 of VRIHash:", {d: round(v["top1"], 3) for d, v in vri["vrihash"]["advanced"].items() if "top1" in v})
    print("% cascade ALL:", {k: round(v, 3) for k, v in casc["ALL"].items()})
    for d in ("pixelate-16", "pixelate-32", "solarize-64", "solarize-128", "collage-2", "patch_shuffle-8", "occlusion-0_5",
              "noise-10", "noise-50", "watermark-0_3", "watermark-0_7"):
        print(f"%   {d:16s}", {k: round(v, 3) for k, v in casc[d].items()})


if __name__ == "__main__":
    main()
