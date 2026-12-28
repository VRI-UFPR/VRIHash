"""LaTeX table of pair-level F1 per advanced distortion from a run_benchmark report.

Usage (repo root): python scripts/advanced_table.py <report_dir> [--metric pair_best_f1|top1_identification]
"""
import argparse
import csv
import os

METHODS = [("Phash_256", "pHash"), ("Dhash_256", "dHash"), ("PDQhash", "PDQ"), ("Vit", "ViTHash"),
           ("SSCD", "SSCD"), ("DinoV3_vits16", "VRIHash")]
FAMILIES = [
    ("noise", "Gaussian noise", "$\\sigma$={}"),
    ("watermark", "Text watermark", "opacity {}"),
    ("overlay", "Image overlay", "$\\alpha$={}"),
    ("collage", "Collage", "{0}$\\times${0} grid"),
    ("occlusion", "Occlusion", "{} area"),
    ("patch_shuffle", "Patch shuffle", "{0}$\\times${0} grid"),
    ("pixelate", "Pixelation", "{} px wide"),
    ("solarize", "Solarize", "thr. {}"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("report")
    parser.add_argument("--metric", default="pair_best_f1")
    args = parser.parse_args()
    rows = list(csv.DictReader(open(os.path.join(args.report, "metrics.csv"))))
    value = {(r["method"], r["distortion"]): float(r[args.metric]) for r in rows if r.get(args.metric)}
    n_in = {r["method"]: r["n_in"] for r in rows}
    folders = sorted({r["distortion"] for r in rows if r["distortion"] != "ALL"})

    print("% n_in per method:", n_in)
    print("\\begin{tabular}{|l|l|" + "c|" * len(METHODS) + "}\n\\hline")
    print("\\textbf{Manipulation} & \\textbf{Strength} & " + " & ".join(f"\\textbf{{{n}}}" for _, n in METHODS) + " \\\\\n\\hline")
    for key, name, fmt in FAMILIES:
        mine = [f for f in folders if f.split("-")[0] == key]
        mine.sort(key=lambda f: float(f.split("-", 1)[1].replace("_", ".")))
        for i, folder in enumerate(mine):
            param = folder.split("-", 1)[1].replace("_", ".")
            vals = [value.get((m, folder)) for m, _ in METHODS]
            best = max(v for v in vals if v is not None)
            cells = ["--" if v is None else (f"\\textbf{{{v:.3f}}}" if v == best else f"{v:.3f}") for v in vals]
            label = name if i == 0 else ""
            print(f"{label} & {fmt.format(param)} & " + " & ".join(cells) + " \\\\")
        print("\\hline")
    vals = [value.get((m, "ALL")) for m, _ in METHODS]
    best = max(v for v in vals if v is not None)
    print("\\hline\nPooled (one $\\tau$) & & " + " & ".join(
        "--" if v is None else (f"\\textbf{{{v:.3f}}}" if v == best else f"{v:.3f}") for v in vals) + " \\\\\n\\hline")
    print("\\end{tabular}")


if __name__ == "__main__":
    main()
