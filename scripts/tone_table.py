"""LaTeX tabular of the paper's full-width tone-edit table (pair-level F1, best per column in bold).

Usage (repo root): python scripts/tone_table.py [paper/results/tone_stats_large.json]
"""
import json
import sys

METHODS = [("pHash", "pHash"), ("dHash", "dHash"), ("PDQ", "PDQ"), ("SSCD", "SSCD"),
           ("SSCD+post", "SSCD + our post-proc."), ("VRIHash", "VRIHash")]
# full-width table: methods as rows; per group, a few example edits and the group pooled over all its edits
COLUMNS = [  # (group, group label, [(setting, label), ...])
    ("curve", "Tone curves (13)", [("wave-3", "Wave $\\times$3"), ("rsolarize-192", "Shadow sol."), ("xor-128", "XOR")]),
    ("filter", "Filters (6)", [("edges", "Edges"), ("pencil", "Pencil"), ("emboss", "Emboss")]),
    ("inversion", "Inv. (2)", []),
    ("combined", "Combined (3)", [("solarize-128+rotcrop-15", "Sol.+rot.")]),
]
GROUPS = ["curve", "filter", "inversion", "combined"]


def bold_best(rows):
    """rows: {method: [values]} -> {method: [cells]} with the best rounded value per column in bold."""
    cols = list(zip(*rows.values()))
    best = [max(round(v, 3) for v in c) for c in cols]
    return {k: [f"\\textbf{{{v:.3f}}}" if round(v, 3) == b else f"{v:.3f}" for v, b in zip(vs, best)]
            for k, vs in rows.items()}


def main():
    r = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "paper/results/tone_stats_large.json"))
    m = r["methods"]
    spec = "|l|" + "|".join("c" * (len(e) + 1) for _, _, e in COLUMNS) + "|c|"
    top = " & ".join(f"\\multicolumn{{{len(e) + 1}}}{{c|}}{{\\textbf{{{lab}}}}}" for _, lab, e in COLUMNS)
    sub = " & ".join(" & ".join([l for _, l in e] + ["Pooled"]) for _, _, e in COLUMNS)
    rows = {k: [v for g, _, e in COLUMNS for v in [m[k]["per_setting"][s]["point"] for s, _ in e]
                + [m[k]["groups"][g]["point"]]] + [m[k]["pooled"]["point"]] for k, _ in METHODS}
    cells = bold_best(rows)
    lines = [f"\\begin{{tabular}}{{{spec}}}", "\\hline",
             f" & {top} & \\textbf{{All 24}} \\\\", f"\\cline{{2-{len(rows['VRIHash']) + 1}}}",
             f"\\textbf{{Method}} & {sub} & (one $\\tau$) \\\\", "\\hline"]
    lines += [f"{lab} & {' & '.join(cells[k])} \\\\" for k, lab in METHODS]
    lines += ["\\hline", "\\end{tabular}"]
    print("\n".join(lines))

    def ci(x):
        return f"{x['point']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}]"
    print("\n% numbers for the text")
    for k, _ in METHODS:
        print(f"% {k}: pooled {ci(m[k]['pooled'])}; " + "; ".join(f"{g} {ci(m[k]['groups'][g])}" for g in GROUPS))
    for k, v in r["differences"].items():
        print(f"% diff {k}: {ci(v)} p={v['p_two_sided']:.3f}")
    for k, v in r["cascade"].items():
        print(f"% cascade {k}: {ci(v)}" + (f" p={v['p_two_sided']:.3f}" if "p_two_sided" in v else ""))
    print(f"% Holm: {r['holm_primary']}")
    psd = r["per_setting_differences"]["VRIHash - SSCD"]
    print("% VRIHash - SSCD per setting:", {s: round(v["point"], 3) for s, v in psd.items()})


if __name__ == "__main__":
    main()
