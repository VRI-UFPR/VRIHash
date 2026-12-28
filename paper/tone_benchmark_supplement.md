# VRIHash Tone and Filter Benchmark — Complete Specification and Results

Supplementary material for *VRIHash: Catching What Perceptual Hashes Miss* (Table III, Section V-D). All values are generated directly from `paper/results/tone_stats_large.json` and edit definitions in `scripts/attack_sweep.py`.

## 1. Benchmark Protocol and Query Counts

- **Dataset:** DISC21 (50,000 references; 50,000 matching queries; 49,968 non-matching queries after removing 32 duplicates of references).
- **Per-edit query counts:** **28,900 matching** (indices `1000-29899`) and **28,900 non-matching** (indices `45000-49899,1000-24999`) source images are evaluated **for every edit**.
- **Total edited queries across All 24:** `24 × 28,900 = 693,600` matching and `693,600` non-matching queries (1,387,200 total query images).
- **Origin of 28,900:** `49,968` non-matching images minus `1,000` design-subset images (`0-999`) minus `20,000` background/pilot images (`25000-44999`, which also contain the `40000-41999` pilot sweep) leaves `28,968` disjoint non-matching images. Rounding down to complete 100-image cluster-bootstrap blocks yields `289 × 100 = 28,900`.
- **Encoding:** Every distorted image is converted to RGB and JPEG-encoded at quality 75 before being passed to all methods.
- **Reference registration & complement matching:** Every method stores 1 hash per reference (no rotation registration on this suite); classical hashes (`pHash`, `dHash`, `PDQ`) additionally match each query's bitwise complement.
- **Statistical inference:** Paired cluster bootstrap, 1,000 replicates, block size 100, seed 2026, threshold `tau` re-selected in every replicate.

### Reproduction Commands

Run from the repository root (`https://github.com/VRI-UFPR/VRIHash`):

```bash
# 1. Generate and hash all 24 tone/filter edits on the held-out ranges
python scripts/attack_sweep.py hash --suite tone \
    --in-ranges 1000-29899 --out-ranges 45000-49899,1000-24999

# 2. Compute paired cluster-bootstrap statistics (1,000 replicates)
python scripts/tone_stats.py --out paper/results/tone_stats_large.json --reps 1000

# 3. Print Table III LaTeX rows and summary statistics
python scripts/tone_table.py paper/results/tone_stats_large.json
```

## 2. Complete Specification of the 24 Edits

Implemented in `TONE` inside `scripts/attack_sweep.py` (using Pillow `Image`, `ImageFilter`, `ImageOps`, and NumPy). All LUTs map integer input intensities `v in {0, ..., 255}` independently per RGB channel unless noted.

| # | Edit Name | Group | Exact Formula / Pillow Operation | Typical Editor / Tool Equivalent |
|---:|---|---|---|---|
| 1 | `wave-1` | curve | Per-channel 8-bit LUT: `round(127.5 * (1 - cos(2*pi*1*v/255)))` (clipped to `[0, 255]`) | Custom Curves LUT (GIMP, Photoshop, Snapseed) |
| 2 | `wave-2` | curve | Per-channel 8-bit LUT: `round(127.5 * (1 - cos(2*pi*2*v/255)))` | Custom Curves LUT (GIMP, Photoshop) |
| 3 | `wave-3` | curve | Per-channel 8-bit LUT: `round(127.5 * (1 - cos(2*pi*3*v/255)))` | Custom Curves LUT / scripted LUT (ImageMagick, Pillow) |
| 4 | `rsolarize-64` | curve | Per-channel 8-bit LUT: `255 - v if v < 64 else v` (shadow solarization) | Custom Curves / thresholded invert (GIMP, Photoshop) |
| 5 | `rsolarize-128` | curve | Per-channel 8-bit LUT: `255 - v if v < 128 else v` | Custom Curves / thresholded invert (GIMP, Photoshop) |
| 6 | `rsolarize-192` | curve | Per-channel 8-bit LUT: `255 - v if v < 192 else v` | Custom Curves / thresholded invert (GIMP, Photoshop) |
| 7 | `solarize-192` | curve | `ImageOps.solarize(im, 192)` (`255 - v if v >= 192 else v`) | Solarize (GIMP, Photoshop, ImageMagick `-solarize`) |
| 8 | `solarize-rgb` | curve | Per-channel LUT: `255 - v if v >= t else v` with `(R, G, B) = (64, 128, 192)` | Per-channel Solarize / Curves (GIMP, Photoshop) |
| 9 | `solarize-value-128` | curve | HSV `V` channel: `ImageOps.solarize(v, 128)`, then convert back to RGB | HSV Value Solarize (GIMP, ImageMagick) |
| 10 | `difference-gray` | curve | Per-channel 8-bit LUT: `abs(2*v - 255)` | Curves V-shape / Difference blend with 50% gray (GIMP, Photoshop) |
| 11 | `sawtooth-2` | curve | Per-channel 8-bit LUT: `(2*v) % 256` | Scripted modulo LUT (ImageMagick, Pillow) |
| 12 | `xor-128` | curve | Per-channel 8-bit LUT: `v ^ 128` (equivalent to `(v + 128) % 256`) | Command-line / scripted bitwise op (ImageMagick `-evaluate Xor 50%`, Pillow) |
| 13 | `false-color` | curve | Grayscale (`convert('L').convert('RGB')`) mapped via piecewise-linear Jet LUT: `int(255 * clip(1.5 - abs(4*v/255 - c), 0, 1))` for `c = (3, 2, 1)` | Gradient Map / Thermal preset (Photoshop, GIMP, Picsart) |
| 14 | `edges` | filter | `im.filter(ImageFilter.FIND_EDGES)` | Find Edges (GIMP, Photoshop, ImageMagick `-edge`) |
| 15 | `neon` | filter | `ImageOps.autocontrast(im.filter(ImageFilter.FIND_EDGES), cutoff=1)` | Neon / Glowing Edges (GIMP, Photoshop, Picsart) |
| 16 | `sketch` | filter | `ImageOps.invert(im.convert('L').filter(ImageFilter.FIND_EDGES)).convert('RGB')` | Edge Sketch / Line Drawing (GIMP, Photoshop, mobile apps) |
| 17 | `pencil` | filter | Grayscale color dodge: `gray = L`, `blur = invert(L).filter(GaussianBlur(8))`, `clip(gray * 255 / (256 - blur), 0, 255)` | Pencil Sketch (Photoshop/GIMP Dodge recipe, mobile apps) |
| 18 | `contour` | filter | `im.filter(ImageFilter.CONTOUR)` | Contour / Ink Outline (Pillow, GIMP, Photoshop) |
| 19 | `emboss` | filter | `im.filter(ImageFilter.EMBOSS)` | Emboss (GIMP, Photoshop, ImageMagick `-emboss`) |
| 20 | `invert-value` | inversion | HSV `V` channel: `ImageOps.invert(v)`, then convert back to RGB | Value Invert (GIMP `Colors -> Value Invert`) |
| 21 | `invert+hue-180` | inversion | `ImageOps.invert(im)`, then HSV `H` shifted by `+128 mod 256` (180 deg) | Invert + Hue Rotate 180 deg (GIMP, Photoshop, ImageMagick) |
| 22 | `wave-2+rotcrop-15` | combined | Two-step: `wave-2`, then 15 deg bicubic rotation cropped to largest inscribed axis-aligned rectangle | Curves + Rotate/Crop (two-step editor edit) |
| 23 | `solarize-128+rotcrop-15` | combined | Two-step: `ImageOps.solarize(im, 128)`, then 15 deg bicubic rotation cropped to largest inscribed axis-aligned rectangle | Solarize + Rotate/Crop (two-step editor edit) |
| 24 | `rsolarize-128+mirror` | combined | Two-step: `rsolarize-128`, then `FLIP_LEFT_RIGHT` | Curves + Horizontal Flip (two-step editor edit) |

### Selection Criterion from the Pilot Sweep

An exploratory pilot sweep (`scripts/attack_sweep.py`, default `--suite sweep`, `paper/results/attack_sweep.json`) evaluated 52 edits on 2,000 matching and 2,000 non-matching DISC21 queries (`40000-41999`, disjoint from the held-out tone-benchmark queries). The pilot revealed three regimes: (1) monotonic color edits (e.g., grayscale, gamma, hue shift, histogram equalization) where hardened PDQ stayed invariant (excluded); (2) off-axis rotations and geometric/partial-copy edits where SSCD led VRIHash (evaluated separately in Section V-E / Table IV and discussed in Section VI); and (3) non-monotonic tone curves, edge/artistic filters, and luminance inversions that defeat both hardened PDQ and SSCD while preserving recognizability. The 24-edit tone suite retains the 16 pilot edits from regime (3) (strengthening `wave-1+rotcrop-15` to `wave-2+rotcrop-15`), adds 8 further edits in the same functional families (`solarize-value-128`, `difference-gray`, `sawtooth-2`, `xor-128`, `false-color`, `neon`, `pencil`, `rsolarize-128+mirror`), and reports all 24 without post-hoc pruning.

## 3. Complete Pair-Level F1 Results (with 95% Cluster-Bootstrap CIs)

All values below come directly from `paper/results/tone_stats_large.json` (`n_queries = 28,900` per edit). Bold highlights the highest rounded point estimate per row (matching Table III).

| Edit | Group | pHash | dHash | PDQ | SSCD | SSCD+post | VRIHash |
|---|---|---|---|---|---|---|---|
| `wave-1` | curve | 0.439 [0.433, 0.446] | 0.147 [0.139, 0.155] | 0.450 [0.443, 0.456] | 0.871 [0.868, 0.874] | 0.880 [0.878, 0.883] | **0.967 [0.965, 0.968]** |
| `wave-2` | curve | 0.271 [0.265, 0.278] | 0.058 [0.054, 0.063] | 0.268 [0.262, 0.274] | 0.471 [0.465, 0.477] | 0.479 [0.473, 0.485] | **0.908 [0.906, 0.911]** |
| `wave-3` | curve | 0.203 [0.198, 0.209] | 0.034 [0.031, 0.037] | 0.195 [0.189, 0.201] | 0.230 [0.226, 0.236] | 0.243 [0.238, 0.249] | **0.838 [0.835, 0.841]** |
| `rsolarize-64` | curve | 0.387 [0.381, 0.394] | 0.149 [0.141, 0.157] | 0.385 [0.379, 0.391] | 0.722 [0.717, 0.726] | 0.730 [0.726, 0.734] | **0.907 [0.904, 0.909]** |
| `rsolarize-128` | curve | 0.437 [0.430, 0.443] | 0.126 [0.119, 0.133] | 0.450 [0.443, 0.456] | 0.527 [0.522, 0.532] | 0.527 [0.521, 0.532] | **0.905 [0.902, 0.908]** |
| `rsolarize-192` | curve | 0.544 [0.538, 0.550] | 0.266 [0.254, 0.278] | 0.554 [0.548, 0.560] | 0.275 [0.270, 0.281] | 0.266 [0.260, 0.271] | **0.859 [0.855, 0.863]** |
| `solarize-192` | curve | 0.546 [0.540, 0.553] | 0.366 [0.354, 0.378] | 0.554 [0.548, 0.560] | 0.930 [0.928, 0.932] | 0.935 [0.933, 0.937] | **0.964 [0.963, 0.966]** |
| `solarize-rgb` | curve | 0.409 [0.403, 0.415] | 0.128 [0.121, 0.135] | 0.418 [0.411, 0.424] | 0.732 [0.728, 0.736] | 0.747 [0.743, 0.752] | **0.943 [0.940, 0.945]** |
| `solarize-value-128` | curve | 0.367 [0.361, 0.373] | 0.115 [0.109, 0.122] | 0.374 [0.368, 0.380] | 0.798 [0.794, 0.802] | 0.799 [0.796, 0.803] | **0.961 [0.960, 0.964]** |
| `difference-gray` | curve | 0.436 [0.430, 0.443] | 0.141 [0.134, 0.148] | 0.450 [0.443, 0.456] | 0.514 [0.509, 0.520] | 0.515 [0.509, 0.520] | **0.908 [0.906, 0.911]** |
| `sawtooth-2` | curve | 0.604 [0.598, 0.610] | 0.311 [0.297, 0.326] | 0.594 [0.589, 0.600] | 0.873 [0.871, 0.876] | 0.882 [0.880, 0.885] | **0.938 [0.936, 0.940]** |
| `xor-128` | curve | 0.666 [0.660, 0.673] | 0.080 [0.075, 0.086] | 0.672 [0.666, 0.677] | 0.384 [0.379, 0.390] | 0.393 [0.388, 0.399] | **0.867 [0.864, 0.870]** |
| `false-color` | curve | 0.576 [0.570, 0.581] | 0.244 [0.233, 0.255] | 0.582 [0.576, 0.588] | 0.850 [0.847, 0.854] | 0.865 [0.861, 0.868] | **0.944 [0.943, 0.947]** |
| `edges` | filter | 0.188 [0.183, 0.194] | 0.017 [0.016, 0.019] | 0.184 [0.179, 0.189] | 0.155 [0.151, 0.160] | 0.184 [0.179, 0.189] | **0.744 [0.739, 0.748]** |
| `neon` | filter | 0.211 [0.206, 0.217] | 0.045 [0.042, 0.049] | 0.206 [0.201, 0.212] | 0.154 [0.150, 0.159] | 0.183 [0.179, 0.189] | **0.746 [0.742, 0.751]** |
| `sketch` | filter | 0.184 [0.179, 0.189] | 0.010 [0.009, 0.011] | 0.183 [0.177, 0.188] | 0.077 [0.074, 0.081] | 0.097 [0.093, 0.101] | **0.635 [0.631, 0.640]** |
| `pencil` | filter | 0.691 [0.685, 0.696] | 0.039 [0.037, 0.042] | 0.715 [0.710, 0.721] | 0.800 [0.797, 0.805] | 0.828 [0.825, 0.832] | **0.912 [0.910, 0.915]** |
| `contour` | filter | 0.169 [0.164, 0.174] | 0.012 [0.011, 0.014] | 0.163 [0.158, 0.168] | 0.097 [0.094, 0.102] | 0.122 [0.118, 0.126] | **0.655 [0.651, 0.661]** |
| `emboss` | filter | 0.002 [0.002, 0.002] | 0.001 [0.001, 0.001] | 0.001 [0.001, 0.001] | 0.025 [0.024, 0.026] | 0.029 [0.028, 0.031] | **0.208 [0.205, 0.212]** |
| `invert-value` | inversion | 0.942 [0.940, 0.945] | 0.467 [0.451, 0.483] | **0.945 [0.943, 0.947]** | 0.130 [0.126, 0.135] | 0.110 [0.106, 0.114] | 0.873 [0.870, 0.877] |
| `invert+hue-180` | inversion | 0.987 [0.986, 0.989] | 0.713 [0.699, 0.725] | **0.989 [0.988, 0.990]** | 0.152 [0.147, 0.156] | 0.129 [0.125, 0.133] | 0.897 [0.894, 0.900] |
| `wave-2+rotcrop-15` | combined | 0.001 [0.001, 0.002] | 0.003 [0.002, 0.003] | 0.001 [0.001, 0.002] | 0.221 [0.216, 0.227] | 0.223 [0.218, 0.229] | **0.797 [0.793, 0.801]** |
| `solarize-128+rotcrop-15` | combined | 0.002 [0.001, 0.002] | 0.003 [0.002, 0.003] | 0.002 [0.001, 0.002] | 0.711 [0.707, 0.716] | 0.716 [0.712, 0.721] | **0.934 [0.932, 0.937]** |
| `rsolarize-128+mirror` | combined | 0.002 [0.002, 0.002] | 0.003 [0.003, 0.004] | 0.002 [0.002, 0.003] | 0.518 [0.513, 0.524] | 0.515 [0.509, 0.520] | **0.887 [0.884, 0.890]** |
| — | — | — | — | — | — | — | — |
| **Pooled: Tone curves (13)** | curve | 0.462 [0.458, 0.466] | 0.172 [0.165, 0.179] | 0.468 [0.464, 0.471] | 0.655 [0.654, 0.657] | 0.664 [0.663, 0.666] | **0.904 [0.902, 0.906]** |
| **Pooled: Filters (6)** | filter | 0.279 [0.275, 0.282] | 0.009 [0.009, 0.010] | 0.279 [0.276, 0.282] | 0.238 [0.236, 0.240] | 0.264 [0.262, 0.266] | **0.640 [0.636, 0.643]** |
| **Pooled: Inversions (2)** | inversion | 0.963 [0.961, 0.964] | 0.592 [0.579, 0.605] | **0.965 [0.964, 0.966]** | 0.141 [0.137, 0.145] | 0.119 [0.116, 0.123] | 0.884 [0.882, 0.887] |
| **Pooled: Combined (3)** | combined | 0.002 [0.001, 0.002] | 0.003 [0.002, 0.003] | 0.002 [0.001, 0.002] | 0.503 [0.501, 0.506] | 0.506 [0.503, 0.509] | **0.859 [0.856, 0.861]** |
| **Pooled: All 24 (one τ)** | all | 0.430 [0.428, 0.433] | 0.148 [0.145, 0.152] | 0.434 [0.431, 0.437] | 0.498 [0.496, 0.499] | 0.512 [0.510, 0.513] | **0.833 [0.831, 0.835]** |

## 4. PDQ-First Cascade (Identification F1 on All 24 Edits)

| Stage / Cascade | Identification F1 [95% CI] |
|---|---|
| PDQ (complement) | 0.461 [0.459, 0.464] |
| SSCD | 0.515 [0.514, 0.517] |
| VRIHash | 0.868 [0.867, 0.870] |
| PDQ > SSCD | 0.636 [0.635, 0.638] |
| **PDQ > VRIHash** | **0.839 [0.837, 0.840]** |

Paired differences (two-sided cluster-bootstrap p-values):

- `VRIHash - SSCD` (All 24 pooled): 0.336 [0.333, 0.338], Holm-adjusted `p = 0.0000`
- `VRIHash - PDQ` (All 24 pooled): 0.399 [0.396, 0.403], Holm-adjusted `p = 0.0000`
- `VRIHash - SSCD+post` (All 24 pooled): 0.321 [0.319, 0.324], Holm-adjusted `p = 0.0000`
- `PDQ>VRIHash - PDQ>SSCD` (cascade): 0.203 [0.201, 0.204], Holm-adjusted `p = 0.0000`
- `SSCD+post - SSCD` (All 24 pooled): 0.014 [0.014, 0.015], unadjusted `p = 0.0000`
