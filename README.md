# VRIHash

Code for the paper **VRIHash: Catching What Perceptual Hashes Miss** (Pedro Tricossi, Luiz Carlos P. Albini, Eduardo Todt), accepted at IEEE ICIT 2027.

VRIHash is a training-free second-stage hash that runs behind PDQ. It uses a frozen DINOv3 ViT-S/16 with post-processing estimated from unlabeled images. In the code it is `vrihash_fast` (`hash_methods/VRIHashPlus.py`).

This repository extends [PerceptionHash](https://github.com/JelleDeGeest/PerceptionHash) by Jelle De Geest. See `CITATION.cff` to cite the paper.

## Paper results

- `paper/tone_benchmark_supplement.md`: full specification, per-edit results and reproduction commands for the 24 tone and filter edits.
- `scripts/attack_sweep.py`, `scripts/tone_stats.py`, `scripts/tone_table.py`: produce those results.
- `run_benchmark.py`: the full-scale DISC21 benchmark (see step 7 below).
- `paper/results/`: stored metrics and bootstrap replicates.

Not included: the DISC21 images, the DINOv3 weights, and the SSCD checkpoint, which goes in `cache/sscd/sscd_disc_mixup.torchscript.pt`. The scripts read benchmark data from `../assets/benchmark/`, next to this repository; set the image folders in `Settings.json`.

```bash
python -m pip install -r requirements.txt
```

The paper's results were produced with Pillow 12.3.0 and transformers 5.16.1, which have known security vulnerabilities, so `requirements.txt` uses patched versions. In a check on 1,240 DISC21 queries, the new versions changed at most 2 of 256 bits in the classical hashes and kept the cosine similarity of the learned descriptors above 0.999. To reproduce the published numbers exactly, use the original versions in an isolated environment, on trusted images only.

## License

Pedro Tricossi's work is source-available under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE): MIT-style terms for everyone except Anthropic. The parts written by Jelle De Geest are not covered by it. See [NOTICE.md](NOTICE.md).

# Hashing framework

This repository evaluates and compares perceptual hashing methods on distorted image datasets. The project supports several classic hashes such as pHash/dHash, ViT-based embeddings, and newer model variants like DinoV3, Core-JEPA, and Yolo12.

## Project overview

The workflow is usually:

1. Configure the datasets and distortion settings in `Settings.json`.
2. Generate a reference database for the source images.
3. Generate distortion caches for the transformed images.
4. Run the experiment to compare the hashes against the reference databases.
5. Inspect the generated ROC and accuracy summaries under the results folder.

## Repository structure

- `hash_methods/`: Hash implementations and threshold metadata.
- `result_methods/`: Evaluation metrics and plotting/report generation.
- `scripts/`: Helper scripts for quick checks, diagnostics, and custom analysis.
- `CacheGenerator.py`: Precomputes cached feature vectors for distorted folders.
- `DatabaseGenerator.py`: Builds reference databases from input datasets.
- `PerceptionHash.py`: Orchestrates the main experiment pipeline.
- `run_experiment.py`: Runs a standard hash comparison across configured distortions.
- `run_dinov3_sweep.py`: Sweeps multiple DinoV3 checkpoints through the full pipeline.
- `run_jepa_sweep.py`: Runs Core-JEPA weight URLs through the full pipeline.
- `Settings.json`: Project paths and distortion parameters.
- `Utilities.py`: File and dataset utilities shared across scripts.

## Recommended workflow

### 1) Configure the project

Edit `Settings.json` and verify the following values:

- `working_directory`: root folder for databases, caches, and results.
- `distorted_directory`: folder that contains the generated distorted image folders.
- `input_directories`: datasets used as source images and query images.
- `distortion_settings`: parameter values for each distortion family.

Example:

```json
{
  "working_directory": "/path/to/assets",
  "distorted_directory": "/path/to/distorted",
  "input_directories": {
    "DISC21in": "/path/to/dataset/DISC21in",
    "DISC21out": "/path/to/dataset/DISC21out"
  }
}
```

### 2) Generate a database

```bash
python DatabaseGenerator.py -i DISC21in
```

This creates one database folder per hash method under the configured `working_directory/databases` tree.

### 3) Generate cache files

```bash
python CacheGenerator.py -m all
```

You can also target a single method:

```bash
python CacheGenerator.py -m phash vit
```

### 4) Run an experiment

Run a standard experiment over a subset of distortions:

```bash
python run_experiment.py \
  -t phash dhash vit \
  -d rotate blur compression \
  -g roc general_accuracy \
  -i DISC21in DISC21out \
  -b DISC21in
```

This loads the distorted image folders, evaluates the selected hashes, and writes a result folder under `working_directory/results`.

### 5) Sweep DinoV3 checkpoints

```bash
python run_dinov3_sweep.py \
  -m DinoV3_vits16 DinoV3_vitb16 \
  -d rotate blur compression \
  -g roc general_accuracy \
  -i DISC21in DISC21out \
  -b DISC21in \
  -s database cache experiment
```

This is useful when you want to compare multiple DinoV3 checkpoints without overwriting one another's output folders.

### 6) Run Core-JEPA

Core-JEPA uses the `mapminer` package and downloads its weights from the configured URL. Install the optional dependency before running it:

```bash
python -m pip install mapminer
python run_jepa_sweep.py \
  -d collage pixelate \
  -g roc general_accuracy \
  -i DISC21in DISC21out \
  -b DISC21in \
  -s database cache experiment
```

To evaluate other compatible weight files, pass `-m label=checkpoint-URL`. `--image-size` and `--gem-p` override the model class defaults. The Core-JEPA weights are licensed CC-BY-NC-3.0 and were fine-tuned for satellite/aerial imagery; verify the model card's usage terms and validate suitability for the target image domain before relying on results.

### 7) Run the paper benchmark

`run_benchmark.py` runs the full-scale DISC21 evaluation (50k database, 50k IN + 50k OUT queries) without writing distorted images to disk. Every stage is resumable.

```bash
# The seven ViTHash distortions (one parameter each, mirroring included)
python run_benchmark.py --folders vithash \
  -t phash_256 dhash_256 pdqhash vit DinoV3_vits16 DinoV3_vits16plus

# Larger backbones on a query subset (the database keeps all 50k images)
python run_benchmark.py --folders vithash --queries 10000 \
  -t DinoV3_vitb16=facebook/dinov3-vitb16-pretrain-lvd1689m \
     DinoV3_vitl16=facebook/dinov3-vitl16-pretrain-lvd1689m

# Report over whatever has been evaluated
python run_benchmark.py -s report --folders vithash
```

`--folders` takes exact folder names (`rotate-90`, `mirror`, ...) or a protocol name; without it, `-d` selects whole families from `Settings.json`. `metrics.csv` reports two scorings: one decision per query (`global_*`, `best_f1_*`) and the pair-level scoring of the ViTHash paper (`pair_*`), where every database image above the threshold counts as a match. Query hashes are stored with the results (`--no-save-embeddings` to disable).

## Common hash method names

The project registers methods using the following short names in the CLI:

- `phash`
- `dhash`
- `pdqhash`
- `vit`
- `attention_vit`
- `phash_vit`
- `dhash_vit`
- `yolo12`
- `dinov3`
- `core_jepa`
- `yolo12_dinov3`

Use these names when passing `-t/--hashes` to the experiment scripts.

## Result output

Each experiment creates a timestamped folder under:

```text
<working_directory>/results/<timestamp>/
```

The generated files include metric summaries and plots from the selected result methods, such as ROC curves and general accuracy reports.

## Related research

Learn more about perceptual hashing aligned with human vision in this IDLab—Ghent University study:

**[Exploring Human Perception‑Aligned Perceptual Hashing](https://media.idlab.ugent.be/human-perceptual-hashing)** (IEEE Consumer Electronics Magazine, Mar 19 2025).

Highlights:

- Introduces a ViT-based hashing approach using pretrained vision transformers.
- Outperforms traditional hashes on selected spatial edits and semantic similarity tasks.
- Provides a modern baseline for comparing model-based and classical perceptual hashes.

---

For new contributors, the most important files to read first are `run_experiment.py`, `run_dinov3_sweep.py`, `PerceptionHash.py`, and `Settings.json`.
