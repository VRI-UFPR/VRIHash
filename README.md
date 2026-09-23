# PerceptionHash

This repository evaluates and compares perceptual hashing methods on distorted image datasets. The project supports several classic hashes such as pHash/dHash, ViT-based embeddings, and newer model variants like DinoV3 and Yolo12.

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
