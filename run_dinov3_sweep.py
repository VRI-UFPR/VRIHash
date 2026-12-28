"""Run the full database -> cache -> experiment pipeline for several DINOv3 checkpoints.

Each checkpoint is registered as its own HashMethod subclass so that its derived
artifacts stay isolated:
- databases/<input>/<label>/0.pt
- cache/<input>/<distortion>/<label>.pt
- results/<timestamp>/... entries tied to that exact model

This allows comparing multiple DinoV3 checkpoints without collisions in the shared
project folders.
"""

import argparse
import gc
import json
import os

import torch

from hash_methods import (
    HASH_METHODS,
    RESULT_THRESHOLDS,
    AMOUNT_OF_IMAGES,
    AMOUNT_OF_THREADS,
)

from hash_methods.DinoV3 import DinoV3
from PerceptionHash import PerceptionHash
from Utilities import rename_images_in_input_folder, sanitize_experiment_name
from run_experiment import DISTORTION_METHODS, distortion_folders

# label -> Hugging Face checkpoint. Labels become the on-disk artifact names.
# Built-in checkpoints used by the sweep. Labels are the names that will be
# persisted in the project folders, while the values are the Hugging Face model
# identifiers loaded by the DinoV3 implementation.
DEFAULT_MODELS = {
    "DinoV3_vits16": "facebook/dinov3-vits16-pretrain-lvd1689m",
    "DinoV3_vits16plus": "facebook/dinov3-vits16plus-pretrain-lvd1689m",
#    "DinoV3_vitb16": "facebook/dinov3-vitb16-pretrain-lvd1689m",
#    "DinoV3_vitl16": "facebook/dinov3-vitl16-pretrain-lvd1689m",
}

STAGES = ["database", "cache", "experiment"]


def register_variant(label, model_name):
    """Create and register a DinoV3 subclass pinned to one checkpoint.

    The generated class uses a unique name (for example "DinoV3_vits16") and a
    checkpoint-specific default model. This allows multiple variants to coexist in
    the global registry while sharing the same underlying implementation.
    """
    variant = type(label, (DinoV3,), {"DEFAULT_MODEL_NAME": model_name})

    key = label.lower()
    HASH_METHODS[key] = variant
    for section in RESULT_THRESHOLDS:
        if "DinoV3" in RESULT_THRESHOLDS[section]:
            RESULT_THRESHOLDS[section][label] = RESULT_THRESHOLDS[section]["DinoV3"]
    AMOUNT_OF_IMAGES[label] = AMOUNT_OF_IMAGES["DinoV3"]
    AMOUNT_OF_THREADS[label] = AMOUNT_OF_THREADS["DinoV3"]
    return key, variant


def free_model(hash_object):
    """Clear large model weights from memory after each pipeline stage."""
    hash_object.model = None
    hash_object.processor = None
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def generate_databases(variant, label, settings, input_folders, force):
    """Generate database files for each configured input folder and model variant."""
    for input_dirname in input_folders:
        input_dir = settings["input_directories"][input_dirname]
        target = os.path.join(settings["working_directory"], "databases", input_dirname, label)
        if os.path.exists(os.path.join(target, "0.pt")) and not force:
            print(f"[{label}] database for {input_dirname} already exists, skipping.")
            continue

        rename_images_in_input_folder(input_dir, input_dirname)
        os.makedirs(target, exist_ok=True)
        hash_object = variant()
        print(f"[{label}] generating database for {input_dirname}")
        hash_object.database_generation(input_dir, target)
        free_model(hash_object)


def generate_caches(variant, label, settings, selected_distortions: list[str], force):
    """Precompute caches for selected distorted folders for one model variant."""
    distorted_root = settings["distorted_directory"]
    cache_root = os.path.join(settings["working_directory"], "cache")
    selected_distortions = set(selected_distortions)

    hash_object = variant()
    for directory in sorted(os.listdir(distorted_root)):
        directory_path = os.path.join(distorted_root, directory)
        if not os.path.isdir(directory_path):
            continue
        for distortion in sorted(os.listdir(directory_path)):
            distorted_path = os.path.join(directory_path, distortion)
            if not os.path.isdir(distorted_path) or distortion not in selected_distortions:
                continue

            cache_path = os.path.join(cache_root, directory, distortion)
            os.makedirs(cache_path, exist_ok=True)
            if os.path.exists(os.path.join(cache_path, hash_object.cache_filename)) and not force:
                print(f"[{label}] cache for {directory}/{distortion} already exists, skipping.")
                continue

            print(f"[{label}] generating cache for {directory}/{distortion}")
            hash_object.cache_generation(distorted_path, cache_path, -1)
    free_model(hash_object)


def main():
    """Entry point for the DinoV3 checkpoint sweep across the project pipeline."""
    with open("Settings.json") as file:
        settings = json.load(file)

    parser = argparse.ArgumentParser(description="Sweep several DINOv3 checkpoints through the full pipeline.")
    parser.add_argument('-m', '--models', nargs='+', default=list(DEFAULT_MODELS.keys()),
                        help="Model labels from the built-in list, or label=hf/checkpoint pairs.")
    parser.add_argument('-d', '--distortions', nargs='+', default=list(DISTORTION_METHODS.keys()),
                        choices=list(DISTORTION_METHODS.keys()),
                        help="Distortion types to evaluate.")
    parser.add_argument('-g', '--graphs', nargs='+', default=["roc", "general_accuracy", "F1-score"],
                        help="Result methods to produce.")
    parser.add_argument('-i', '--input-folders', nargs='+', default=["DISC21in", "DISC21out"],
                        choices=list(settings["input_directories"].keys()),
                        help="Query folders. Needs one in-database and one out-of-database folder.")
    parser.add_argument('-b', '--database', type=str, default="DISC21in",
                        help="Input folder whose hash database is used as the reference set.")
    parser.add_argument('-s', '--stages', nargs='+', default=STAGES, choices=STAGES,
                        help="Pipeline stages to run.")
    parser.add_argument('-f', '--force', action='store_true',
                        help="Regenerate databases/caches even when they already exist.")
    parser.add_argument('-n', '--name', type=str, default=None,
                        help="Experiment name added to the results folder and to the database/cache artifact names.")
    args = parser.parse_args()

    name = sanitize_experiment_name(args.name) if args.name else None

    models = {}
    for entry in args.models:
        if "=" in entry:
            label, model_name = entry.split("=", 1)
        elif entry in DEFAULT_MODELS:
            label, model_name = entry, DEFAULT_MODELS[entry]
        else:
            parser.error(f"Unknown model label '{entry}'. Use label=hf/checkpoint for custom models.")
        # The label becomes the generated class name, so it also names the database
        # folder and the cache file of this run.
        models[f"{label}_{name}" if name else label] = model_name

    # Expand the requested distortion families into the generated folder names.
    folders = distortion_folders(settings, args.distortions)
    print(f"Models: {list(models)}")
    print(f"Evaluating {len(folders)} distortion folders: {folders}")

    result_folders = {}
    failures = {}
    for label, model_name in models.items():
        print(f"\n{'=' * 70}\n{label} -> {model_name}\n{'=' * 70}")
        key, variant = register_variant(label, model_name)

        try:
            if "database" in args.stages:
                generate_databases(variant, label, settings, args.input_folders, args.force)
            if "cache" in args.stages:
                generate_caches(variant, label, settings, folders, args.force)
            if "experiment" in args.stages:
                run = PerceptionHash(
                    source="load",
                    input_folders=args.input_folders,
                    distortion_techniques=folders,
                    hashing_techniques=[key],
                    graphs=args.graphs,
                    databases=[args.database],
                    cache=True,
                    name=name,
                )
                result_folders[label] = run.run_name
        except Exception as error:
            failures[label] = repr(error)
            print(f"[{label}] FAILED: {error}")

    print(f"\n{'=' * 70}\nSummary\n{'=' * 70}")
    for label in models:
        if label in failures:
            print(f"{label}: failed - {failures[label]}")
        else:
            print(f"{label}: ok{' -> results/' + result_folders[label] if label in result_folders else ''}")


if __name__ == "__main__":
    main()
