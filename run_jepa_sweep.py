"""Run the full database -> cache -> experiment pipeline for Core-JEPA weights.

Each checkpoint is registered as its own HashMethod subclass so that its derived
artifacts stay isolated:
- databases/<input>/<label>/0.pt
- cache/<input>/<distortion>/<label>.pt
- results/<timestamp>/... entries tied to that exact model

This allows comparing multiple Core-JEPA weight URLs without collisions in the
shared project folders.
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

from hash_methods.Jepa import CoreJepa
from PerceptionHash import PerceptionHash
from Utilities import rename_images_in_input_folder, sanitize_experiment_name
from run_experiment import DISTORTION_METHODS, distortion_folders

# Labels become the on-disk artifact names. Additional weight URLs can be
# provided with --models label=https://...
DEFAULT_MODELS = {
    "CoreJepa": CoreJepa.CHECKPOINT_URL,
}

STAGES = ["database", "cache", "experiment"]


def register_variant(label, checkpoint_url, image_size=None, gem_p=None):
    """Create and register a CoreJepa subclass pinned to one weight URL."""
    attributes = {"CHECKPOINT_URL": checkpoint_url}
    if image_size is not None:
        attributes["DEFAULT_IMAGE_SIZE"] = image_size
    if gem_p is not None:
        attributes["DEFAULT_GEM_P"] = gem_p
    variant = type(label, (CoreJepa,), attributes)

    key = label.lower()
    HASH_METHODS[key] = variant
    for section in RESULT_THRESHOLDS:
        if "CoreJepa" in RESULT_THRESHOLDS[section]:
            RESULT_THRESHOLDS[section][label] = RESULT_THRESHOLDS[section]["CoreJepa"]
    AMOUNT_OF_IMAGES[label] = AMOUNT_OF_IMAGES["CoreJepa"]
    AMOUNT_OF_THREADS[label] = AMOUNT_OF_THREADS["CoreJepa"]
    return key, variant


def free_model(hash_object):
    """Clear large model weights from memory after each pipeline stage."""
    hash_object.model = None
    hash_object.processor = None
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def generate_databases(variant, label, settings, input_folders, force):
    """Generate database files for each configured input folder and variant."""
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


def generate_caches(variant, label, settings, selected_distortions, force):
    """Precompute caches for selected distorted folders for one variant."""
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
            cache_file = os.path.join(cache_path, hash_object.cache_filename)
            if os.path.exists(cache_file) and not force:
                print(f"[{label}] cache for {directory}/{distortion} already exists, skipping.")
                continue

            print(f"[{label}] generating cache for {directory}/{distortion}")
            hash_object.cache_generation(distorted_path, cache_path, -1)
    free_model(hash_object)


def main():
    """Run the Core-JEPA weight sweep across the project pipeline."""
    with open("Settings.json") as file:
        settings = json.load(file)

    parser = argparse.ArgumentParser(
        description="Sweep Core-JEPA weight URLs through the full pipeline."
    )
    parser.add_argument(
        "-m", "--models", nargs="+", default=list(DEFAULT_MODELS.keys()),
        help="Model labels from the built-in list, or label=checkpoint-URL pairs.",
    )
    parser.add_argument(
        "-d", "--distortions", nargs="+", default=list(DISTORTION_METHODS.keys()),
        choices=list(DISTORTION_METHODS.keys()), help="Distortion types to evaluate.",
    )
    parser.add_argument(
        "-g", "--graphs", nargs="+", default=["roc", "general_accuracy"],
        help="Result methods to produce.",
    )
    parser.add_argument(
        "-i", "--input-folders", nargs="+", default=["DISC21in", "DISC21out"],
        choices=list(settings["input_directories"].keys()),
        help="Query folders. Needs one in-database and one out-of-database folder.",
    )
    parser.add_argument(
        "-b", "--database", type=str, default="DISC21in",
        help="Input folder whose hash database is used as the reference set.",
    )
    parser.add_argument(
        "-s", "--stages", nargs="+", default=STAGES, choices=STAGES,
        help="Pipeline stages to run.",
    )
    parser.add_argument(
        "-f", "--force", action="store_true",
        help="Regenerate databases/caches even when they already exist.",
    )
    parser.add_argument(
        "-n", "--name", type=str, default=None,
        help="Experiment name added to result, database, and cache artifact names.",
    )
    parser.add_argument(
        "--image-size", type=int, default=None,
        help="Square input resolution (default: Core-JEPA's 224 pixels).",
    )
    parser.add_argument(
        "--gem-p", type=float, default=None,
        help="GeM pooling exponent when the model returns patch tokens (default: 3).",
    )
    args = parser.parse_args()

    name = sanitize_experiment_name(args.name) if args.name else None
    models = {}
    for entry in args.models:
        if "=" in entry:
            label, checkpoint_url = entry.split("=", 1)
        elif entry in DEFAULT_MODELS:
            label, checkpoint_url = entry, DEFAULT_MODELS[entry]
        else:
            parser.error(f"Unknown model label '{entry}'. Use label=checkpoint-URL for custom weights.")
        models[f"{label}_{name}" if name else label] = checkpoint_url

    folders = distortion_folders(settings, args.distortions)
    print(f"Models: {list(models)}")
    print(f"Evaluating {len(folders)} distortion folders: {folders}")

    result_folders = {}
    failures = {}
    for label, checkpoint_url in models.items():
        print(f"\n{'=' * 70}\n{label} -> {checkpoint_url}\n{'=' * 70}")
        key, variant = register_variant(
            label, checkpoint_url, image_size=args.image_size, gem_p=args.gem_p
        )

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
            result = f" -> results/{result_folders[label]}" if label in result_folders else ""
            print(f"{label}: ok{result}")


if __name__ == "__main__":
    main()
