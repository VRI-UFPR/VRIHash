"""Run a full hash robustness evaluation across a set of image distortions.

This script is the main entry point for benchmarking one or more hashing methods
against pre-generated distorted image folders. It converts the generic distortion
labels used by the project into the concrete folder names produced by the
ImageDistorter pipeline and then calls the main experiment runner.
"""

import argparse
import json

from PerceptionHash import PerceptionHash
from hash_methods import HASH_METHODS
from result_methods import RESULT_METHODS

# Distortion types under study, mapped to the ImageDistorter CLI method that
# produces the corresponding folder structure. The keys are the user-facing names
# used in the CLI (for example rotate or blur), while the values are the exact
# folder suffixes created by the distortion pipeline.
DISTORTION_METHODS = {
    # "scale": "scale", -- solved
    # "blur": "blur", -- solved
    # "color_distortion": "distort_color", -- solved
    # "compression": "compression", -- solved
    # "crop_rotation": "crop_rotation", -- solved
    # "noise": "noise", -- solved
    # "watermark": "watermark", -- solved
    # "occlusion": "occlusion", -- solved
    # "perspective": "perspective", -- solved
    # "elastic": "elastic", -- solved
    # "caption": "caption", -- solved
    # "posterize": "posterize", -- solved
    # "channel_shuffle": "channel_shuffle", -- solved
    
    # "rotate": "rotation",
    # "double_compression": "double_compression",
    # "crop": "crop",
    "overlay": "overlay",
    "collage": "collage",
    # "patch_shuffle": "patch_shuffle",
    "pixelate": "pixelate",
    # "solarize": "solarize",
}


def distortion_folders(settings, distortion_types):
    """Expand a list of distortion families into the on-disk folder names.

    Example: rotation with values [90, 180, 270] creates distortion folders such
    as rotate-90, rotate-180 and rotate-270, which are later consumed by the
    experiment runner.
    """
    folders = []
    for distortion in distortion_types:
        for param in settings["distortion_settings"][distortion]:
            folders.append(f"{distortion}-{str(param).replace('.', '_')}")
    return folders


if __name__ == "__main__":
    with open("Settings.json") as file:
        settings = json.load(file)

    parser = argparse.ArgumentParser(
        description="Run the DISC21 per-distortion hash robustness experiment."
    )
    parser.add_argument(
        '-t', '--hashes', nargs='+', required=True, choices=list(HASH_METHODS.keys()),
        help="Hash methods to evaluate."
    )
    parser.add_argument(
        '-d', '--distortions', nargs='+', default=list(DISTORTION_METHODS.keys()),
        choices=list(DISTORTION_METHODS.keys()),
        help="Distortion types to evaluate."
    )
    parser.add_argument(
        '-g', '--graphs', nargs='+', default=["roc", "general_accuracy"],
        choices=list(RESULT_METHODS.keys()),
        help="Result methods to produce."
    )
    parser.add_argument(
        '-i', '--input-folders', nargs='+', default=["DISC21in", "DISC21out"],
        choices=list(settings["input_directories"].keys()),
        help="Query folders. Needs one in-database and one out-of-database folder."
    )
    parser.add_argument(
        '-b', '--database', type=str, default="DISC21in",
        help="Input folder whose hash database is used as the reference set."
    )
    parser.add_argument(
        '-n', '--name', type=str, default=None,
        help="Experiment name added to the results folder, e.g. results/<name> - <timestamp>."
    )
    args = parser.parse_args()

    # Convert the logical distortion families into the actual subdirectories that
    # were produced by the distortion generator.
    folders = distortion_folders(settings, args.distortions)
    
    print(f"Evaluating {len(folders)} distortion folders: {folders}")

    PerceptionHash(
        source="load",
        input_folders=args.input_folders,
        distortion_techniques=folders,
        hashing_techniques=args.hashes,
        graphs=args.graphs,
        databases=[args.database],
        cache=True,
        name=args.name,
    )
