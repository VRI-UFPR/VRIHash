import argparse
import json
import os

from PerceptionHash import PerceptionHash
from hash_methods import HASH_METHODS
from result_methods import RESULT_METHODS

# Distortion types under study, mapped to the ImageDistorter CLI method that produces them.
DISTORTION_METHODS = {
    "rotate": "rotation",
    "scale": "scale",
    "blur": "blur",
    "color_distortion": "distort_color",
    "compression": "compression",
    "crop_rotation": "crop_rotation",
    "noise": "noise",
    "watermark": "watermark",
    "crop": "crop",
    "overlay": "overlay",
    "collage": "collage",
    "occlusion": "occlusion",
    "patch_shuffle": "patch_shuffle",
    "perspective": "perspective",
    "elastic": "elastic",
    "pixelate": "pixelate",
    "caption": "caption",
    "solarize": "solarize",
    "posterize": "posterize",
    "channel_shuffle": "channel_shuffle",
    "double_compression": "double_compression",
}


def distortion_folders(settings, distortion_types):
    """Expand distortion types into the per-parameter folder names ImageDistorter creates."""
    folders = []
    for distortion in distortion_types:
        for param in settings["distortion_settings"][distortion]:
            folders.append(f"{distortion}-{str(param).replace('.', '_')}")
    return folders


if __name__ == "__main__":
    with open("Settings.json") as file:
        settings = json.load(file)

    parser = argparse.ArgumentParser(description="Run the DISC21 per-distortion hash robustness experiment.")
    parser.add_argument('-t', '--hashes', nargs='+', required=True, choices=list(HASH_METHODS.keys()),
                        help="Hash methods to evaluate.")
    parser.add_argument('-d', '--distortions', nargs='+', default=list(DISTORTION_METHODS.keys()),
                        choices=list(DISTORTION_METHODS.keys()),
                        help="Distortion types to evaluate.")
    parser.add_argument('-g', '--graphs', nargs='+', default=["roc", "general_accuracy"],
                        choices=list(RESULT_METHODS.keys()),
                        help="Result methods to produce.")
    parser.add_argument('-i', '--input-folders', nargs='+', default=["DISC21in", "DISC21out"],
                        choices=list(settings["input_directories"].keys()),
                        help="Query folders. Needs one in-database and one out-of-database folder.")
    parser.add_argument('-b', '--database', type=str, default="DISC21in",
                        help="Input folder whose hash database is used as the reference set.")
    args = parser.parse_args()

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
    )
