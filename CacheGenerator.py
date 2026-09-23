import json
import os
import argparse
from hash_methods import HASH_METHODS
from tqdm import tqdm

def generate_cache(method, vit_model="ViT-L-14-quickgelu", vit_pretrained="openai", vit_cache_name=None):
    print(f"Generating cache for {method}")
    # Load settings from JSON file
    settings = json.load(open('Settings.json'))

    # Define paths for the distorted images and the cache
    distorted_folder = settings["distorted_directory"]
    cache_folder = os.path.join(settings["working_directory"], "cache")

    # Initialize hash objects
    hash_objects = []
    for key, value in HASH_METHODS.items():
        if key == method:
            if key == "vit":
                hash_objects.append(value(vit_model, vit_pretrained, vit_cache_name or "ViT"))
            elif key == "attention_vit":
                hash_objects.append(value(vit_model, vit_pretrained, vit_cache_name or "AttentionHash"))
            else:
                hash_objects.append(value())
    if method == "vit":
        for hash_object in hash_objects:
            hash_object.load_ci()
    # hash_objects = [value() for key, value in HASH_METHODS.items()]
    print(f"Hash objects: {hash_objects}")

    def process_distortion(directory, distortion):
        # Build full paths for distorted and cache directories
        distorted_path = os.path.join(distorted_folder, directory, distortion)
        cache_path = os.path.join(cache_folder, directory, distortion)

        # Check if cache folder exists, if not create it
        os.makedirs(cache_path, exist_ok=True)

        # Generate cache for each hash object
        for hash_object in hash_objects:
            hash_object.cache_generation(distorted_path, cache_path, -1)
            print(f"Generated database for {hash_object.__class__.__name__} for {directory} {distortion}")

    def process_directory(directory):
        print(f"Processing directory {directory}")
        # List all distortions in the directory
        directory_path = os.path.join(distorted_folder, directory)
        distortions = [
            distortion
            for distortion in os.listdir(directory_path)
            if os.path.isdir(os.path.join(directory_path, distortion))
        ]
        print(f"Distortions: {distortions}")
        # Process each distortion sequentially
        for distortion in distortions:
            process_distortion(directory, distortion)

    # Process each directory sequentially
    directories = [
        directory
        for directory in os.listdir(distorted_folder)
        if os.path.isdir(os.path.join(distorted_folder, directory))
    ]
    for directory in tqdm(directories, total=len(directories)):
        process_directory(directory)

    print("All directories have been processed.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pre-compute hashes for every distorted image folder.")
    parser.add_argument('-m', '--method', type=str, nargs='+', required=True,
                        choices=list(HASH_METHODS.keys()) + ["all"],
                        help="Hash method(s) to generate a cache for, or 'all'.")
    parser.add_argument('--vit-model', type=str, default="ViT-L-14-quickgelu",
                        help="OpenCLIP model name to use when generating the ViT cache.")
    parser.add_argument('--vit-pretrained', type=str, default="openai",
                        help="OpenCLIP pretrained weights to use when generating the ViT cache.")
    parser.add_argument('--vit-cache-name', type=str, default=None,
                        help="Output cache file name or stem for ViT-style caches. Defaults to ViT.pt for vit and AttentionHash.pt for attention_vit.")
    args = parser.parse_args()

    methods = list(HASH_METHODS.keys()) if "all" in args.method else args.method
    for method in methods:
        generate_cache(method, args.vit_model, args.vit_pretrained, args.vit_cache_name)