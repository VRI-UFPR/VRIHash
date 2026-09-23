"""Measure average single-image hashing time for the selected hash methods.

Reports mean / median / std / p95 per image, plus throughput, for the embedding
(hash) step only - database lookup and similarity search are excluded.
"""

import argparse
import csv
import gc
import json
import os
import time

import torch
from PIL import Image

from hash_methods import HASH_METHODS
from run_dinov3_sweep import DEFAULT_MODELS, register_variant

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def collect_images(folder, amount):
    files = sorted(
        file for file in os.listdir(folder)
        if file.lower().endswith(IMAGE_EXTENSIONS) and os.path.isfile(os.path.join(folder, file))
    )
    return [os.path.join(folder, file) for file in files[:amount]]


def hash_once(hash_object, image):
    if hasattr(hash_object, "image_to_features"):
        return hash_object.image_to_features(image)
    return hash_object.hasher.compute(image)


def synchronize(hash_object):
    if getattr(hash_object, "device", None) == "mps":
        torch.mps.synchronize()
    elif getattr(hash_object, "device", None) == "cuda":
        torch.cuda.synchronize()


def percentile(sorted_values, fraction):
    index = min(len(sorted_values) - 1, int(round(fraction * (len(sorted_values) - 1))))
    return sorted_values[index]


def benchmark(hash_object, image_paths, warmup, preload):
    if hasattr(hash_object, "load_ci"):
        hash_object.load_ci()

    images = [Image.open(path).convert("RGB") for path in image_paths] if preload else None

    for path in image_paths[:warmup]:
        image = images[0] if preload else Image.open(path).convert("RGB")
        hash_once(hash_object, image)
    synchronize(hash_object)

    timings = []
    for index, path in enumerate(image_paths):
        image = images[index] if preload else Image.open(path).convert("RGB")
        start = time.perf_counter()
        hash_once(hash_object, image)
        synchronize(hash_object)
        timings.append(time.perf_counter() - start)

    timings.sort()
    count = len(timings)
    mean = sum(timings) / count
    variance = sum((value - mean) ** 2 for value in timings) / count
    median = timings[count // 2] if count % 2 else (timings[count // 2 - 1] + timings[count // 2]) / 2

    return {
        "images": count,
        "mean_s": mean,
        "median_s": median,
        "std_s": variance ** 0.5,
        "min_s": timings[0],
        "max_s": timings[-1],
        "p95_s": percentile(timings, 0.95),
        "images_per_second": 1 / mean if mean else 0.0,
        "device": getattr(hash_object, "device", "cpu") or "cpu",
    }


def release(hash_object):
    if hasattr(hash_object, "model"):
        hash_object.model = None
    if hasattr(hash_object, "processor"):
        hash_object.processor = None
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def main():
    with open("Settings.json") as file:
        settings = json.load(file)

    parser = argparse.ArgumentParser(description="Benchmark per-image hashing time.")
    parser.add_argument('-t', '--hashes', nargs='+', default=list(DEFAULT_MODELS.keys()),
                        help="Hash method keys from HASH_METHODS, DINOv3 labels, or label=hf/checkpoint pairs.")
    parser.add_argument('-i', '--input-folder', default="DISC21in",
                        choices=list(settings["input_directories"].keys()),
                        help="Folder to draw the benchmark images from.")
    parser.add_argument('-n', '--amount', type=int, default=200, help="Images to time per method.")
    parser.add_argument('-w', '--warmup', type=int, default=5, help="Untimed warmup images per method.")
    parser.add_argument('--include-io', action='store_true',
                        help="Time image loading/decoding as well instead of preloading images.")
    parser.add_argument('-o', '--output', default=None,
                        help="Where to write the results (defaults to <working_directory>/results/hashing_time).")
    args = parser.parse_args()

    image_paths = collect_images(settings["input_directories"][args.input_folder], args.amount)
    if not image_paths:
        parser.error(f"No images found in {settings['input_directories'][args.input_folder]}")

    variants = {}
    for entry in args.hashes:
        if "=" in entry:
            label, model_name = entry.split("=", 1)
            register_variant(label, model_name)
            variants[label] = HASH_METHODS[label.lower()]
        elif entry in DEFAULT_MODELS:
            register_variant(entry, DEFAULT_MODELS[entry])
            variants[entry] = HASH_METHODS[entry.lower()]
        elif entry in HASH_METHODS:
            variants[HASH_METHODS[entry].__name__] = HASH_METHODS[entry]
        else:
            parser.error(f"Unknown hash method '{entry}'.")

    results = {}
    for label, variant in variants.items():
        print(f"\n{'=' * 70}\nTiming {label} on {len(image_paths)} images\n{'=' * 70}")
        hash_object = variant()
        try:
            results[label] = benchmark(hash_object, image_paths, args.warmup, preload=not args.include_io)
            stats = results[label]
            print(f"{label}: {stats['mean_s'] * 1000:.2f} ms/image "
                  f"(median {stats['median_s'] * 1000:.2f} ms, std {stats['std_s'] * 1000:.2f} ms, "
                  f"{stats['images_per_second']:.2f} img/s, device={stats['device']})")
        except Exception as error:
            results[label] = {"error": repr(error)}
            print(f"{label}: FAILED - {error}")
        finally:
            release(hash_object)

    output_folder = args.output or os.path.join(settings["working_directory"], "results", "hashing_time")
    os.makedirs(output_folder, exist_ok=True)
    stamp = time.strftime("%d_%m_%Y - %H_%M_%S")

    with open(os.path.join(output_folder, f"hashing_time_{stamp}.json"), 'w') as file:
        json.dump({"images": len(image_paths), "input_folder": args.input_folder,
                   "includes_io": args.include_io, "results": results}, file, indent=2)

    with open(os.path.join(output_folder, f"hashing_time_{stamp}.csv"), 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["hash_method", "device", "images", "mean_ms", "median_ms", "std_ms",
                         "min_ms", "max_ms", "p95_ms", "images_per_second"])
        for label, stats in results.items():
            if "error" in stats:
                continue
            writer.writerow([
                label, stats["device"], stats["images"],
                f"{stats['mean_s'] * 1000:.3f}", f"{stats['median_s'] * 1000:.3f}",
                f"{stats['std_s'] * 1000:.3f}", f"{stats['min_s'] * 1000:.3f}",
                f"{stats['max_s'] * 1000:.3f}", f"{stats['p95_s'] * 1000:.3f}",
                f"{stats['images_per_second']:.3f}",
            ])

    print(f"\nWrote timing results to {output_folder}")


if __name__ == "__main__":
    main()
