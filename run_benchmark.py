"""Full-scale paper benchmark: 50k in-database vs 50k out-of-database DISC21 images.

Stages (each one is resumable and can be run on its own):
  prepare   Build the IN (database) and OUT (never in the database) image lists and
            prove they do not intersect: same file, identical bytes (SHA-256) and
            64-bit pHash near-duplicates. Conflicting OUT images are dropped.
  database  Hash every IN image once per method (hash time recorded per image).
  evaluate  Distort every IN and OUT image in memory with every selected distortion
            (same transforms as ImageDistorter, nothing is written to disk), hash it
            (timed per image) and search the whole database (timed). Per-query top-k
            results are stored in resumable chunks.
  report    Accuracy, ROC/AUC, precision/recall/F1, general-accuracy breakdown and
            timing tables, plus ROC plots.

Evaluation protocol (open-set identification, one decision per query):
  score      highest similarity between the query and any database image
  decision   "in database" when score >= t, answering with the top-1 database image
  TP         IN query whose original is the strict top-1 and score >= t
  FP         any other query with score >= t (OUT query, or IN query with a wrong top-1)
  FN         IN query that is not a TP
  TN         OUT query with score < t
  ROC        TPR = TP / #IN  vs  FPR = (#OUT queries with score >= t) / #OUT

Pair-level protocol (De Geest et al., ViTHash; reported next to the one above as pair_*):
  every (query, database image) pair with similarity >= t is a match, so one query can
  produce many false positives
  TP         IN query whose original is matched
  FP         every other matched pair, for IN and OUT queries alike
  FN         IN query whose original is not matched
"""

import argparse
import csv
import hashlib
import io
import json
import os
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime

import numpy as np
from PIL import Image
from tqdm import tqdm

from ImageDistorter import apply_distortion, encode_jpeg, param_tag, pick_distractor
from Utilities import sanitize_experiment_name

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
STAGES = ["prepare", "database", "evaluate", "report"]
# Exact parameters of the seven distortions evaluated by De Geest et al. (ViTHash).
PROTOCOLS = {
    "vithash": ["blur-2", "color_distortion-0_5", "compression-50", "scale-0_5",
                "crop_rotation-15", "mirror", "rotate-90"],
}
# Parameterless distortions, which therefore have no entry in Settings.json.
PARAMETERLESS = ["mirror"]
# Cosine similarities are quantised to 2 / SIM_BINS for the pair-level counts.
SIM_BINS = 4000
FPR_GRID = np.unique(np.concatenate([[0.0], np.logspace(-5, 0, 101), np.linspace(0, 1, 101)]))


# ----------------------------------------------------------------------------- helpers

def list_images(folder):
    return sorted(
        os.path.join(folder, name) for name in os.listdir(folder)
        if name.lower().endswith(IMAGE_EXTENSIONS)
    )


def ordered_imap(executor, fn, arguments, window):
    """Like executor.map, but keeps at most `window` tasks in flight to bound memory."""
    pending = deque()
    for args in arguments:
        pending.append(executor.submit(fn, *args))
        if len(pending) >= window:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()


def save_npz(path, **arrays):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def load_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def summarize_ms(seconds):
    values = np.asarray(seconds, dtype=np.float64) * 1000
    if values.size == 0:
        return {}
    return {
        "count": int(values.size),
        "mean_ms": float(values.mean()),
        "median_ms": float(np.median(values)),
        "std_ms": float(values.std()),
        "p95_ms": float(np.percentile(values, 95)),
        "min_ms": float(values.min()),
        "max_ms": float(values.max()),
    }


def selected_folders(settings, families, only=None):
    """Expand distortion families into (key, param, folder name); `only` keeps exact folder names."""
    if only:
        families = list(settings["distortion_settings"]) + PARAMETERLESS
    folders = []
    for family in families:
        if family in PARAMETERLESS:
            folders.append((family, None, family))
            continue
        folders.extend((family, param, f"{family}-{param_tag(param)}")
                       for param in settings["distortion_settings"][family])
    if not only:
        return folders

    wanted = [name for entry in only for name in PROTOCOLS.get(entry, [entry])]
    by_name = {name: folder for folder in folders for name in [folder[2]]}
    unknown = [name for name in wanted if name not in by_name]
    if unknown:
        raise SystemExit(f"Unknown distortion folders {unknown}; available: {sorted(by_name)}")
    return [by_name[name] for name in dict.fromkeys(wanted)]


def database_path(root, label):
    return os.path.join(root, "databases", f"{label}.npz")


def chunk_path(root, label, set_name, start):
    return os.path.join(root, "queries", label, set_name, f"{start:08d}.npz")


def latency_path(root, label):
    return os.path.join(root, "timing", f"{label}_search_latency.json")


# ----------------------------------------------------------------------------- prepare

_PHASH = None


def _fingerprint(path):
    global _PHASH
    if _PHASH is None:
        from perception.hashers import PHash
        _PHASH = PHash()
    with open(path, "rb") as file:
        data = file.read()
    with Image.open(io.BytesIO(data)) as image:
        bits = np.asarray(_PHASH.compute(image.convert("RGB"), hash_format="vector"), dtype=bool)
    return hashlib.sha256(data).hexdigest(), int(np.packbits(bits).view(np.uint64)[0])


def prepare(settings, args, root):
    manifest_file = os.path.join(root, "manifest.json")
    if os.path.exists(manifest_file) and not args.force:
        print(f"Manifest already exists at {manifest_file}, skipping prepare (use --force to rebuild).")
        return

    config = settings["benchmark"]
    in_paths = list_images(config["in_directory"])[:args.amount]
    out_paths = list_images(config["out_directory"])[:args.amount]
    if len(in_paths) < args.amount or len(out_paths) < args.amount:
        raise SystemExit(f"Need {args.amount} images per set, found IN={len(in_paths)} OUT={len(out_paths)}.")

    with ProcessPoolExecutor(args.workers) as pool:
        in_fp = list(tqdm(pool.map(_fingerprint, in_paths, chunksize=64), total=len(in_paths), desc="Fingerprinting IN"))
        out_fp = list(tqdm(pool.map(_fingerprint, out_paths, chunksize=64), total=len(out_paths), desc="Fingerprinting OUT"))

    in_by_path = {os.path.realpath(path): i for i, path in enumerate(in_paths)}
    in_by_sha = {sha: i for i, (sha, _) in enumerate(in_fp)}
    conflicts = {}
    for j, (path, (sha, _)) in enumerate(zip(out_paths, out_fp)):
        if os.path.realpath(path) in in_by_path:
            conflicts[j] = ("same_file", in_by_path[os.path.realpath(path)], 0)
        elif sha in in_by_sha:
            conflicts[j] = ("identical_bytes", in_by_sha[sha], 0)

    in_phash = np.array([value for _, value in in_fp], dtype=np.uint64)
    out_phash = np.array([value for _, value in out_fp], dtype=np.uint64)
    for start in tqdm(range(0, len(out_phash), 512), desc="Cross-set pHash search"):
        distances = np.bitwise_count(out_phash[start:start + 512, None] ^ in_phash[None, :])
        nearest = distances.argmin(axis=1)
        best = distances[np.arange(len(nearest)), nearest]
        for offset in np.nonzero(best <= args.near_duplicate_bits)[0]:
            conflicts.setdefault(start + int(offset),
                                 ("phash_near_duplicate", int(nearest[offset]), int(best[offset])))

    excluded = [
        {"out": out_paths[j], "in": in_paths[i], "reason": reason, "phash_distance": distance}
        for j, (reason, i, distance) in sorted(conflicts.items())
    ]
    kept_out = [path for j, path in enumerate(out_paths) if j not in conflicts]

    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "excluded_out_images.csv"), "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["out", "in", "reason", "phash_distance"])
        writer.writeheader()
        writer.writerows(excluded)

    manifest = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "in_directory": config["in_directory"],
        "out_directory": config["out_directory"],
        "requested_amount": args.amount,
        "near_duplicate_bits": args.near_duplicate_bits,
        "excluded_out": len(excluded),
        "in": in_paths,
        "out": kept_out,
    }
    with open(manifest_file, "w") as file:
        json.dump(manifest, file, indent=1)

    print(f"IN={len(in_paths)} OUT={len(kept_out)} "
          f"({len(excluded)} OUT images excluded for intersecting with IN, see excluded_out_images.csv)")


# ----------------------------------------------------------------------------- hashing

def resolve_methods(entries):
    """Accept HASH_METHODS keys, DINOv3 sweep labels, or label=hf/checkpoint pairs."""
    from hash_methods import HASH_METHODS
    from run_dinov3_sweep import DEFAULT_MODELS, register_variant

    methods = {}
    for entry in entries:
        if "=" in entry:
            label, model_name = entry.split("=", 1)
            register_variant(label, model_name)
            methods[label] = HASH_METHODS[label.lower()]
        elif entry in DEFAULT_MODELS:
            register_variant(entry, DEFAULT_MODELS[entry])
            methods[entry] = HASH_METHODS[entry.lower()]
        elif entry in HASH_METHODS:
            methods[HASH_METHODS[entry].__name__] = HASH_METHODS[entry]
        elif entry.lower() == "pdqhash":
            from hash_methods.PDQ_Hash import PDQhash
            methods["PDQhash"] = PDQhash
        else:
            raise SystemExit(f"Unknown hash method '{entry}'.")
    return methods


class Descriptor:
    """Uniform image -> vector wrapper around the project's hash methods."""

    def __init__(self, label, method_class):
        import torch
        self.torch = torch
        self.label = label
        self.method = method_class()
        if hasattr(self.method, "image_to_features"):
            self.kind = "embedding"
            if hasattr(self.method, "load_ci"):
                self.method.load_ci()
        elif getattr(self.method, "hasher", None) is not None:
            self.kind = "binary"
        else:
            raise SystemExit(f"{label} is a multi-stage method without a single descriptor; it cannot be benchmarked here.")

    def synchronize(self):
        if self.torch.backends.mps.is_available():
            self.torch.mps.synchronize()
        elif self.torch.cuda.is_available():
            self.torch.cuda.synchronize()

    def __call__(self, image):
        """Return (1-D descriptor, hashing time in seconds)."""
        start = time.perf_counter()
        if self.kind == "embedding":
            features = self.method.image_to_features(image)
            self.synchronize()
            elapsed = time.perf_counter() - start
            return features.detach().float().cpu().numpy().reshape(-1), elapsed
        bits = self.method.hasher.compute(image, hash_format="vector")
        elapsed = time.perf_counter() - start
        return np.asarray(bits, dtype=bool).reshape(-1), elapsed


def _normalize(features):
    features = np.asarray(features, dtype=np.float32)
    return features / np.clip(np.linalg.norm(features, axis=1, keepdims=True), 1e-12, None)


def _pack_bits(bits):
    padding = -bits.shape[1] % 64
    bits = np.pad(bits.astype(bool), ((0, 0), (0, padding)))
    return np.packbits(bits, axis=1).view(np.uint64)


class Index:
    """Exhaustive database search: cosine similarity for embeddings, 1 - Hamming/bits for binary hashes."""

    def __init__(self, kind, features):
        self.kind = kind
        self.size = len(features)
        if kind == "embedding":
            import torch
            self.torch = torch
            self.device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
            self.db = torch.from_numpy(_normalize(features)).to(self.device)
        else:
            self.bits = features.shape[1]
            self.db = _pack_bits(features)

    def search(self, queries, k, true_idx=None, count_pairs=False):
        """Top-k search. Returns a dict with top_sim, top_idx and, for IN queries, true_sim.

        With count_pairs it also returns the similarity bin of the best match (top_bin) and of
        the true original (true_bin), plus pair_hist: how many (query, database image) pairs fall
        in each bin. Bins grow with similarity, see bin_threshold().
        """
        k = min(k, self.size)
        result = {}
        if self.kind == "embedding":
            torch = self.torch
            q = torch.from_numpy(_normalize(queries)).to(self.device)
            sims = q @ self.db.T
            top_sim, top_idx = torch.topk(sims, k, dim=1)
            result["top_sim"] = top_sim.cpu().numpy()
            result["top_idx"] = top_idx.cpu().numpy().astype(np.int32)
            if true_idx is not None:
                rows = torch.arange(len(q), device=self.device)
                cols = torch.from_numpy(np.asarray(true_idx, dtype=np.int64)).to(self.device)
                result["true_sim"] = sims[rows, cols].cpu().numpy()
            if count_pairs:
                bins = ((sims.clamp(-1, 1) + 1) * (SIM_BINS / 2)).long().clamp_(max=SIM_BINS - 1)
                result["pair_hist"] = torch.bincount(bins.flatten().cpu(), minlength=SIM_BINS).numpy()
                result["top_bin"] = bins.amax(dim=1).cpu().numpy().astype(np.int32)
                if true_idx is not None:
                    result["true_bin"] = bins[rows, cols].cpu().numpy().astype(np.int32)
            return result

        q = _pack_bits(np.asarray(queries))
        parts = {}
        for s in range(0, len(q), 128):
            distances = np.bitwise_count(q[s:s + 128, None, :] ^ self.db[None, :, :]).sum(axis=2, dtype=np.int32)
            sims = 1.0 - distances.astype(np.float32) / self.bits
            part = np.argpartition(-sims, k - 1, axis=1)[:, :k]
            part_sims = np.take_along_axis(sims, part, axis=1)
            order = np.argsort(-part_sims, axis=1, kind="stable")
            parts.setdefault("top_idx", []).append(np.take_along_axis(part, order, axis=1).astype(np.int32))
            parts.setdefault("top_sim", []).append(np.take_along_axis(part_sims, order, axis=1))
            rows = np.arange(len(sims))
            if true_idx is not None:
                parts.setdefault("true_sim", []).append(sims[rows, true_idx[s:s + 128]])
            if count_pairs:
                bins = self.bits - distances
                parts.setdefault("pair_hist", []).append(np.bincount(bins.ravel(), minlength=self.bits + 1)[None])
                parts.setdefault("top_bin", []).append(bins.max(axis=1))
                if true_idx is not None:
                    parts.setdefault("true_bin", []).append(bins[rows, true_idx[s:s + 128]])
        result = {key: np.concatenate(value) for key, value in parts.items()}
        if count_pairs:
            result["pair_hist"] = result["pair_hist"].sum(axis=0)
        return result


def bin_threshold(position, bins):
    """Similarity threshold equivalent to "bin >= position" for a histogram with `bins` bins."""
    return position * 2 / SIM_BINS - 1 if bins == SIM_BINS else position / (bins - 1)


# ----------------------------------------------------------------------------- database

def build_database(descriptor, paths, path, args):
    for image_path in paths[:args.warmup]:
        descriptor(load_rgb(image_path))

    vectors, times = [], []
    with ThreadPoolExecutor(4) as pool:
        images = ordered_imap(pool, load_rgb, ((p,) for p in paths), 64)
        for image in tqdm(images, total=len(paths), desc=f"[{descriptor.label}] database"):
            vector, elapsed = descriptor(image)
            vectors.append(vector)
            times.append(elapsed)

    save_npz(path, features=np.stack(vectors), hash_times=np.asarray(times), kind=np.array(descriptor.kind))
    print(f"[{descriptor.label}] database written to {path} "
          f"(mean hash time {np.mean(times) * 1000:.3f} ms/image)")


# ----------------------------------------------------------------------------- evaluate

_RENDER = {}


def _init_render(distractors, folders):
    _RENDER["distractors"] = distractors
    _RENDER["folders"] = folders


def _render(path, index, positions):
    """Distort one source image in memory and return the JPEG bytes for each requested folder."""
    distractors = _RENDER["distractors"]
    blobs = []
    with Image.open(path) as image:
        image.load()
        for position in positions:
            key, param = _RENDER["folders"][position]
            distorted = apply_distortion(
                image, key, param, index,
                lambda offset: pick_distractor(distractors, index, offset, exclude=path),
            )
            blobs.append(encode_jpeg(distorted, key, param))
    return blobs


def missing_folders(path, names):
    if not os.path.exists(path):
        return list(names)
    with np.load(path) as data:
        return [name for name in names if f"{name}__pair_hist" not in data.files]


def record_search_latency(root, label, index, features, args):
    """Single-query latency against the full database (no batching)."""
    count = min(args.latency_queries, len(features))
    for i in range(min(10, count)):
        index.search(features[i:i + 1], args.topk)
    timings = []
    for i in range(count):
        begin = time.perf_counter()
        index.search(features[i:i + 1], args.topk)
        timings.append(time.perf_counter() - begin)
    os.makedirs(os.path.dirname(latency_path(root, label)), exist_ok=True)
    with open(latency_path(root, label), "w") as file:
        json.dump({"database_size": index.size, **summarize_ms(timings)}, file, indent=2)


def write_chunk(path, start, stop, set_name, index, vectors, times, args):
    arrays = {}
    if os.path.exists(path):
        with np.load(path) as data:
            arrays = {key: data[key] for key in data.files}

    indices = np.arange(start, stop, dtype=np.int64)
    arrays["indices"] = indices
    for name, rows in vectors.items():
        queries = np.stack(rows)
        found, elapsed = {}, 0.0
        for s in range(0, len(queries), args.search_batch):
            true_idx = indices[s:s + args.search_batch] if set_name == "in" else None
            begin = time.perf_counter()
            result = index.search(queries[s:s + args.search_batch], args.topk, true_idx, count_pairs=True)
            elapsed += time.perf_counter() - begin
            for key, value in result.items():
                found.setdefault(key, []).append(value)
        arrays[f"{name}__top_sim"] = np.concatenate(found["top_sim"]).astype(np.float32)
        arrays[f"{name}__top_idx"] = np.concatenate(found["top_idx"]).astype(np.int32)
        arrays[f"{name}__top_bin"] = np.concatenate(found["top_bin"]).astype(np.int32)
        arrays[f"{name}__pair_hist"] = np.sum(found["pair_hist"], axis=0).astype(np.int64)
        if set_name == "in":
            arrays[f"{name}__true_sim"] = np.concatenate(found["true_sim"]).astype(np.float32)
            arrays[f"{name}__true_bin"] = np.concatenate(found["true_bin"]).astype(np.int32)
        arrays[f"{name}__hash_time"] = np.asarray(times[name], dtype=np.float32)
        arrays[f"{name}__search_time"] = np.array(elapsed)
        if args.save_embeddings:
            # Kept so that any metric or descriptor ablation can be recomputed without hashing again.
            arrays[f"{name}__emb"] = (queries.astype(np.float16) if index.kind == "embedding"
                                      else np.packbits(queries, axis=1))
    save_npz(path, **arrays)


def evaluate(args, root, manifest, descriptors, folders):
    names = [name for _, _, name in folders]
    indexes = {}
    for label, descriptor in descriptors.items():
        with np.load(database_path(root, label)) as data:
            features = data["features"]
        if len(features) != len(manifest["in"]):
            raise SystemExit(f"[{label}] database has {len(features)} entries but the manifest has "
                             f"{len(manifest['in'])}; rebuild it with --stages database --force.")
        indexes[label] = Index(descriptor.kind, features)
        record_search_latency(root, label, indexes[label], features, args)
        for image_path in manifest["in"][:args.warmup]:
            descriptor(load_rgb(image_path))

    task_folders = [(key, param) for key, param, _ in folders]
    with ProcessPoolExecutor(args.workers, initializer=_init_render,
                             initargs=(manifest["out"], task_folders)) as pool:
        for set_name in ("in", "out"):
            paths = manifest[set_name][:args.queries]
            progress = tqdm(total=len(paths), desc=f"Evaluating {set_name.upper()} queries")
            for start in range(0, len(paths), args.chunk_size):
                stop = min(start + args.chunk_size, len(paths))
                todo = {}
                for label in descriptors:
                    missing = missing_folders(chunk_path(root, label, set_name, start), names)
                    if missing:
                        todo[label] = set(missing)
                if not todo:
                    progress.update(stop - start)
                    continue

                wanted = [i for i, name in enumerate(names) if any(name in missing for missing in todo.values())]
                vectors = {label: {name: [] for name in missing} for label, missing in todo.items()}
                times = {label: {name: [] for name in missing} for label, missing in todo.items()}
                tasks = ((paths[i], i, wanted) for i in range(start, stop))
                for blobs in ordered_imap(pool, _render, tasks, args.workers * 4):
                    for position, blob in zip(wanted, blobs):
                        name = names[position]
                        image = Image.open(io.BytesIO(blob)).convert("RGB")
                        for label in todo:
                            if name in vectors[label]:
                                vector, elapsed = descriptors[label](image)
                                vectors[label][name].append(vector)
                                times[label][name].append(elapsed)
                    progress.update(1)

                for label in todo:
                    write_chunk(chunk_path(root, label, set_name, start), start, stop, set_name,
                                indexes[label], vectors[label], times[label], args)
            progress.close()


# ----------------------------------------------------------------------------- report

def load_method(root, label, names, limit=None):
    """Concatenate every stored chunk into per-(set, distortion) arrays (queries below `limit` only)."""
    results = {"in": {}, "out": {}}
    for set_name in results:
        folder = os.path.join(root, "queries", label, set_name)
        if not os.path.isdir(folder):
            continue
        parts = {}
        for file in sorted(os.listdir(folder)):
            if not file.endswith(".npz") or file.endswith(".tmp.npz"):
                continue
            with np.load(os.path.join(folder, file)) as data:
                if limit is not None and data["indices"][-1] >= limit:
                    continue
                for name in names:
                    if f"{name}__top_sim" not in data.files:
                        continue
                    entry = parts.setdefault(name, {"indices": [], "top_sim": [], "top_idx": [],
                                                    "true_sim": [], "hash_time": [], "search_time": 0.0,
                                                    "top_bin": [], "true_bin": [], "pair_hist": 0, "has_pairs": True})
                    # Chunks written before the pair-level counts existed only support the per-query metrics.
                    if f"{name}__pair_hist" in data.files:
                        entry["pair_hist"] = entry["pair_hist"] + data[f"{name}__pair_hist"]
                        entry["top_bin"].append(data[f"{name}__top_bin"])
                        if set_name == "in":
                            entry["true_bin"].append(data[f"{name}__true_bin"])
                    else:
                        entry["has_pairs"] = False
                    entry["indices"].append(data["indices"])
                    entry["top_sim"].append(data[f"{name}__top_sim"])
                    entry["top_idx"].append(data[f"{name}__top_idx"])
                    entry["hash_time"].append(data[f"{name}__hash_time"])
                    entry["search_time"] += float(data[f"{name}__search_time"])
                    if set_name == "in":
                        entry["true_sim"].append(data[f"{name}__true_sim"])
        for name, entry in parts.items():
            results[set_name][name] = {
                key: (np.concatenate(value) if isinstance(value, list) and value else value)
                for key, value in entry.items()
            }
    return results


def outcomes(in_data):
    """Per IN query: decision score, strict top-1 correctness, similarity to the original, best impostor."""
    top_sim, top_idx = in_data["top_sim"], in_data["top_idx"]
    true_first = top_idx[:, 0] == in_data["indices"]
    best_other = np.where(true_first, top_sim[:, 1], top_sim[:, 0])
    return {
        "score": top_sim[:, 0],
        "correct": in_data["true_sim"] > best_other,
        "true_sim": in_data["true_sim"],
        "best_other": best_other,
    }


def curve_metrics(in_o, out_score):
    """Exact threshold sweep over every distinct score."""
    n_in, n_out = len(in_o["score"]), len(out_score)
    scores = np.concatenate([in_o["score"], out_score])
    tp = np.concatenate([in_o["correct"], np.zeros(n_out, bool)])
    wrong = np.concatenate([~in_o["correct"], np.zeros(n_out, bool)])
    false_alarm = np.concatenate([np.zeros(n_in, bool), np.ones(n_out, bool)])

    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    last = np.r_[np.nonzero(np.diff(sorted_scores))[0], len(scores) - 1]
    tp = np.cumsum(tp[order])[last]
    fa = np.cumsum(false_alarm[order])[last]
    wrong = np.cumsum(wrong[order])[last]

    tpr = tp / n_in
    fpr = fa / n_out
    f1 = 2 * tp / (tp + fa + wrong + n_in)
    best = int(np.argmax(f1))
    return {
        "tpr": tpr,
        "fpr": fpr,
        "auc": float(np.trapezoid(np.r_[0.0, tpr], np.r_[0.0, fpr])),
        "best_threshold": float(sorted_scores[last][best]),
    }


def metrics_at(threshold, in_o, out_score):
    n_in, n_out = len(in_o["score"]), len(out_score)
    hit = in_o["score"] >= threshold
    tp = int(np.sum(hit & in_o["correct"]))
    fp_in = int(np.sum(hit & ~in_o["correct"]))
    fp_out = int(np.sum(out_score >= threshold))
    tn = n_out - fp_out
    predicted = tp + fp_in + fp_out
    precision = tp / predicted if predicted else 0.0
    recall = tp / n_in
    found = in_o["true_sim"] >= threshold
    return {
        "threshold": float(threshold),
        "accuracy": (tp + tn) / (n_in + n_out),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "fpr": fp_out / n_out,
        "tp": tp, "fp": fp_in + fp_out, "fn": n_in - tp, "tn": tn,
        "only_original": int(np.sum(found & (in_o["best_other"] < threshold))),
        "original_plus_extra": int(np.sum(found & (in_o["best_other"] >= threshold))),
        "original_not_found": int(n_in - np.sum(found)),
        "out_no_match": tn,
        "out_matched": fp_out,
    }


def pair_counts(in_data, out_data):
    """Pair-level counts for the report, or None when a chunk predates them."""
    if not (in_data["has_pairs"] and out_data["has_pairs"]):
        return None
    return {
        "hist": in_data["pair_hist"] + out_data["pair_hist"],
        "true_bin": in_data["true_bin"],
        "out_top_bin": out_data["top_bin"],
    }


def pair_curve(counts):
    """Pair-level confusion counts for every threshold "bin >= b"."""
    bins = len(counts["hist"])
    at_least = lambda values: np.cumsum(np.bincount(values, minlength=bins)[::-1])[::-1]
    tp = at_least(counts["true_bin"])
    fp = np.cumsum(counts["hist"][::-1])[::-1] - tp
    fn = len(counts["true_bin"]) - tp
    tn = len(counts["out_top_bin"]) - at_least(counts["out_top_bin"])
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "f1": 2 * tp / np.maximum(2 * tp + fp + fn, 1)}


def pair_metrics_at(curve, position):
    tp, fp, fn, tn = (int(curve[key][position]) for key in ("tp", "fp", "fn", "tn"))
    return {
        "threshold": float(bin_threshold(position, len(curve["f1"]))),
        "f1": float(curve["f1"][position]),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "accuracy": (tp + tn) / (tp + fp + tn + fn),
    }


def best_bin(curve):
    """Highest threshold among the ones that maximise the pair-level F1."""
    return len(curve["f1"]) - 1 - int(np.argmax(curve["f1"][::-1]))


def roc_on_grid(curve):
    position = np.searchsorted(curve["fpr"], FPR_GRID, side="right") - 1
    return np.where(position >= 0, curve["tpr"][np.clip(position, 0, None)], 0.0)


def timing_summary(root, label, results):
    entries = [entry for per_set in results.values() for entry in per_set.values()]
    queries = sum(len(entry["hash_time"]) for entry in entries)
    search_seconds = sum(entry["search_time"] for entry in entries)
    with np.load(database_path(root, label)) as data:
        db_times = data["hash_times"]
        kind = str(data["kind"])
        shape = data["features"].shape
    latency = {}
    if os.path.exists(latency_path(root, label)):
        with open(latency_path(root, label)) as file:
            latency = json.load(file)

    query_hash = summarize_ms(np.concatenate([entry["hash_time"] for entry in entries]))
    db_hash = summarize_ms(db_times)
    return {
        "method": label,
        "kind": kind,
        "descriptor": f"{shape[1]} bits" if kind == "binary" else f"{shape[1]}-d float32",
        "database_size": shape[0],
        "queries": queries,
        "hash_ms_mean": query_hash.get("mean_ms"),
        "hash_ms_median": query_hash.get("median_ms"),
        "hash_ms_std": query_hash.get("std_ms"),
        "hash_ms_p95": query_hash.get("p95_ms"),
        "db_hash_ms_mean": db_hash.get("mean_ms"),
        "search_ms_per_query_batched": search_seconds / queries * 1000 if queries else None,
        "search_ms_single_query_mean": latency.get("mean_ms"),
        "search_ms_single_query_median": latency.get("median_ms"),
        "search_ms_single_query_p95": latency.get("p95_ms"),
    }


def plot_roc(curves, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "Times New Roman", "pdf.fonttype": 42, "ps.fonttype": 42})
    for name, per_label in curves.items():
        fig, ax = plt.subplots(figsize=(6, 5))
        for label, (tpr, auc) in per_label.items():
            ax.plot(FPR_GRID, tpr, label=f"{label} (AUC = {auc:.4f})")
        ax.plot([0, 1], [0, 1], linestyle=":", color="grey", linewidth=0.8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.01)
        ax.set_xlabel("False Positive Rate", fontsize=14)
        ax.set_ylabel("True Positive Rate", fontsize=14)
        ax.set_title(f"ROC {name}", fontsize=16)
        ax.legend(loc="lower right", fontsize=10)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "roc", f"roc_{name}.pdf"), format="pdf")
        plt.close(fig)


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def report(args, root, manifest, labels, folders):
    names = [name for _, _, name in folders]
    fixed_thresholds = {}
    for entry in args.threshold or []:
        label, value = entry.split("=", 1)
        fixed_thresholds[label] = float(value)

    out_dir = os.path.join(root, "reports", datetime.now().strftime("%d_%m_%Y - %H_%M_%S"))
    os.makedirs(os.path.join(out_dir, "roc"))

    metric_rows, roc_rows, timing_rows, curves = [], [], [], {}
    for label in labels:
        results = load_method(root, label, names, args.queries)
        per_name, pairs = {}, {}
        for name in names:
            in_data, out_data = results["in"].get(name), results["out"].get(name)
            if in_data is None or out_data is None:
                print(f"[{label}] no results for {name}, skipping it.")
                continue
            expected_in, expected_out = len(manifest["in"][:args.queries]), len(manifest["out"][:args.queries])
            if len(in_data["indices"]) < expected_in or len(out_data["indices"]) < expected_out:
                print(f"[{label}] WARNING {name} is incomplete: IN {len(in_data['indices'])}/{expected_in}, "
                      f"OUT {len(out_data['indices'])}/{expected_out}")
            per_name[name] = (outcomes(in_data), out_data["top_sim"][:, 0])
            pairs[name] = pair_counts(in_data, out_data)
        if not per_name:
            continue

        if all(pairs.values()):
            pairs["ALL"] = {key: sum(counts[key] for counts in pairs.values()) if key == "hist"
                            else np.concatenate([counts[key] for counts in pairs.values()])
                            for key in ("hist", "true_bin", "out_top_bin")}
        else:
            pairs["ALL"] = None
        pair_curves = {name: pair_curve(counts) if counts else None for name, counts in pairs.items()}
        global_bin = best_bin(pair_curves["ALL"]) if pair_curves["ALL"] else None

        all_in = {key: np.concatenate([in_o[key] for in_o, _ in per_name.values()]) for key in next(iter(per_name.values()))[0]}
        all_out = np.concatenate([out_score for _, out_score in per_name.values()])
        per_name["ALL"] = (all_in, all_out)
        global_curve = curve_metrics(all_in, all_out)
        # Without --threshold, one threshold per method is chosen on the pooled F1 of every distortion.
        global_threshold = fixed_thresholds.get(label, global_curve["best_threshold"])

        for name, (in_o, out_score) in per_name.items():
            curve = global_curve if name == "ALL" else curve_metrics(in_o, out_score)
            best = metrics_at(curve["best_threshold"], in_o, out_score)
            at = metrics_at(global_threshold, in_o, out_score)
            row = {
                "method": label,
                "distortion": name,
                "n_in": len(in_o["score"]),
                "n_out": len(out_score),
                "auc": curve["auc"],
                "top1_identification": float(np.mean(in_o["correct"])),
            }
            row.update({f"global_{key}": value for key, value in at.items()})
            row.update({f"best_f1_{key}": best[key] for key in ("threshold", "accuracy", "precision", "recall", "f1", "fpr")})
            if pair_curves[name]:
                # ViTHash-style scoring: threshold tuned per distortion, and one pooled over all of them.
                tuned = pair_metrics_at(pair_curves[name], best_bin(pair_curves[name]))
                row.update({f"pair_best_{key}": value for key, value in tuned.items()})
                if global_bin is not None:
                    pooled = pair_metrics_at(pair_curves[name], global_bin)
                    row.update({f"pair_global_{key}": value for key, value in pooled.items()})
            metric_rows.append(row)

            tpr = roc_on_grid(curve)
            curves.setdefault(name, {})[label] = (tpr, curve["auc"])
            roc_rows.extend({"method": label, "distortion": name, "fpr": f, "tpr": t} for f, t in zip(FPR_GRID, tpr))

        timing_rows.append(timing_summary(root, label, results))

    write_csv(os.path.join(out_dir, "metrics.csv"), metric_rows)
    write_csv(os.path.join(out_dir, "timing.csv"), timing_rows)
    write_csv(os.path.join(out_dir, "roc_points.csv"), roc_rows)
    plot_roc(curves, out_dir)
    with open(os.path.join(out_dir, "summary.json"), "w") as file:
        json.dump({
            "in_images": len(manifest["in"]),
            "out_images": len(manifest["out"]),
            "excluded_out_images": manifest["excluded_out"],
            "distortions": names,
            "metrics": metric_rows,
            "timing": timing_rows,
        }, file, indent=2)

    print(f"\nReport written to {out_dir}")
    for row in metric_rows:
        if row["distortion"] == "ALL":
            print(f"{row['method']}: AUC={row['auc']:.4f} acc={row['global_accuracy']:.4f} "
                  f"F1={row['global_f1']:.4f} @ t={row['global_threshold']:.4f}"
                  + (f" | pair-level F1={row['pair_global_f1']:.4f} @ t={row['pair_global_threshold']:.4f}"
                     if "pair_global_f1" in row else ""))
    for row in timing_rows:
        print(f"{row['method']}: hash {row['hash_ms_mean']:.3f} ms/image, "
              f"search {row['search_ms_single_query_mean'] or float('nan'):.3f} ms/query "
              f"(batched {row['search_ms_per_query_batched']:.4f} ms/query)")


# ----------------------------------------------------------------------------- main

def main():
    with open("Settings.json") as file:
        settings = json.load(file)
    config = settings.get("benchmark", {})

    parser = argparse.ArgumentParser(description="Full-scale DISC21 benchmark (accuracy, ROC, F1, hash and search time).")
    parser.add_argument('-s', '--stages', nargs='+', default=STAGES, choices=STAGES,
                        help="Stages to run, in order.")
    parser.add_argument('-t', '--hashes', nargs='+', default=None,
                        help="HASH_METHODS keys, DINOv3 sweep labels, or label=hf/checkpoint pairs. "
                             "Required for database/evaluate; report defaults to every evaluated method.")
    families = list(settings["distortion_settings"].keys()) + PARAMETERLESS
    parser.add_argument('-d', '--distortions', nargs='+', default=families, choices=families,
                        help="Distortion families (every value in Settings.json is used).")
    parser.add_argument('--folders', nargs='+', default=None,
                        help="Exact distortion folders (e.g. rotate-90 mirror) or a protocol name "
                             f"({', '.join(PROTOCOLS)}). Overrides --distortions.")
    parser.add_argument('-q', '--queries', type=int, default=None,
                        help="Only use the first N IN and N OUT images as queries (multiple of --chunk-size). "
                             "The database always holds every IN image.")
    parser.add_argument('--save-embeddings', action=argparse.BooleanOptionalAction, default=True,
                        help="Store the hash of every query next to its search results.")
    parser.add_argument('-n', '--name', default="DISC21_50k",
                        help="Benchmark folder: <working_directory>/benchmark/<name>.")
    parser.add_argument('-a', '--amount', type=int, default=config.get("amount", 50000),
                        help="Images per set (IN and OUT) used by prepare.")
    parser.add_argument('--near-duplicate-bits', type=int, default=4,
                        help="OUT images whose 64-bit pHash is within this Hamming distance of an IN image are excluded.")
    parser.add_argument('-w', '--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2),
                        help="Processes used to distort images.")
    parser.add_argument('--chunk-size', type=int, default=1000, help="Source images per resumable chunk.")
    parser.add_argument('--search-batch', type=int, default=256, help="Queries per database search call.")
    parser.add_argument('--topk', type=int, default=10, help="Neighbours stored per query (>= 2).")
    parser.add_argument('--warmup', type=int, default=5, help="Untimed warmup images per method.")
    parser.add_argument('--latency-queries', type=int, default=1000,
                        help="Single-query searches used to measure search latency.")
    parser.add_argument('--threshold', nargs='+', default=None,
                        help="Fixed decision threshold per method as label=value (default: best pooled F1).")
    parser.add_argument('-f', '--force', action='store_true',
                        help="Rebuild the manifest (prepare) and databases. Evaluation always resumes; "
                             "delete <benchmark>/queries/<method> to recompute it.")
    args = parser.parse_args()
    if args.topk < 2:
        parser.error("--topk must be at least 2.")
    if args.queries is not None and (args.queries <= 0 or args.queries % args.chunk_size):
        parser.error("--queries must be a positive multiple of --chunk-size.")

    root = os.path.join(settings["working_directory"], "benchmark", sanitize_experiment_name(args.name))
    os.makedirs(root, exist_ok=True)
    folders = selected_folders(settings, args.distortions, args.folders)

    if "prepare" in args.stages:
        prepare(settings, args, root)
    if args.stages == ["prepare"]:
        return

    manifest_file = os.path.join(root, "manifest.json")
    if not os.path.exists(manifest_file):
        parser.error(f"No manifest at {manifest_file}; run the prepare stage first.")
    with open(manifest_file) as file:
        manifest = json.load(file)
    print(f"Benchmark {root}: IN={len(manifest['in'])} OUT={len(manifest['out'])} images, "
          f"{len(folders)} distortion folders")

    labels = None
    if "database" in args.stages or "evaluate" in args.stages:
        if not args.hashes:
            parser.error("--hashes is required for the database and evaluate stages.")
        descriptors = {label: Descriptor(label, cls) for label, cls in resolve_methods(args.hashes).items()}
        labels = list(descriptors)

        if "database" in args.stages:
            for label, descriptor in descriptors.items():
                path = database_path(root, label)
                if os.path.exists(path) and not args.force:
                    print(f"[{label}] database already exists, skipping.")
                    continue
                build_database(descriptor, manifest["in"], path, args)
        if "evaluate" in args.stages:
            evaluate(args, root, manifest, descriptors, folders)

    if "report" in args.stages:
        if labels is None:
            labels = list(resolve_methods(args.hashes)) if args.hashes else sorted(
                os.listdir(os.path.join(root, "queries")))
        report(args, root, manifest, labels, folders)


if __name__ == "__main__":
    main()
