"""Attention-based perceptual hash built on top of a CLIP ViT backbone.

This file is a drop-in replacement for the existing ViT hash implementation. It
keeps the same public interface as the rest of the project so it can be used in
cache generation, database generation, and matching without changing the
experiment pipeline. The difference is the internal feature extractor: instead of
using the raw CLIP embedding directly, it produces an attention-weighted sign hash
that behaves like a compact, robust binary representation while still working in
the existing cosine-similarity search code.

Where `Vit.image_to_features` returns the raw L2-normalized CLIP embedding
(continuous, compared via cosine similarity), `AttentionHash.image_to_features`
returns a {-1, +1} bit-sign vector produced by:

    patch tokens + per-layer CLS attention   (AttentionExtractor)
    -> attention rollout across all layers    (residual-corrected, not just
                                                the last layer's attention)
    -> outlier/"artifact" token suppression   (training-free attention-sink fix)
    -> attention-weighted token pooling        (blended with the CLS embedding)
    -> fixed random-hyperplane sign hash       (SimHash-style LSH)

Why {-1, +1} and not 0/1: for L2-normalized features projected onto random
hyperplanes, cosine similarity of the two resulting sign vectors is an
unbiased estimator of `1 - 2 * hamming_distance / n_bits`. That means your
EXISTING cosine-similarity matmul-based search (`get_similar_images`,
`calculate_similarity_in_batches`) keeps working unmodified -- cosine
similarity on {-1,+1} vectors *is* (an affine transform of) Hamming
similarity, so there was no need to rewrite your matching/search code, only
the feature extractor.

See attention_hash_core.py for the underlying building blocks and for the
reasoning behind each step (rollout, artifact suppression, blockwise pooling
for partial-match tolerance).
"""

from .HashMethod import HashMethod
import os
import json
import time
import open_clip
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from tqdm import tqdm
from Utilities import extract_number

from .attention_hash_core import (
    AttentionExtractor,
    attention_rollout,
    suppress_artifact_tokens,
    attention_weighted_pool,
    RandomProjectionHasher,
)


class AttentionHash(HashMethod):
    DEFAULT_MODEL_NAME = "ViT-L-14-quickgelu"
    DEFAULT_PRETRAINED = "openai"
    DEFAULT_N_BITS = 256          # hash length in bits
    DEFAULT_SEED = 1234           # fixes the random-hyperplane matrix
    DEFAULT_CLS_WEIGHT = 0.5      # 0 = pure attention-weighted patches, 1 = pure CLS
    DEFAULT_DISCARD_RATIO = 0.0   # fraction of low attention entries zeroed per layer
    DEFAULT_Z_THRESH = 3.0        # robust z-score cutoff for artifact-token detection

    def __init__(
        self,
        model_name=DEFAULT_MODEL_NAME,
        pretrained=DEFAULT_PRETRAINED,
        cache_name="AttentionHash",
        n_bits=DEFAULT_N_BITS,
        seed=DEFAULT_SEED,
        cls_weight=DEFAULT_CLS_WEIGHT,
        discard_ratio=DEFAULT_DISCARD_RATIO,
        z_thresh=DEFAULT_Z_THRESH,
    ):
        self.databases = None
        with open("Settings.json") as file:
            settings = json.load(file)
        self.database_path = os.path.join(settings["working_directory"], "databases")
        self.model_name = model_name
        self.pretrained = pretrained
        self.cache_filename = cache_name if cache_name.endswith(".pt") else f"{cache_name}.pt"

        self.n_bits = n_bits
        self.seed = seed
        self.cls_weight = cls_weight
        self.discard_ratio = discard_ratio
        self.z_thresh = z_thresh

        self.clip_model = None
        self.preprocess = None
        self.device = None
        self.hasher = None
        self.databases_loaded = None
        self.new_fp = {}
        self.new_fn = {}
        self.cache = None
        self.cache_path = None

    def cache_file_path(self, output_path):
        path = os.path.join(output_path, self.cache_filename)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return path

    # ------------------------------------------------------------------ #
    # Model loading
    # ------------------------------------------------------------------ #

    def load_ci(self):
        """Load the CLIP ViT backbone and the random-projection hasher once."""
        if self.clip_model is None:
            self.device = "mps" if torch.backends.mps.is_available() else "cpu"
            print(f"Using device: {self.device}")

            self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(
                self.model_name, pretrained=self.pretrained, device=self.device
            )
            self.clip_model.eval()

            feat_dim = self.clip_model.visual.transformer.width
            self.hasher = RandomProjectionHasher(
                dim=feat_dim, n_bits=self.n_bits, seed=self.seed, device=self.device
            )

            print(next(self.clip_model.parameters()).device)

    # ------------------------------------------------------------------ #
    # Core feature extraction
    # ------------------------------------------------------------------ #

    def image_to_features(self, image):
        """
        Returns a (1, n_bits) float tensor with entries in {-1, +1}: the
        attention-driven perceptual hash for a single PIL image, in a form
        that's drop-in compatible with the rest of this codebase's
        cosine-similarity search.
        """
        image_input = self.preprocess(image).unsqueeze(0).to(self.device)
        visual = self.clip_model.visual

        with torch.no_grad(), AttentionExtractor(visual) as ex:
            visual(image_input)

            cleaned_maps = suppress_artifact_tokens(
                ex.tokens, ex.attn_maps, z_thresh=self.z_thresh
            )
            relevance = attention_rollout(cleaned_maps, discard_ratio=self.discard_ratio)
            pooled_feat = attention_weighted_pool(
                ex.tokens, relevance, cls_embedding=ex.cls_token, cls_weight=self.cls_weight
            )
            bits = self.hasher.hash(pooled_feat)  # (1, n_bits) bool

        return bits.float() * 2 - 1  # {False, True} -> {-1.0, +1.0}

    # ------------------------------------------------------------------ #
    # Everything below mirrors Vit.py's matching / caching machinery
    # unchanged, since {-1,+1} hash vectors slot into the same
    # cosine-similarity pipeline as raw CLIP embeddings.
    # ------------------------------------------------------------------ #

    def get_similar_images(self, images: dict, cache_path=None):
        """Compare a set of query images against the selected database using cosine similarity."""
        time1 = time.time()

        if cache_path is None:
            self.load_ci()
        if self.databases is None:
            raise Exception("No database set for AttentionHash. Use set_database() to set a database.")

        if self.databases_loaded is None:
            self.databases_loaded = {}
            for database in self.databases:
                device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
                self.databases_loaded[database] = torch.load(
                    os.path.join(self.database_path, database, "AttentionHash", "0.pt"),
                    map_location=device,
                )
                self.databases_loaded[database] = torch.cat(self.databases_loaded[database], dim=0)
                # Hash entries are already unit-scale {-1,+1}/sqrt(n_bits) once normalized;
                # normalizing again here is harmless and keeps this identical to Vit.py.
                self.databases_loaded[database] = torch.nn.functional.normalize(
                    self.databases_loaded[database], p=2, dim=1
                )

        if cache_path is not None and cache_path != self.cache_path:
            device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
            self.cache = torch.load(os.path.join(cache_path, self.cache_filename), map_location=device)
            self.cache = torch.cat(self.cache, dim=0)
            self.cache = torch.nn.functional.normalize(self.cache, p=2, dim=1)
            self.cache_path = cache_path

        if cache_path is not None:
            for key, value in images.items():
                image_hashes = self.cache[value.min():(value.max() + 1)]
                database_hashes = self.databases_loaded[self.databases[0]]
                if image_hashes.shape[1] != database_hashes.shape[1]:
                    raise ValueError(
                        f"AttentionHash cache dimension mismatch: cache file {os.path.join(cache_path, self.cache_filename)} "
                        f"has {image_hashes.shape[1]} features, but database {self.databases[0]} has "
                        f"{database_hashes.shape[1]} features. Regenerate the cache with `python CacheGenerator.py -m attention_vit`."
                    )

                # NOTE: cosine similarity here on {-1,+1}-derived vectors is an
                # affine function of Hamming similarity: cos_sim = 1 - 2*hamming/n_bits.
                # If you'd rather work in raw Hamming distance directly (e.g. to set an
                # integer bit-mismatch threshold instead of a cosine cutoff), use
                # attention_hash_core.hamming_distance on the un-normalized +-1 vectors instead.
                cosine_sim = torch.mm(image_hashes, database_hashes.t())
                cosine_sim = cosine_sim.cpu()
                similarities = cosine_sim.numpy()

        time2 = time.time()
        print(f"Time taken for Similarity: {time2 - time1} seconds")

        return similarities.astype(np.float64)

    def set_database(self, database):
        self.databases = database

    def find_optimal_threshold(self, images: dict, cache_path=None):
        return [self.get_similar_images(images, cache_path)]

    def calculate_similarity_in_batches(self, new_features, stored_features, similarity_thresholds, batch_size=100):
        batch_similarities = []
        for i in range(0, len(stored_features), batch_size):
            batch = stored_features[i:i + batch_size]
            batch_tensor = torch.stack(batch)
            batch_similarity = F.cosine_similarity(new_features.unsqueeze(0), batch_tensor, dim=-1)
            batch_similarities.append(batch_similarity.cpu().numpy())

        all_similarities = np.concatenate(batch_similarities)
        sim_dict = {}
        for threshold in similarity_thresholds:
            sim_dict[threshold] = np.where(all_similarities > threshold)[0]

        return sim_dict

    def database_generation(self, images_path, database_path):
        """Generate the signed attention-hash database for a folder of source images."""
        self.load_ci()

        file_extensions = set()
        for file in os.listdir(images_path):
            file_extensions.add(os.path.splitext(file)[1])
        if len(file_extensions) > 1:
            raise Exception("All files must have the same file extension")
        extension = file_extensions.pop()

        feature_vectors = []

        for index in tqdm(range(len(os.listdir(images_path)))):
            file_path = os.path.join(images_path, str(index) + extension)
            with Image.open(file_path) as image:
                image = image.convert("RGB")
                features = self.image_to_features(image)
                feature_vectors.append(features.detach().cpu())

        database_partition = 0
        torch.save(feature_vectors, os.path.join(database_path, str(database_partition) + ".pt"))

        print(f"Hashes written to {os.path.join(database_path, str(database_partition) + '.pt')}")

    def cache_generation(self, images_path, output_path, lenght=-1):
        """Generate the cached attention hashes for one distorted image folder."""
        self.load_ci()

        file_extensions = set()
        for file in os.listdir(images_path):
            file_extensions.add(os.path.splitext(file)[1])
        if len(file_extensions) > 1:
            raise Exception("All files must have the same file extension")
        extension = file_extensions.pop()

        feature_vectors = []

        files = sorted(os.listdir(images_path), key=lambda file: extract_number(file, ".*" + "-", "-" + ".*", ""))

        for filename in tqdm(files):
            if filename.endswith(extension):
                file_path = os.path.join(images_path, filename)
                with Image.open(file_path) as image:
                    image = image.convert("RGB")
                    features = self.image_to_features(image)
                    feature_vectors.append(features.detach().cpu())
                if len(feature_vectors) == lenght:
                    break

        cache_file = self.cache_file_path(output_path)
        torch.save(feature_vectors, cache_file)
        print(f"Hashes written to {cache_file}")
