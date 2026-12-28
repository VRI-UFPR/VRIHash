"""Core-JEPA-based image embedding method.

Core-JEPA (https://huggingface.co/gajeshladhar/core-jepa) is a DINOv3-L/16
backbone continued-trained with the LeJEPA/SIGReg objective on satellite
imagery (arXiv:2511.08544). It is loaded via the `mapminer` package rather
than transformers' AutoModel, following the exact recipe published on the
model card.

IMPORTANT CAVEATS - read before using results from this class:
  - License is CC-BY-NC-3.0: non-commercial use only.
  - Domain: the base backbone (facebook/dinov3-vitl16-pretrain-sat493m) and
    the LeJEPA fine-tuning data (Core-Five HighRes) are both satellite/aerial
    imagery. Reported gains over plain DINOv3 are on remote-sensing scene
    classification benchmarks (AID, UC Merced, RSSCN-7, NWPU-RESISC45).
    There is no evidence this transfers to general (non-aerial) photos, and
    it may underperform a general-purpose DINOv3 checkpoint on such images.
  - Marked "Experimental Status" on the model card: weights/architecture may
    change in future updates to the artifacts repo, which would silently
    invalidate embeddings generated against a prior version.
  - Larger than the vits16 default used elsewhere in this repo (ViT-L/16).

Install prerequisites (not part of this repo's normal dependencies):
    uv pip install mapminer   # or: pip install mapminer
"""

from .HashMethod import HashMethod
import os
import json
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from tqdm import tqdm
from Utilities import extract_number
import time


class CoreJepa(HashMethod):
    """Core-JEPA (LeJEPA-tuned DINOv3-L/16) feature extractor, loaded via mapminer."""

    # Weights hosted in the model's artifacts dataset repo, per the model card.
    CHECKPOINT_URL = (
        "https://huggingface.co/datasets/gajeshladharai/artifacts/resolve/main/dinov3/dinov3_vits16plus_pretrain_lvd1689m.pth"
    )

    # Input resolution. The model card's example uses 224; ViT-L/16 requires
    # multiples of 16 if you change this.
    DEFAULT_IMAGE_SIZE = 224

    # GeM pooling exponent, used only if the model's forward pass turns out to
    # return patch tokens rather than an already-pooled embedding (see the
    # dimensionality check in image_to_features).
    DEFAULT_GEM_P = 3.0

    def __init__(self, cache_name=None, image_size=None, gem_p=None):
        self.databases = None
        with open("Settings.json") as file:
            settings = json.load(file)
        self.database_path = os.path.join(settings["working_directory"], "databases")

        self.image_size = int(image_size or self.DEFAULT_IMAGE_SIZE)
        self.gem_p = float(gem_p) if gem_p is not None else self.DEFAULT_GEM_P
        cache_name = cache_name or self.__class__.__name__
        self.cache_filename = cache_name if cache_name.endswith(".pt") else f"{cache_name}.pt"

        self.model = None
        self.device = None

        self.databases_loaded = None
        self.new_fp = {}
        self.cache = None
        self.cache_path = None

    def load_ci(self):
        """Load the Core-JEPA backbone lazily for one run, via mapminer + torch.hub."""
        if self.model is None:
            from mapminer import models

            self.device = "mps" if torch.backends.mps.is_available() else "cpu"
            print(f"Using device: {self.device}")

            # 1. Initialize the architecture (DINOv3 backbone).
            self.model = models.DINOv3(pretrained=False)

            # 2. Download and load the LeJEPA-tuned weights.
            ckpt = torch.hub.load_state_dict_from_url(self.CHECKPOINT_URL, map_location="cpu")

            # 3. Remap checkpoint keys to the mapminer model structure, as
            #    specified in the model card, then load non-strictly.
            self.model.load_state_dict(
                {k.replace("encoder.model.", "model."): v for k, v in ckpt.items()},
                strict=False,
            )

            self.model.to(self.device)
            self.model.eval()

            print(next(self.model.parameters()).device)

    @staticmethod
    def gem_pool(patch_tokens, p=3.0, eps=1e-6):
        """Generalized Mean pooling over patch tokens.

        p=1 reduces to mean pooling; higher p emphasizes salient/high-activation
        patches. Clamped to eps to keep pow() well-defined for negative values.
        Only used if the model's forward pass returns an unpooled token
        sequence - see the dimensionality check in image_to_features.
        """
        x = patch_tokens.clamp(min=eps).pow(p)
        return x.mean(dim=1).pow(1.0 / p)

    def image_to_features(self, image):
        """Convert one RGB image to a normalized embedding.

        Follows the model card's inference recipe: a uint8 (1, 3, H, W)
        tensor passed through the model's own `.normalize()` before the
        forward pass. The model card's example calls `jepa(x)` directly and
        treats the result as a ready embedding, so this assumes a pooled
        (1, D) output; if the model instead returns unpooled patch tokens
        (1, N, D) for your installed version, it falls back to GeM pooling
        so this still produces a single global vector.
        """
        image = image.convert("RGB").resize((self.image_size, self.image_size))

        array = np.array(image)  # (H, W, C), uint8
        x = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)  # (1, C, H, W), uint8
        x = x.to(self.device)

        with torch.no_grad():
            x = self.model.normalize(x)
            output = self.model(x)

            if output.dim() == 3:
                # Unpooled patch tokens (1, N, D) - pool them ourselves.
                features = self.gem_pool(output, p=self.gem_p)
            else:
                # Already a pooled global embedding (1, D).
                features = output

            features = features / features.norm(dim=-1, keepdim=True)

        return features

    def get_similar_images(self, images: dict, cache_path=None):
        """Compute cosine similarity between query-image features and the database."""
        time1 = time.time()

        if cache_path is None:
            self.load_ci()
        if self.databases is None:
            raise Exception("No database set for CoreJepa. Use set_database() to set a database.")

        if self.databases_loaded is None:
            self.databases_loaded = {}
            for database in self.databases:
                device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
                self.databases_loaded[database] = torch.load(
                    os.path.join(self.database_path, database, self.__class__.__name__, "0.pt"),
                    map_location=device,
                )
                self.databases_loaded[database] = torch.cat(self.databases_loaded[database], dim=0)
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
                cosine_sim = torch.mm(image_hashes, self.databases_loaded[self.databases[0]].t())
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
        """Generate a normalized Core-JEPA embedding database from a source folder."""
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
        """Generate a cache of Core-JEPA embeddings for a distorted image folder."""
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

        torch.save(feature_vectors, os.path.join(output_path, self.cache_filename))
        print(f"Cache written to {os.path.join(output_path, self.cache_filename)}")