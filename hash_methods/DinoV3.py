"""DINOv3-based image embedding method.

This implementation mirrors the CLIP-style pipeline used by the repository: it
extracts normalized global embeddings from each image, stores them in a database,
and compares them via cosine similarity. The checkpoint is configurable through
DEFAULT_MODEL_NAME and can be overridden by dynamically generated subclasses.
"""

try:
    from transformers import TorchAoConfig
except ImportError:  # pragma: no cover - Transformers may not expose this path
    TorchAoConfig = None

from .HashMethod import HashMethod
import os
import json
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image, ImageFilter, ImageOps
from scipy.ndimage import rotate as scipy_rotate
from tqdm import tqdm
from Utilities import extract_number
import time

try:
    from torchao.quantization.quant_api import IntxWeightOnlyConfig, Int8WeightOnlyConfig
    from torchao.quantization.granularity import PerGroup
except ImportError:  # pragma: no cover - some TorchAO builds omit these configs
    IntxWeightOnlyConfig = None
    Int8WeightOnlyConfig = None
    PerGroup = None


def _build_quant_type(mode):
    """Return a TorchAO config for `mode`, or None when it is not installable here.

    The CUDA-only int4 kernels (tinygemm/mslk) are unavailable on CPU and MPS, so
    int4 goes through the portable low-bit `IntxWeightOnlyConfig` path instead.
    """
    if mode == "none":
        return None
    if mode == "int4":
        if IntxWeightOnlyConfig is None or PerGroup is None:
            return None
        return IntxWeightOnlyConfig(weight_dtype=torch.int4, granularity=PerGroup(128))
    if mode == "int8":
        if Int8WeightOnlyConfig is None:
            return None
        return Int8WeightOnlyConfig()
    raise ValueError(f"Unknown quantization mode: {mode!r} (expected int4, int8 or none)")


class DinoV3(HashMethod):
    """DINOv3 feature extractor built on a Hugging Face vision transformer."""
    # Swap for a smaller/larger checkpoint as needed, e.g.:
    #   facebook/dinov3-vits16-pretrain-lvd1689m   (fast, ~small)
    #   facebook/dinov3-vitb16-pretrain-lvd1689m
    #   facebook/dinov3-vitl16-pretrain-lvd1689m   (default, comparable scale to ViT-L)
    #   facebook/dinov3-vith16plus-pretrain-lvd1689m
    # NOTE: these checkpoints are gated on Hugging Face - request access on the
    # model card and run `huggingface-cli login` (or set HF_TOKEN) before use.
    DEFAULT_MODEL_NAME = "facebook/dinov3-vits16-pretrain-lvd1689m"

    # "int4", "int8" or "none"; override per run with the DINOV3_QUANTIZATION env var.
    DEFAULT_QUANTIZATION = "none"

    # Input resolution and inference precision; subclasses override them (e.g. VRIHash at 320 / fp16).
    INPUT_SIZE = 512
    DTYPE = torch.float32

    def __init__(self, model_name=None, cache_name=None, quantization=None):
        self.databases = None
        with open("Settings.json") as file:
            settings = json.load(file)
        self.database_path = os.path.join(settings["working_directory"], "databases")
        # Resolved from the class so subclasses can pin a different checkpoint.
        self.model_name = model_name or self.DEFAULT_MODEL_NAME
        self.quantization = (
            quantization or os.environ.get("DINOV3_QUANTIZATION") or self.DEFAULT_QUANTIZATION
        ).lower()
        cache_name = cache_name or self.__class__.__name__
        self.cache_filename = cache_name if cache_name.endswith(".pt") else f"{cache_name}.pt"

        self.model = None
        self.processor = None
        self.device = None

        self.databases_loaded = None
        self.new_fp = {}
        self.cache = None
        self.cache_path = None

    def load_ci(self):
        """Load the DINOv3 model and image processor lazily for one run."""
        if self.model is None:
            from transformers import AutoImageProcessor, AutoModel

            self.device = ("cuda" if torch.cuda.is_available()
                           else "mps" if torch.backends.mps.is_available() else "cpu")
            print(f"Using device: {self.device}")

            processor_kwargs = {}
            
            processor_kwargs["size"] = {"height": self.INPUT_SIZE, "width": self.INPUT_SIZE}

            self.processor = AutoImageProcessor.from_pretrained(self.model_name, **processor_kwargs)

            quant_type = None
            if self.quantization != "none":
                if TorchAoConfig is None:
                    print("Transformers has no TorchAoConfig support; loading DINOv3 unquantized.")
                else:
                    quant_type = _build_quant_type(self.quantization)

                    if quant_type is None:
                        print(
                            f"TorchAO {self.quantization} quantization unavailable; "
                            "loading DINOv3 unquantized."
                        )

            if quant_type is not None:
                try:
                    self.model = AutoModel.from_pretrained(
                        self.model_name,
                        dtype=torch.float32,
                        quantization_config=TorchAoConfig(quant_type=quant_type),
                    )
                    print(f"Using TorchAO {self.quantization} quantization for DINOv3.")
                except Exception as exc:
                    print(f"TorchAO {self.quantization} quantization failed for DINOv3: {exc}")
                    self.model = None

            if self.model is None:
                self.model = AutoModel.from_pretrained(self.model_name, dtype=self.DTYPE)

            self.model.to(self.device)
            self.model.eval()

            print(next(self.model.parameters()).device)

    @staticmethod
    def preprocess_image(image):
        """Normalize source images before they reach the DinoV3 encoder.

        The preprocessing is intentionally classical and model-free:
        - convert to grayscale
        - denoise with a median filter
        - deskew using an OCR-style projection-profile search over small angles
        This keeps the image stable without introducing any learned-model logic.
        """
        if image.mode != "L":
            image = image.convert("L")

        # Mild denoising reduces isolated noise while keeping the structure intact.
        image = image.filter(ImageFilter.MedianFilter(3))
        image = ImageOps.autocontrast(image)

        # Classical OCR deskew: threshold the foreground and scan a small angle
        # range for the orientation that maximizes the variance of the projection
        # profile. This is the same idea used in Ocropy-style deskewing.
        array = np.asarray(image)
        if array.size == 0:
            return image

        # Use a simple foreground threshold based on the dark pixels in the image.
        # Most source images are light backgrounds with darker content, so this
        # reliably isolates the data to be aligned.
        binary = array < np.percentile(array, 85)
        if not np.any(binary):
            return image

        best_angle = 0.0
        best_score = -1.0
        for angle in np.arange(-30.0, 31.0, 0.5):
            rotated = scipy_rotate(binary.astype(np.float32), angle, order=0, reshape=False, cval=1.0)
            row_profile = rotated.sum(axis=1)
            score = float(np.var(row_profile))
            if score > best_score:
                best_score = score
                best_angle = angle

        if abs(best_angle) < 0.5:
            return image

        # Rotate back to the deskewed orientation while preserving the original
        # canvas shape, which keeps DinoV3 input dimensions stable across runs.
        return image.rotate(-best_angle, expand=False, fillcolor=255)

    @staticmethod
    def gem_pool(patch_tokens, p=3.0, eps=1e-6):
        """Generalized Mean pooling over patch tokens.

        p=1 reduces to mean pooling; higher p emphasizes salient/high-activation
        patches, which tends to help retrieval-style similarity more than a plain
        average. Clamped to eps to keep pow() well-defined for negative post-LN
        activations.
        """
        x = patch_tokens.clamp(min=eps).pow(p)
        return x.mean(dim=1).pow(1.0 / p)


    def image_to_features(self, image, gem_p=3.0):
        """Convert one RGB image to a normalized embedding.

        Concatenates the CLS token with GeM-pooled patch tokens (registers
        excluded) for a richer, salience-weighted global descriptor than CLS
        alone or plain mean-pooling.
        """
        image = image.convert("RGB")

        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device, self.DTYPE if v.is_floating_point() else v.dtype) for k, v in inputs.items()}

        num_reg = getattr(self.model.config, "num_register_tokens", 0)

        with torch.no_grad():
            outputs = self.model(**inputs)
            cls_feat = outputs.pooler_output.float()                      # (1, D)
            patch_tokens = outputs.last_hidden_state[:, 1 + num_reg:, :].float()  # skip CLS + registers; pool in fp32
            patch_feat = self.gem_pool(patch_tokens, p=gem_p)             # (1, D)
            features = torch.cat([cls_feat, patch_feat], dim=-1).float()  # (1, 2D)
            features = features / features.norm(dim=-1, keepdim=True)

        return features

    def get_similar_images(self, images: dict, cache_path=None):
        """Compute cosine similarity between query-image features and the database."""
        time1 = time.time()

        if cache_path is None:
            self.load_ci()
        if self.databases is None:
            raise Exception("No database set for DinoV3. Use set_database() to set a database.")

        # Load the reference embeddings only once, then keep them in memory for the
        # remaining experiment logic.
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
        """Generate a normalized DINOv3 embedding database from a source folder."""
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
        """Generate a cache of DINOv3 embeddings for a distorted image folder."""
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