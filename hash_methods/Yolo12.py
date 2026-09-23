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


def letterbox(image: Image.Image, new_size: int = 640, fill_color=(114, 114, 114)):
    """Resize and pad an image to a square canvas without distorting its content.

    The metadata returned by this helper tells the pooling step which pixels belong
    to the real image and which belong to the letterbox padding. This is important
    because the YOLO attention feature maps are computed on the padded canvas, but
    the hash should represent only the visible content.
    """
    w, h = image.size
    scale = min(new_size / w, new_size / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))

    resized = image.resize((new_w, new_h), Image.BILINEAR)
    canvas = Image.new("RGB", (new_size, new_size), fill_color)
    pad_x = (new_size - new_w) // 2
    pad_y = (new_size - new_h) // 2
    canvas.paste(resized, (pad_x, pad_y))

    meta = {"pad_x": pad_x, "pad_y": pad_y, "content_w": new_w, "content_h": new_h, "canvas_size": new_size}
    return canvas, meta


class Yolo12(HashMethod):
    """YOLOv12 area-attention embedding hash.

    Instead of using the model output for detection tasks directly, this method
    reads internal area-attention feature maps and pools them into a compact
    descriptor. This makes it a strong embedding-based baseline for perceptual
    similarity, while still benefiting from a YOLO backbone tuned for image
    understanding.
    """

    # Any of the official YOLOv12 checkpoints work here: yolo12n/s/m/l/x.pt
    DEFAULT_MODEL_NAME = "yolo12l.pt"
    DEFAULT_IMG_SIZE = 640
    # Index/indices into the list of AAttn (area-attention) modules found in the
    # model. -1 -> the deepest / last area-attention block. Pass a list of indices
    # (e.g. [-2, -1]) to fuse features from multiple A2 blocks (multi-scale fusion).
    DEFAULT_ATTN_LAYER_INDICES = [-1]
    DEFAULT_POOLING = "gem"     # "gem" or "avg"
    DEFAULT_GEM_P = 3.0
    DEFAULT_TTA_ANGLES = None   # e.g. [0, 90, 180, 270] to enable rotation TTA

    def __init__(
        self,
        model_name=DEFAULT_MODEL_NAME,
        img_size=DEFAULT_IMG_SIZE,
        attn_layer_indices=None,
        pooling=DEFAULT_POOLING,
        gem_p=DEFAULT_GEM_P,
        tta_angles=DEFAULT_TTA_ANGLES,
        cache_name="Yolo12",
    ):
        self.databases = None
        with open("Settings.json") as file:
            settings = json.load(file)
        self.database_path = os.path.join(settings["working_directory"], "databases")
        self.model_name = model_name
        self.img_size = img_size
        self.attn_layer_indices = attn_layer_indices if attn_layer_indices is not None else list(
            self.DEFAULT_ATTN_LAYER_INDICES
        )
        self.pooling = pooling
        self.gem_p = gem_p
        self.tta_angles = tta_angles
        self.cache_filename = cache_name if cache_name.endswith(".pt") else f"{cache_name}.pt"

        self.yolo = None            # ultralytics.YOLO wrapper
        self.model = None           # underlying nn.Module (yolo.model)
        self.device = None
        self.hook_handles = []
        self._capture_keys = []
        self._captured = {}

        self.databases_loaded = None
        self.new_fp = {}
        self.cache = None
        self.cache_path = None

    def load_ci(self):
        """Load the YOLOv12 model and register the hooks that expose attention features."""
        if self.model is None:
            from ultralytics import YOLO
            from ultralytics.nn.modules.block import AAttn

            self.device = "mps" if torch.backends.mps.is_available() else "cpu"
            print(f"Using device: {self.device}")

            self.yolo = YOLO(self.model_name)
            self.yolo.to(self.device)
            self.model = self.yolo.model
            self.model.eval()

            # Locate every area-attention (A2) block YOLOv12 uses inside its
            # R-ELAN / A2C2f stages, and tap the one(s) we want features from.
            attn_layers = [m for m in self.model.modules() if isinstance(m, AAttn)]
            if not attn_layers:
                raise Exception(
                    f"No AAttn (area-attention) modules found in '{self.model_name}'. "
                    "Make sure this is a YOLOv12 checkpoint, not an older YOLO version."
                )

            self._capture_keys = []
            for idx in self.attn_layer_indices:
                target_layer = attn_layers[idx]
                key = f"attn_{idx}"
                self._capture_keys.append(key)

                def _make_hook(k):
                    def _hook(module, inputs, output):
                        self._captured[k] = output
                    return _hook

                handle = target_layer.register_forward_hook(_make_hook(key))
                self.hook_handles.append(handle)

            print(next(self.model.parameters()).device)

    def _valid_mask(self, meta, feat_h, feat_w):
        """
        Build a soft (0-1) mask, at the feature map's resolution, marking which
        cells correspond to real image content vs. letterbox padding. Cells that
        straddle the boundary get a fractional weight via area interpolation.
        """
        canvas_size = meta["canvas_size"]
        full_mask = torch.zeros(1, 1, canvas_size, canvas_size)
        y0, y1 = meta["pad_y"], meta["pad_y"] + meta["content_h"]
        x0, x1 = meta["pad_x"], meta["pad_x"] + meta["content_w"]
        full_mask[:, :, y0:y1, x0:x1] = 1.0
        mask = F.interpolate(full_mask, size=(feat_h, feat_w), mode="area")
        return mask

    def _masked_pool(self, feat_map, mask):
        """
        Pool a (1, C, H, W) feature map over only the "real content" area,
        weighting by the soft mask. Supports plain masked-average or GeM.
        """
        mask = mask.to(feat_map.device)
        denom = mask.sum(dim=(2, 3)).clamp(min=1e-6)  # (1,1)

        if self.pooling == "gem":
            eps = 1e-6
            clamped = feat_map.clamp(min=eps)
            pooled = (clamped.pow(self.gem_p) * mask).sum(dim=(2, 3)) / denom
            pooled = pooled.pow(1.0 / self.gem_p)
        else:
            pooled = (feat_map * mask).sum(dim=(2, 3)) / denom
        return pooled

    def _preprocess(self, image: Image.Image):
        canvas, meta = letterbox(image, self.img_size)
        array = np.asarray(canvas, dtype=np.float32) / 255.0  # HWC, 0-1
        tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)  # 1x3xHxW
        return tensor, meta

    def _embed_single(self, image: Image.Image):
        """Build one embedding from the YOLOv12 attention feature map for a single image."""
        tensor, meta = self._preprocess(image)
        tensor = tensor.to(self.device)

        with torch.no_grad():
            self._captured.clear()
            _ = self.model(tensor)

            pooled_parts = []
            for key in self._capture_keys:
                feat_map = self._captured.get(key)
                if feat_map is None:
                    raise Exception(f"Area-attention hook '{key}' did not fire; check attn_layer_indices.")
                _, _, fh, fw = feat_map.shape
                mask = self._valid_mask(meta, fh, fw)
                pooled_parts.append(self._masked_pool(feat_map, mask))

            pooled = torch.cat(pooled_parts, dim=1) if len(pooled_parts) > 1 else pooled_parts[0]
        return pooled

    def image_to_features(self, image):
        """Produce a normalized embedding with optional rotation augmentation."""
        image = image.convert("RGB")
        angles = self.tta_angles if self.tta_angles else [0]

        embeddings = []
        for angle in angles:
            variant = image if angle == 0 else image.rotate(angle, expand=True, fillcolor=(114, 114, 114))
            embeddings.append(self._embed_single(variant))

        with torch.no_grad():
            if len(embeddings) == 1:
                result = embeddings[0]
            else:
                # Average normalized embeddings across rotated variants, then
                # re-normalize so a single orientation does not dominate.
                normed = [e / e.norm(dim=-1, keepdim=True) for e in embeddings]
                result = torch.stack(normed, dim=0).mean(dim=0)

            result = result / result.norm(dim=-1, keepdim=True)
        return result

    def get_similar_images(self, images: dict, cache_path=None):
        time1 = time.time()

        # check if a database has been set
        if cache_path is None:
            self.load_ci()
        if self.databases is None:
            raise Exception("No database set for Yolo12. Use set_database() to set a database.")

        # Load the databases if they haven't been loaded yet
        if self.databases_loaded is None:
            self.databases_loaded = {}
            for database in self.databases:
                device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
                self.databases_loaded[database] = torch.load(
                    os.path.join(self.database_path, database, "Yolo12", "0.pt"), map_location=device
                )
                self.databases_loaded[database] = torch.cat(self.databases_loaded[database], dim=0)
                self.databases_loaded[database] = torch.nn.functional.normalize(
                    self.databases_loaded[database], p=2, dim=1
                )

        # Load cache if it hasn't been loaded yet
        if cache_path is not None and cache_path != self.cache_path:
            device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
            self.cache = torch.load(os.path.join(cache_path, self.cache_filename), map_location=device)
            self.cache = torch.cat(self.cache, dim=0)
            self.cache = torch.nn.functional.normalize(self.cache, p=2, dim=1)
            self.cache_path = cache_path

        if cache_path is not None:
            for key, value in images.items():
                image_hashes = self.cache[value.min():(value.max() + 1)]

                # Compute cosine similarity
                cosine_sim = torch.mm(image_hashes, self.databases_loaded[self.databases[0]].t())

                # Tensor to cpu and numpy array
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