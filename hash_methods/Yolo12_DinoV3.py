from .HashMethod import HashMethod
from .Yolo12 import Yolo12
from .DinoV3 import DinoV3
import os
import json
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from tqdm import tqdm
from Utilities import extract_number
import time


class Yolo12_DinoV3(HashMethod):
    """
    Fuses YOLOv12's area-attention (A2) embedding with a DINOv3 self-supervised
    embedding into a single descriptor: each sub-embedding is L2-normalized
    independently, concatenated, then the combined vector is L2-normalized again.

    DINOv3 is trained with heavy crop / blur / color-jitter augmentation
    invariance built in (it's the same model family used for image
    copy-detection benchmarks), so it's expected to carry most of the
    robustness YOLO12 alone lacks on crop_rotation, rotation, compression and
    blur, while YOLO12 still contributes its detection-oriented, localization
    aware signal.
    """

    def __init__(self, yolo_kwargs=None, dino_kwargs=None, cache_name="Yolo12_DinoV3"):
        self.databases = None
        with open("Settings.json") as file:
            settings = json.load(file)
        self.database_path = os.path.join(settings["working_directory"], "databases")
        self.cache_filename = cache_name if cache_name.endswith(".pt") else f"{cache_name}.pt"

        self.yolo = Yolo12(**(yolo_kwargs or {}))
        self.dino = DinoV3(**(dino_kwargs or {}))

        self.databases_loaded = None
        self.new_fp = {}
        self.cache = None
        self.cache_path = None

    def load_ci(self):
        self.yolo.load_ci()
        self.dino.load_ci()

    def image_to_features(self, image):
        yolo_feat = self.yolo.image_to_features(image)
        dino_feat = self.dino.image_to_features(image).to(yolo_feat.device)
        fused = torch.cat([yolo_feat, dino_feat], dim=1)
        fused = fused / fused.norm(dim=-1, keepdim=True)
        return fused

    def get_similar_images(self, images: dict, cache_path=None):
        time1 = time.time()

        if cache_path is None:
            self.load_ci()
        if self.databases is None:
            raise Exception("No database set for Yolo12_DinoV3. Use set_database() to set a database.")

        if self.databases_loaded is None:
            self.databases_loaded = {}
            for database in self.databases:
                device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
                self.databases_loaded[database] = torch.load(
                    os.path.join(self.database_path, database, "Yolo12_DinoV3", "0.pt"), map_location=device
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