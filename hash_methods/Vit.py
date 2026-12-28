"""CLIP ViT-based perceptual hashing implementation.

This class encodes each image as a normalized embedding, stores those embeddings
in a reference database, and compares query images using cosine similarity. It is
one of the main model-based baselines in the project and is used both for direct
hash computation and cached evaluation runs.
"""

from .HashMethod import HashMethod
import os
import json
import open_clip
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from tqdm import tqdm
from Utilities import extract_number
import time


class Vit(HashMethod):
    """CLIP ViT embedding method that uses cosine similarity on normalized vectors."""

    DEFAULT_MODEL_NAME = "ViT-L-14-quickgelu"
    DEFAULT_PRETRAINED = "openai"

    def __init__(self, model_name=DEFAULT_MODEL_NAME, pretrained=DEFAULT_PRETRAINED, cache_name="ViT"):
        self.databases = None
        with open("Settings.json") as file:
            settings = json.load(file)
        self.database_path = os.path.join(settings["working_directory"], "databases")
        self.model_name = model_name
        self.pretrained = pretrained
        self.cache_filename = cache_name if cache_name.endswith(".pt") else f"{cache_name}.pt"
        self.clip_model = None
        self.preprocess = None
        self.device = None
        self.databases_loaded = None
        self.new_fp = {}
        self.cache = None
        self.cache_path = None

    def load_ci(self):
        """Load the OpenCLIP model and preprocessing pipeline once per instance."""
        if self.clip_model is None:
            self.device = ("cuda" if torch.cuda.is_available()
                           else "mps" if torch.backends.mps.is_available() else "cpu")

            print(f"Using device: {self.device}")

            self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(
                self.model_name, pretrained=self.pretrained, device=self.device
            )
            self.clip_model.eval()

            print(next(self.clip_model.parameters()).device)

    def image_to_features(self, image):
        """Encode a PIL image into a normalized CLIP embedding vector."""
        image_input = self.preprocess(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            features = self.clip_model.encode_image(image_input)
            features = features / features.norm(dim=-1, keepdim=True)
        return features

    def get_similar_images(self, images: dict, cache_path=None):
        """Compare queued image embeddings against the reference database.

        The method loads the database tensors once, optionally loads a precomputed
        cache for distorted folders, and then returns a NumPy similarity matrix.
        """
        time1 = time.time()

        # The model loads lazily so the object can be created without immediately
        # allocating large weights.
        if cache_path is None:
            self.load_ci()
        if self.databases is None:
            raise Exception("No database set for Vit. Use set_database() to set a database.")

        # Load the database features once and keep them in memory for repeated runs.
        if self.databases_loaded is None:
            self.databases_loaded = {}
            for database in self.databases:
                device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
                # device = torch.device("cpu")
                self.databases_loaded[database] = torch.load(os.path.join(self.database_path, database, "Vit", "0.pt"), map_location=device)
                self.databases_loaded[database] = torch.cat(self.databases_loaded[database], dim=0)
                self.databases_loaded[database] = torch.nn.functional.normalize(self.databases_loaded[database], p=2, dim=1)

        # Load a per-distortion cache when a specific evaluation set is requested.
        if cache_path is not None and cache_path != self.cache_path:
            device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
            self.cache = torch.load(os.path.join(cache_path, self.cache_filename), map_location=device)
            self.cache = torch.cat(self.cache, dim=0)
            self.cache = torch.nn.functional.normalize(self.cache, p=2, dim=1)
            self.cache_path = cache_path

        if cache_path is not None:
            for key, value in images.items():
                image_hashes = self.cache[value.min():(value.max() + 1)]

                # Compute cosine similarity between the image embeddings and the
                # stored database vectors.
                cosine_sim = torch.mm(image_hashes, self.databases_loaded[self.databases[0]].t())
                cosine_sim = cosine_sim.cpu()
                similarities = cosine_sim.numpy()


        # # Calculate similarity
        # for key in images.keys():
        #     if cache_path is not None:
        #         image_hash = self.cache[images[key]]
        #     else:
        #         image_hash = self.ci.image_to_features(images[key])
        #     similarities = {}
        #     for threshold in similarity_thresholds:
        #         similarities[threshold] = {}
        #     for db_name, db_tensor in self.databases_loaded.items():
        #         temp = self.calculate_similarity_in_batches(image_hash, db_tensor,  similarity_thresholds, 2048)
        #         for threshold, value in temp.items():
        #             if len(value) > 0:
        #                 similarities[threshold][db_name] = value
        #     images[key] = similarities
        time2 = time.time()
        print(f"Time taken for Similarity: {time2-time1} seconds")

        return similarities.astype(np.float64)
        

    def set_database(self, database):
        self.databases = database
    
    def find_optimal_threshold(self, images: dict, cache_path=None):
        return[self.get_similar_images(images, cache_path)]
    
    def calculate_similarity_in_batches(self, new_features, stored_features, similarity_thresholds, batch_size=100):
        batch_similarities = []
        for i in range(0, len(stored_features), batch_size):
            batch = stored_features[i:i + batch_size]
            batch_tensor = torch.stack(batch)  # Create a batch tensor
            batch_similarity = F.cosine_similarity(new_features.unsqueeze(0), batch_tensor, dim=-1)
            batch_similarities.append(batch_similarity.cpu().numpy())  # Append batch result

        # Concatenate all batch results into a single NumPy array
        all_similarities = np.concatenate(batch_similarities)
        sim_dict = {}
        for threshold in similarity_thresholds:
            sim_dict[threshold] = np.where(all_similarities > threshold)[0]

        return sim_dict

    def database_generation(self, images_path, database_path):
        """Generate a CLIP embedding database for a source image folder."""
        self.load_ci()

        # Check if all files have same file extension.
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
        """Generate a cache of embeddings for one distorted dataset folder."""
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
