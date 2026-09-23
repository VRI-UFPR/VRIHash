"""Base interface shared by every perceptual hashing implementation.

Each concrete hash method must provide a way to create a reference database and
compute similarity scores against that database. This keeps the experiment layer
agnostic to the specific embedding model or hashing algorithm being used.
"""

from abc import ABC, abstractmethod


class HashMethod(ABC):
    """Common contract for all perceptual hash strategies in the project."""

    @abstractmethod
    def get_similar_images(self, databases: list) -> list:
        """Return similarities between query images and the configured database."""
        pass

    @abstractmethod
    def database_generation(self, images_path: str):
        """Build the reference hash database for all images in a folder."""
        pass

