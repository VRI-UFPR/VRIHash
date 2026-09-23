"""pHash adapter for the project's generic hash interface."""

from .Perception_Hasher import Perception_Hasher
from perception.hashers import PHash


class Phash(Perception_Hasher):
    """Perceptual hash built with the perception library's pHash implementation."""

    def __init__(self):
        super().__init__(PHash(), "Phash")
