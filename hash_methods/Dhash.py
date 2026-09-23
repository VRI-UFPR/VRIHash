"""dHash adapter for the project's generic hash interface."""

from .Perception_Hasher import Perception_Hasher
from perception.hashers import DHash


class Dhash(Perception_Hasher):
    """Perceptual hash built with the perception library's dHash implementation."""

    def __init__(self):
        super().__init__(DHash(), "Dhash")
