"""PDQ hash adapter for the project's generic hash interface."""

from .Perception_Hasher import Perception_Hasher
from perception.hashers import PDQHash


class PDQhash(Perception_Hasher):
    """Perceptual hash built with the perception library's PDQHash implementation."""

    def __init__(self):
        super().__init__(PDQHash(), "PDQhash")