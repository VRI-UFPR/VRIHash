"""VRIHash+: VRIHash with background-learned post-processing and query crops.

Pipeline (all training-free; only statistics of unlabeled background images are estimated):
  1. Frozen DINOv3 ViT-S/16 at 512x512; descriptor = L2([CLS ; GeM_p3(patch tokens)]), as in VRIHash.
  2. PCA whitening learned on background images (Caron et al., DINO copy detection).
  3. Negative embedding subtraction (Yokoo, ISC21): x <- L2(x - beta * mean of its k nearest
     background descriptors), k=10, beta=0.35. Applied to references and queries alike.
  4. Optional binarization: sign of the first `bits` whitened components (Hamming-comparable hash).
  Query side only:
  5. Score normalization: s(q, r) - kth_background_similarity(q), k=10.
  6. Query crops: max over the full query and its four quadrants and center crop, with crop
     similarities lowered by a margin (0.15).

`fit(background_images, path)` estimates and saves the statistics once; later instances load them.
`image_to_features(image)` returns the stored hash (steps 1-4); `query(image)` returns the hash,
the crop hashes and the score-normalization offset used by `match`.
"""

import os

import numpy as np
import torch

from .DinoV3 import DinoV3

DEFAULT_STATS = os.path.join("cache", "vrihash_plus_stats.npz")


class VRIHashPlus(DinoV3):
    NES_K, NES_BETA = 10, 0.35
    NORM_K = 10
    CROP_MARGIN = 0.15

    def __init__(self, stats_path=DEFAULT_STATS, bits=None, cache_name="VRIHashPlus", **kwargs):
        super().__init__(cache_name=cache_name, **kwargs)
        self.stats_path = stats_path
        self.bits = bits
        self.stats = None

    # ------------------------------------------------------------------ statistics
    def _base(self, image):
        return super().image_to_features(image).float().cpu()       # (1, 2D), L2-normalized

    def fit(self, background_images, path=None):
        """Estimate whitening and the negative set from unlabeled background images (PIL)."""
        self.load_ci()
        self.fit_features(torch.cat([self._base(im) for im in background_images]), path)

    def fit_features(self, base_descriptors, path=None):
        """Same as fit(), from precomputed (N, 2D) VRIHash base descriptors."""
        bg = self._l2(base_descriptors.double())
        mu = bg.mean(0, keepdim=True)
        eig, vec = torch.linalg.eigh(torch.cov((bg - mu).T))
        order = torch.argsort(eig, descending=True)
        proj = vec[:, order] / eig[order].clamp_min(1e-9).sqrt()
        white = self._l2((bg - mu) @ proj).float()
        np.savez(path or self.stats_path, mu=mu.float().numpy(), proj=proj.float().numpy(),
                 background=white.numpy().astype(np.float16))
        self.stats = None

    def _load_stats(self):
        if self.stats is None:
            if not os.path.exists(self.stats_path):
                raise FileNotFoundError(f"{self.stats_path} not found; call fit() on background images first.")
            with np.load(self.stats_path) as d:
                device = self.device or "cpu"
                self.stats = {k: torch.from_numpy(d[k].astype(np.float32)).to(device) for k in d.files}
        return self.stats

    @staticmethod
    def _l2(x):
        return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    # ------------------------------------------------------------------ hashing
    def _background(self):
        """Whitened background, truncated to the hash dimension (as in the evaluated configuration)."""
        s = self._load_stats()
        dim = self.bits or s["proj"].shape[1]
        return self._l2(s["background"][:, :dim])

    def _post(self, base):
        s = self._load_stats()
        dim = self.bits or s["proj"].shape[1]
        x = self._l2((self._l2(base.to(s["mu"].device)) - s["mu"]) @ s["proj"][:, :dim])
        background = self._background()
        neighbours = torch.topk(x @ background.T, self.NES_K, dim=1).indices
        x = self._l2(x - self.NES_BETA * background[neighbours].mean(1))
        if self.bits:
            x = torch.sign(x) / np.sqrt(self.bits)
        return x

    def image_to_features(self, image):
        return self._post(self._base(image))

    def query(self, image):
        """Hash, crop hashes, and score-normalization offset of a query image."""
        h = self.image_to_features(image)
        w, ht = image.size
        boxes = [(0, 0, w // 2, ht // 2), (w // 2, 0, w, ht // 2), (0, ht // 2, w // 2, ht),
                 (w // 2, ht // 2, w, ht), (w // 4, ht // 4, 3 * w // 4, 3 * ht // 4)]
        crops = torch.cat([self.image_to_features(image.crop(b)) for b in boxes])
        background = self._background()
        if self.bits:
            background = torch.sign(background) / np.sqrt(self.bits)
        offset = torch.topk(h @ background.T, self.NORM_K, dim=1).values[:, -1]
        return h, crops, offset

    def match(self, query, references):
        """Normalized similarity of one query (output of `query`) to an (N, d) reference matrix."""
        h, crops, offset = query
        references = references.to(h.device)
        sims = (h @ references.T).squeeze(0)
        sims = torch.maximum(sims, (crops @ references.T).amax(0) - self.CROP_MARGIN)
        return sims - offset


class VRIHashFast(VRIHashPlus):
    """Default fast VRIHash: 320x320 input, fp16 inference (about 3.6x faster than 512/fp32)."""

    INPUT_SIZE = 320
    DTYPE = torch.float16

    def __init__(self, stats_path=os.path.join("cache", "vrihash_fast_stats.npz"), cache_name="VRIHashFast", **kwargs):
        super().__init__(stats_path=stats_path, cache_name=cache_name, **kwargs)


class VRIHashFastBase(DinoV3):
    """Raw CLS+GeM descriptor of VRIHashFast (no background post-processing), for run_benchmark,
    whose stored hashes are post-processed offline by scripts/eval_vrihash_fast.py."""

    INPUT_SIZE = 320
    DTYPE = torch.float16

    def __init__(self, cache_name="VRIHashFastBase", **kwargs):
        super().__init__(cache_name=cache_name, **kwargs)


class VRIHashFastBasePlus(VRIHashFastBase):
    """VRIHashFastBase on the DINOv3 ViT-S+/16 backbone (29M parameters), for the S vs. S+ comparison."""

    DEFAULT_MODEL_NAME = "facebook/dinov3-vits16plus-pretrain-lvd1689m"

    def __init__(self, cache_name="VRIHashFastBasePlus", **kwargs):
        super().__init__(cache_name=cache_name, **kwargs)
