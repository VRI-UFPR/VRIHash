"""
attention_hash_core.py

Core, backbone-agnostic building blocks for an attention-driven perceptual hash
on top of an open_clip Vision Transformer.

Pipeline (see AttentionHash.image_to_hash for the orchestration):

    image
      -> patch tokens + per-layer CLS attention  (AttentionExtractor)
      -> attention rollout across layers          (attention_rollout)
      -> outlier-token suppression                (suppress_artifact_tokens)
      -> attention-weighted token pooling          (attention_weighted_pool)
      -> fixed random-hyperplane projection + sign (RandomProjectionHasher)
      -> packed bit hash (+ optional block sub-hashes for partial matches)

Everything here operates on a *single* open_clip CLIP model instance
(model.visual is an open_clip.transformer.VisionTransformer). No network
access or pretrained weights are required by this module itself -- it works
identically whether the model was loaded with pretrained="openai" or
pretrained=None (random init), which is what lets us validate the mechanics
in a sandboxed environment before pointing it at real weights.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# 1. Attention extraction
# --------------------------------------------------------------------------- #

class AttentionExtractor:
    """
    Context manager that monkey-patches every ResidualAttentionBlock in an
    open_clip VisionTransformer so that, for the duration of a single forward
    pass, we also capture:
        - the head-averaged attention matrix of every layer
        - the patch tokens after the final transformer block (pre/post ln_post
          depending on `tokens` return value from the model itself)

    Usage:
        with AttentionExtractor(clip_model.visual) as ex:
            clip_model.visual(pixel_values)   # return value not needed
        # ex.attn_maps: list[Tensor], length num_layers, each (B, 1+P, 1+P)
        # ex.cls_token: (B, D)  -- pre-projection CLS, same space as ex.tokens
        # ex.tokens:    (B, P, D) -- pre-projection patch tokens
    """

    def __init__(self, visual):
        self.visual = visual
        self._orig_attention_fns = []
        self.attn_maps: List[torch.Tensor] = []
        self.cls_token: Optional[torch.Tensor] = None   # (B, D) post-ln_post, PRE-projection
        self.tokens: Optional[torch.Tensor] = None       # (B, num_patches, D) post-ln_post, PRE-projection
        self._ln_post_handle = None

        # We read cls_token/tokens straight out of ln_post's output rather than
        # trusting visual.forward()'s returned `pooled`, because that pooled
        # value gets multiplied by visual.proj (CLIP's projection head) before
        # being returned -- a different, lower dimensionality than the patch
        # tokens. Grabbing both from the same ln_post call keeps them in the
        # same space so they can be blended in attention_weighted_pool.
        if getattr(visual, "pool_type", "tok") not in ("tok", "avg"):
            raise ValueError(
                f"AttentionExtractor expects pool_type in ('tok','avg'), got "
                f"{visual.pool_type!r}; attn_pool-based heads aren't supported."
            )
        if getattr(visual, "final_ln_after_pool", False):
            raise ValueError(
                "AttentionExtractor expects final_ln_after_pool=False so that "
                "ln_post is applied to the full CLS+patch sequence at once."
            )

    def _make_patch(self, block):
        store = self.attn_maps

        def patched_attention(q_x, k_x=None, v_x=None, attn_mask=None):
            k_x = k_x if k_x is not None else q_x
            v_x = v_x if v_x is not None else q_x
            am = attn_mask.to(q_x.dtype) if attn_mask is not None else None
            out, weights = block.attn(
                q_x, k_x, v_x,
                need_weights=True,
                average_attn_weights=True,   # average over heads -> (B, tgt_len, src_len)
                attn_mask=am,
            )
            store.append(weights.detach())
            return out

        return patched_attention

    def _ln_post_hook(self, module, inputs, output):
        # output: (B, 1 + num_patches, D), CLS at index 0.
        self.cls_token = output[:, 0].detach()
        self.tokens = output[:, 1:].detach()

    def __enter__(self):
        self.attn_maps.clear()
        self.cls_token = None
        self.tokens = None

        self._ln_post_handle = self.visual.ln_post.register_forward_hook(self._ln_post_hook)

        self._orig_attention_fns.clear()
        for block in self.visual.transformer.resblocks:
            self._orig_attention_fns.append(block.attention)
            block.attention = self._make_patch(block)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for block, orig_fn in zip(self.visual.transformer.resblocks, self._orig_attention_fns):
            block.attention = orig_fn
        if self._ln_post_handle is not None:
            self._ln_post_handle.remove()
            self._ln_post_handle = None
        return False


# --------------------------------------------------------------------------- #
# 2. Attention rollout (Abnar & Zuidema, 2020) with residual correction
# --------------------------------------------------------------------------- #

def attention_rollout(attn_maps: List[torch.Tensor], discard_ratio: float = 0.0) -> torch.Tensor:
    """
    Combine per-layer attention matrices into a single CLS -> patch relevance
    map that accounts for the residual stream (identity shortcut) at every
    layer, instead of relying on the last layer's attention alone.

    attn_maps: list of (B, N, N) tensors, one per transformer layer,
               N = 1 (CLS) + num_patches.
    discard_ratio: fraction of lowest attention entries to zero out per layer
                   before renormalizing, which suppresses diffuse/noisy
                   attention (helps once artifact tokens are already handled,
                   see suppress_artifact_tokens).

    Returns: (B, num_patches) tensor of CLS relevance per patch, rows sum to 1.
    """
    B, N, _ = attn_maps[0].shape
    device = attn_maps[0].device
    result = torch.eye(N, device=device).unsqueeze(0).expand(B, N, N).clone()

    for A in attn_maps:
        if discard_ratio > 0:
            A = A.clone()
            flat = A.view(B, -1)
            k = int(flat.shape[1] * discard_ratio)
            if k > 0:
                thresh = flat.kthvalue(k, dim=1, keepdim=True).values
                A = torch.where(A < thresh.unsqueeze(-1), torch.zeros_like(A), A)

        # Add identity for the residual connection, then renormalize rows.
        A_res = A + torch.eye(N, device=device).unsqueeze(0)
        A_res = A_res / A_res.sum(dim=-1, keepdim=True)
        result = torch.bmm(A_res, result)

    cls_relevance = result[:, 0, 1:]  # CLS row, drop self-attention to CLS itself
    cls_relevance = cls_relevance / cls_relevance.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return cls_relevance


# --------------------------------------------------------------------------- #
# 3. Artifact / register-token suppression
# --------------------------------------------------------------------------- #

def suppress_artifact_tokens(
    tokens: torch.Tensor,
    attn_maps: List[torch.Tensor],
    z_thresh: float = 3.0,
) -> List[torch.Tensor]:
    """
    ViTs (CLIP included) commonly develop a handful of high-norm "artifact"
    patch tokens that act as attention sinks and distort both the rollout map
    and any pooled feature that relies on it. This is a training-free
    mitigation: find patch tokens whose L2 norm is a strong outlier relative
    to the rest of the sequence, and zero out *incoming* attention to them
    (i.e. the columns other tokens/CLS route mass to) in every layer, so they
    stop hijacking attention mass without needing retraining or register
    tokens.

    tokens: (B, num_patches, D) final-layer patch tokens (CLS excluded).
    attn_maps: list of (B, N, N) attention matrices (N = 1 + num_patches),
               modified copies are returned; inputs are left untouched.
    z_thresh: robust z-score above which a token's norm is treated as an
              outlier (median/MAD based, so a couple of outliers don't skew
              the threshold the way mean/std would).

    Returns: new list of attention maps with outlier columns suppressed.
    """
    B, P, D = tokens.shape
    norms = tokens.norm(dim=-1)  # (B, P)
    median = norms.median(dim=-1, keepdim=True).values
    mad = (norms - median).abs().median(dim=-1, keepdim=True).values.clamp_min(1e-6)
    robust_z = (norms - median) / (1.4826 * mad)
    outlier_mask = robust_z > z_thresh  # (B, P), True where token is an artifact

    cleaned = []
    for A in attn_maps:
        A = A.clone()
        # Columns 1..P correspond to patch tokens; zero out mass sent to outliers.
        col_mask = outlier_mask.unsqueeze(1)  # (B, 1, P)
        A[:, :, 1:][col_mask.expand(-1, A.shape[1], -1)] = 0.0
        A = A / A.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        cleaned.append(A)
    return cleaned


# --------------------------------------------------------------------------- #
# 4. Attention-weighted pooling
# --------------------------------------------------------------------------- #

def attention_weighted_pool(
    tokens: torch.Tensor,
    relevance: torch.Tensor,
    cls_embedding: Optional[torch.Tensor] = None,
    cls_weight: float = 0.5,
) -> torch.Tensor:
    """
    tokens:     (B, num_patches, D)
    relevance:  (B, num_patches) rollout weights, rows sum to 1
    cls_embedding: optional (B, D) pooled CLS feature to blend in, giving a
                   feature that carries both "what the model globally thinks
                   this image is" (CLS) and "where the salient content is"
                   (attention-weighted patches).

    Returns: (B, D) pooled feature, L2-normalized.
    """
    pooled = torch.bmm(relevance.unsqueeze(1), tokens).squeeze(1)  # (B, D)
    if cls_embedding is not None:
        pooled = (1 - cls_weight) * F.normalize(pooled, dim=-1) + cls_weight * F.normalize(cls_embedding, dim=-1)
    return F.normalize(pooled, dim=-1)


def blockwise_attention_pool(
    tokens: torch.Tensor,
    relevance: torch.Tensor,
    grid_size: int,
    n_blocks_per_side: int = 2,
) -> torch.Tensor:
    """
    Split the patch grid into an n_blocks_per_side x n_blocks_per_side layout
    of spatial regions and attention-pool each region independently. This
    gives sub-hashes that remain matchable under cropping/occlusion even when
    the *global* hash no longer matches (a known weakness of single-vector
    ViT-embedding hashes).

    tokens:    (B, num_patches, D), num_patches == grid_size * grid_size
    relevance: (B, num_patches)
    grid_size: number of patches per side (e.g. 7 for a 14x14->7x7 grid, or
               the raw ViT patch grid side, e.g. 14 for ViT-B/32 @ 224px... )

    Returns: (B, n_blocks_per_side * n_blocks_per_side, D) block features,
             each L2-normalized.
    """
    B, P, D = tokens.shape
    assert grid_size * grid_size == P, f"grid_size^2={grid_size**2} != num_patches={P}"

    tok_grid = tokens.view(B, grid_size, grid_size, D)
    rel_grid = relevance.view(B, grid_size, grid_size, 1)

    block_size = grid_size // n_blocks_per_side
    block_feats = []
    for i in range(n_blocks_per_side):
        for j in range(n_blocks_per_side):
            r0, r1 = i * block_size, (i + 1) * block_size
            c0, c1 = j * block_size, (j + 1) * block_size
            sub_tok = tok_grid[:, r0:r1, c0:c1, :].reshape(B, -1, D)
            sub_rel = rel_grid[:, r0:r1, c0:c1, :].reshape(B, -1, 1)
            sub_rel = sub_rel / sub_rel.sum(dim=1, keepdim=True).clamp_min(1e-8)
            feat = (sub_tok * sub_rel).sum(dim=1)
            block_feats.append(F.normalize(feat, dim=-1))
    return torch.stack(block_feats, dim=1)  # (B, n_blocks^2, D)


# --------------------------------------------------------------------------- #
# 5. Binarization: fixed random-hyperplane projection (SimHash-style LSH)
# --------------------------------------------------------------------------- #

class RandomProjectionHasher:
    """
    Deterministic, training-free binarization: project the (L2-normalized)
    feature onto `n_bits` random hyperplanes and take the sign. This is a
    standard SimHash / random-projection LSH construction: for unit vectors,
    P[sign(u.x) != sign(u.y)] = angle(x,y) / pi, so Hamming distance between
    the resulting bit-strings is a direct, calibration-free estimator of
    angular (cosine) distance between the underlying features -- no
    reference dataset or threshold-fitting step is needed, unlike median
    thresholding.

    The projection matrix is seeded so the SAME hash function is reproducible
    across processes/machines as long as (dim, n_bits, seed) match.
    """

    def __init__(self, dim: int, n_bits: int = 256, seed: int = 1234, device="cpu"):
        g = torch.Generator(device=device).manual_seed(seed)
        self.plane = torch.randn(dim, n_bits, generator=g, device=device)
        self.plane = F.normalize(self.plane, dim=0)
        self.n_bits = n_bits

    def hash(self, feature: torch.Tensor) -> torch.Tensor:
        """feature: (B, dim) L2-normalized -> (B, n_bits) bool tensor."""
        proj = feature @ self.plane.to(feature.device)
        return proj > 0

    @staticmethod
    def pack_bits(bits: torch.Tensor) -> bytes:
        """(n_bits,) bool tensor -> packed bytes, for compact storage/DB keys."""
        assert bits.dim() == 1
        arr = bits.to(torch.uint8).cpu().numpy()
        return __import__("numpy").packbits(arr).tobytes()

    @staticmethod
    def unpack_bits(data: bytes, n_bits: int) -> torch.Tensor:
        arr = __import__("numpy").unpackbits(
            __import__("numpy").frombuffer(data, dtype="uint8")
        )[:n_bits]
        return torch.from_numpy(arr.copy()).bool()


def hamming_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a, b: (..., n_bits) bool tensors -> integer Hamming distance."""
    return (a != b).sum(dim=-1)


def normalized_hamming_similarity(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """1.0 = identical bit strings, 0.0 = maximally different."""
    n_bits = a.shape[-1]
    return 1.0 - hamming_distance(a, b).float() / n_bits
