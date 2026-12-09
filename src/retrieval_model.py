"""
Stage 1: Coarse Geo-Retrieval Model (Pretrained Backbone + Transfer Learning).

How Transfer Learning works here:
  1. We start from a strong pretrained vision backbone (DINOv2-Small by default,
     or ResNet-50) that already understands roads, buildings, vegetation, and edges.
  2. We attach a lightweight L2-normalized projection head producing a 256-dim
     "visual fingerprint" (embedding) for both UAV images and satellite tiles.
  3. Phase 1 (Head Warmup): Freeze the entire pretrained backbone so random head
     gradients don't destroy pretrained weights.
  4. Phase 2 (Fine-Tuning): Unfreeze the top N blocks of the backbone with a small
     learning rate (5e-5) and train with Symmetric InfoNCE (Contrastive) Loss on
     (UAV image, matching satellite tile) pairs with random 0-360 deg rotations.
     This teaches the encoder to become heading-invariant and bridge the
     satellite-to-UAV domain gap — while generalizing to unseen maps!
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_eval_transform(img_size: int = 224) -> transforms.Compose:
    """Deterministic preprocessing for validation/inference."""
    return transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_train_uav_transform(img_size: int = 224) -> transforms.Compose:
    """
    Training transform for UAV images:
      - RandomRotation(180): teaches heading-invariance across full 0..360 deg!
      - ColorJitter: bridges lighting/season/camera differences vs. satellite.
      - No horizontal/vertical flips: flipping creates a mirrored map layout
        that does not exist in reality!
    """
    return transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((img_size, img_size)),
            transforms.RandomRotation(degrees=180, fill=0),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class CrossViewRetriever(nn.Module):
    """
    Siamese / shared-backbone cross-view embedding network for Stage 1 retrieval.

    Supports both Vision Transformers (DINOv2) and CNNs (ResNet-50) via `timm`.
    """

    def __init__(
        self,
        backbone_name: str = "vit_small_patch14_dinov2.lvd142m",
        embed_dim: int = 256,
        pretrained: bool = True,
        img_size: int = 224,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.embed_dim = embed_dim

        create_kwargs = dict(pretrained=pretrained, num_classes=0)
        # ViTs like DINOv2 accept img_size to interpolate positional embeddings cleanly
        if "vit" in backbone_name or "dinov2" in backbone_name:
            create_kwargs["img_size"] = img_size

        self.backbone = timm.create_model(backbone_name, **create_kwargs)
        feat_dim = self.backbone.num_features
        self.embed_dim = feat_dim

        # Residual adapter head initialized near zero:
        #   - At Epoch 0 (Zero-Shot), output == L2-normalized pretrained backbone features!
        #   - During Transfer Learning, the adapter smoothly shifts embeddings to bridge
        #     the UAV-to-Satellite domain gap without destroying generalization to unseen areas.
        self.proj = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, feat_dim),
            nn.GELU(),
            nn.Dropout(p=0.1),
            nn.Linear(feat_dim, feat_dim),
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def freeze_backbone(self) -> None:
        """Phase 1 of transfer learning: freeze all pretrained backbone weights."""
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_last_blocks(self, n_blocks: int = 3) -> None:
        """
        Phase 2 of transfer learning: unfreeze only the top `n_blocks` layers
        of the backbone so high-level semantics adapt to UAV-Satellite matching
        while preserving low-level pretrained edge/texture filters.
        """
        self.freeze_backbone()
        # Case 1: Vision Transformer (DINOv2 / ViT) has `.blocks` and `.norm`
        if hasattr(self.backbone, "blocks"):
            blocks = list(self.backbone.blocks)
            for blk in blocks[-n_blocks:]:
                for p in blk.parameters():
                    p.requires_grad = True
            if hasattr(self.backbone, "norm"):
                for p in self.backbone.norm.parameters():
                    p.requires_grad = True
            return

        # Case 2: ResNet-style CNN has layer1..layer4
        stages = [
            getattr(self.backbone, name)
            for name in ("layer1", "layer2", "layer3", "layer4")
            if hasattr(self.backbone, name)
        ]
        if stages:
            for stage in stages[-min(n_blocks, len(stages)) :]:
                for p in stage.parameters():
                    p.requires_grad = True
            return

        # Fallback: unfreeze everything
        for p in self.backbone.parameters():
            p.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return L2-normalized embedding vector of shape (B, embed_dim)."""
        feats = self.backbone(x)
        emb = feats + self.proj(feats)
        return F.normalize(emb, p=2, dim=-1)

    @torch.no_grad()
    def encode_numpy(
        self,
        img_rgb: np.ndarray,
        eval_tf: transforms.Compose,
        device: torch.device,
        multi_angle: bool = True,
    ) -> np.ndarray:
        """
        Encode a single RGB numpy image into an L2-normalized vector.

        When `multi_angle=True` (for heading-free UAV queries), we encode the
        image at 0, 90, 180, and 270 degrees and average the embeddings so the
        representation is robust to arbitrary unknown yaw!
        """
        self.eval()
        if not multi_angle:
            t = eval_tf(img_rgb).unsqueeze(0).to(device)
            emb = self.forward(t)[0].cpu().numpy()
            return emb

        rots = [
            img_rgb,
            cv2.rotate(img_rgb, cv2.ROTATE_90_CLOCKWISE),
            cv2.rotate(img_rgb, cv2.ROTATE_180),
            cv2.rotate(img_rgb, cv2.ROTATE_90_COUNTERCLOCKWISE),
        ]
        batch = torch.stack([eval_tf(r) for r in rots], dim=0).to(device)
        embs = self.forward(batch)  # (4, D)
        avg = F.normalize(embs.mean(dim=0, keepdim=True), p=2, dim=-1)[0]
        return avg.cpu().numpy()


def symmetric_infonce_loss(
    uav_emb: torch.Tensor,
    sat_emb: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    Symmetric InfoNCE (CLIP-style) Contrastive Loss.

    Given a batch of B matching (UAV_i, Satellite_i) pairs:
      - Compute the B x B cosine similarity matrix S = (uav_emb @ sat_emb.T) / tau.
      - The diagonal entries (i, i) are the true matching pairs (positives).
      - All off-diagonal entries (i, j != i) are non-matching tiles (in-batch negatives).
      - Cross-entropy pushes diagonal similarities up and off-diagonal similarities down,
        both UAV->Sat and Sat->UAV.
    """
    logits = (uav_emb @ sat_emb.T) / temperature
    labels = torch.arange(logits.size(0), device=logits.device)
    loss_u2s = F.cross_entropy(logits, labels)
    loss_s2u = F.cross_entropy(logits.T, labels)
    return 0.5 * (loss_u2s + loss_s2u)


class SatelliteTileIndex:
    """
    In-memory embedding database of all satellite tiles for fast Stage 1 retrieval,
    supporting optional Historical Spatial Prior re-ranking from the Kalman Filter.
    """

    def __init__(
        self,
        tile_ids: List[str],
        embeddings: np.ndarray,
        centers_utm: np.ndarray,
    ) -> None:
        self.tile_ids = tile_ids
        # Ensure L2-normalized float32 embeddings (N, D)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8
        self.embeddings = (embeddings / norms).astype(np.float32)
        self.centers_utm = centers_utm.astype(np.float64)  # (N, 2)

    @classmethod
    @torch.no_grad()
    def build_from_region(
        cls,
        region_map,
        model: CrossViewRetriever,
        eval_tf: transforms.Compose,
        device: torch.device,
        batch_size: int = 32,
    ) -> "SatelliteTileIndex":
        """Encode every tile in `region_map` using the retrieval model."""
        model.eval()
        tile_ids: List[str] = []
        centers: List[Tuple[float, float]] = []
        tensors: List[torch.Tensor] = []
        embs_list: List[np.ndarray] = []

        for t in region_map.tiles:
            tile_ids.append(t.tile_id)
            centers.append((t.center_x_m, t.center_y_m))
            tile_rgb = region_map.get_tile_image(t.tile_id)
            tensors.append(eval_tf(tile_rgb))

            if len(tensors) >= batch_size:
                batch = torch.stack(tensors, dim=0).to(device)
                embs_list.append(model(batch).cpu().numpy())
                tensors.clear()

        if tensors:
            batch = torch.stack(tensors, dim=0).to(device)
            embs_list.append(model(batch).cpu().numpy())

        embeddings = np.concatenate(embs_list, axis=0)
        return cls(
            tile_ids=tile_ids,
            embeddings=embeddings,
            centers_utm=np.array(centers, dtype=np.float64),
        )

    def retrieve(
        self,
        query_emb: np.ndarray,
        top_k: int = 5,
        prior_utm: Optional[Tuple[float, float]] = None,
        prior_sigma_m: float = 150.0,
        prior_weight: float = 0.35,
        bayesian_fusion: bool = True,
        visual_softmax_temp: float = 0.05,
        prior_uniform_floor: float = 0.02,
    ) -> List[Tuple[str, float, float]]:
        """
        Retrieve Top-K candidate satellite tiles.

        When `prior_utm` is provided (from our Historical Position Memory Kalman Filter):
          - If `bayesian_fusion=True` (default): applies Bayes' Rule directly to the
            neural network's tile probability distribution:
                P_NN(i | I_t)    = softmax(visual_sim_i / visual_softmax_temp)
                P_prior(i)       = (1 - eps) * exp(-d_i^2 / (2 * sigma^2)) + eps
                P_posterior(i)  ∝ P_NN(i | I_t) * P_prior(i)
            The small uniform floor `eps` preserves wide-area recovery if the UAV
            ever gets lost while strongly suppressing distant look-alike spikes.
          - Otherwise: uses additive score `visual_sim + prior_weight * gaussian`.

        Returns a list of `(tile_id, combined_score, visual_sim)` sorted descending.
        """
        q = query_emb.astype(np.float32)
        q = q / (np.linalg.norm(q) + 1e-8)
        visual_sims = self.embeddings @ q  # (N,)

        # Always compute true NN visual probability distribution via temperature-scaled softmax
        scaled = (visual_sims - float(np.max(visual_sims))) / max(1e-4, float(visual_softmax_temp))
        p_nn = np.exp(scaled)
        p_nn /= float(np.sum(p_nn)) + 1e-12

        if prior_utm is not None and (bayesian_fusion or prior_weight > 0.0):
            px, py = prior_utm
            dist_sq = (self.centers_utm[:, 0] - px) ** 2 + (self.centers_utm[:, 1] - py) ** 2
            spatial_gauss = np.exp(-dist_sq / (2.0 * max(1.0, prior_sigma_m) ** 2))

            if bayesian_fusion:
                eps = float(np.clip(prior_uniform_floor, 1e-5, 0.5))
                p_prior = (1.0 - eps) * spatial_gauss + eps
                posterior = p_nn * p_prior
                scores = posterior / (float(np.sum(posterior)) + 1e-12)
            else:
                scores = visual_sims + prior_weight * spatial_gauss
        else:
            scores = p_nn if bayesian_fusion else visual_sims

        k = min(top_k, len(self.tile_ids))
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        selected = [int(i) for i in top_idx]

        # Local-tile guarantee: when Kalman prior is active, ALWAYS include the
        # 3 physically closest satellite tiles to `prior_utm` so heavy blur or
        # low-texture forest/water can never knock the true tile out of Stage 2!
        if prior_utm is not None:
            px, py = prior_utm
            dist_sq = (self.centers_utm[:, 0] - px) ** 2 + (self.centers_utm[:, 1] - py) ** 2
            n_near = min(3, len(self.tile_ids))
            near_idx = np.argpartition(dist_sq, n_near - 1)[:n_near]
            near_idx = near_idx[np.argsort(dist_sq[near_idx])]
            for ni in near_idx:
                ni = int(ni)
                if ni not in selected:
                    selected.append(ni)

        return [
            (self.tile_ids[i], float(scores[i]), float(visual_sims[i]))
            for i in selected
        ]
