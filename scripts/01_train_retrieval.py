"""
Step 1: Train & Evaluate Stage 1 Coarse Geo-Retrieval (Transfer Learning).

What this script demonstrates clearly:
  1. ZERO-SHOT BASELINE: Evaluates the pretrained vision model (DINOv2-Small or
     ResNet-50) *before* any fine-tuning on UAV-Satellite pairs.
  2. TRANSFER LEARNING (PHASE 1 — Frozen Backbone): Trains only the projection
     head for a few epochs so random head weights align with pretrained features.
  3. TRANSFER LEARNING (PHASE 2 — Fine-Tuning): Unfreezes the top N blocks of
     the pretrained backbone with a low learning rate and trains with Symmetric
     InfoNCE (Contrastive) Loss + random 0..360 deg UAV rotations.
  4. Saves `runs/retrieval/best.pt` and `runs/retrieval/history.json` comparing
     Zero-Shot vs. Transfer-Learned Recall@1, Recall@5, and Recall@10!
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.map_tiler import RegionMap, UAVSample, load_region, load_uav_rgb, split_sequence_samples
from src.retrieval_model import (
    CrossViewRetriever,
    SatelliteTileIndex,
    build_eval_transform,
    build_train_uav_transform,
    symmetric_infonce_loss,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class CrossViewPairDataset(Dataset):
    """Yields (uav_tensor, positive_satellite_tile_tensor) pairs for contrastive training."""

    def __init__(
        self,
        samples: List[UAVSample],
        region_maps: Dict[str, RegionMap],
        uav_tf,
        sat_tf,
    ) -> None:
        self.samples = samples
        self.region_maps = region_maps
        self.uav_tf = uav_tf
        self.sat_tf = sat_tf

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        s = self.samples[idx]
        uav_rgb = load_uav_rgb(s.image_path, max_side=640)
        sat_rgb = self.region_maps[s.region_id].get_tile_image(s.positive_tile_id)
        return self.uav_tf(uav_rgb), self.sat_tf(sat_rgb)


@torch.no_grad()
def evaluate_retrieval(
    model: CrossViewRetriever,
    samples: List[UAVSample],
    region_maps: Dict[str, RegionMap],
    eval_tf,
    device: torch.device,
    multi_angle: bool = True,
) -> Dict[str, float]:
    """Compute Recall@1, Recall@5, Recall@10 and coarse median meter error (no prior)."""
    model.eval()
    indexes = {
        rid: SatelliteTileIndex.build_from_region(rmap, model, eval_tf, device)
        for rid, rmap in region_maps.items()
    }

    r1 = r5 = r10 = 0
    errors_m: List[float] = []
    for s in samples:
        uav_rgb = load_uav_rgb(s.image_path, max_side=640)
        q_emb = model.encode_numpy(uav_rgb, eval_tf, device, multi_angle=multi_angle)
        hits = indexes[s.region_id].retrieve(q_emb, top_k=10)
        hit_ids = [h[0] for h in hits]

        if s.positive_tile_id in hit_ids[:1]:
            r1 += 1
        if s.positive_tile_id in hit_ids[:5]:
            r5 += 1
        if s.positive_tile_id in hit_ids[:10]:
            r10 += 1

        top1_tile = region_maps[s.region_id].tile_by_id[hit_ids[0]]
        err_m = float(np.hypot(top1_tile.center_x_m - s.x_m, top1_tile.center_y_m - s.y_m))
        errors_m.append(err_m)

    n = max(1, len(samples))
    return {
        "recall@1": r1 / n,
        "recall@5": r5 / n,
        "recall@10": r10 / n,
        "coarse_median_err_m": float(np.median(errors_m)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 1 Transfer-Learned Cross-View Retriever.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--dataset-root", type=str, default=None, help="Override data.dataset_root")
    parser.add_argument("--regions", nargs="+", default=None, help="Override data.regions")
    parser.add_argument("--backbone", type=str, default=None, help="e.g. vit_small_patch14_dinov2.lvd142m or resnet50")
    parser.add_argument("--freeze-epochs", type=int, default=None)
    parser.add_argument("--finetune-epochs", type=int, default=None)
    parser.add_argument("--out-dir", type=str, default="runs/retrieval")
    args = parser.parse_args()

    with open(ROOT / args.config, "r") as f:
        cfg = yaml.safe_load(f)

    seed_everything(cfg["project"]["seed"])
    dataset_root = Path(args.dataset_root or cfg["data"]["dataset_root"])
    if not dataset_root.is_absolute():
        dataset_root = ROOT / dataset_root
    regions = args.regions or cfg["data"]["regions"]
    backbone = args.backbone or cfg["retrieval"]["backbone"]
    freeze_epochs = args.freeze_epochs if args.freeze_epochs is not None else cfg["retrieval"]["freeze_epochs"]
    finetune_epochs = args.finetune_epochs if args.finetune_epochs is not None else cfg["retrieval"]["finetune_epochs"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device} | Backbone: {backbone} | Regions: {regions}")

    region_maps: Dict[str, RegionMap] = {}
    train_samples: List[UAVSample] = []
    val_samples: List[UAVSample] = []
    for rid in regions:
        rmap, samples = load_region(
            dataset_root,
            rid,
            tile_size_px=cfg["data"]["tile_size_px"],
            tile_stride_px=cfg["data"]["tile_stride_px"],
            sat_max_side_px=cfg["data"].get("sat_max_side_px", 9000),
        )
        tr, va, _ = split_sequence_samples(
            samples,
            val_fraction=cfg["data"]["val_fraction"],
            test_fraction=cfg["data"]["test_fraction"],
        )
        region_maps[rid] = rmap
        train_samples.extend(tr)
        val_samples.extend(va)
        print(f"  Region {rid}: {len(rmap.tiles)} tiles | train={len(tr)}, val={len(va)}")

    img_size = cfg["data"]["uav_image_size"]
    eval_tf = build_eval_transform(img_size)
    uav_train_tf = build_train_uav_transform(img_size)

    model = CrossViewRetriever(
        backbone_name=backbone,
        embed_dim=cfg["retrieval"]["embed_dim"],
        pretrained=True,
        img_size=img_size,
    ).to(device)

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Baseline: Zero-Shot Pretrained Model (before any transfer learning)
    # ------------------------------------------------------------------
    zero_shot = evaluate_retrieval(
        model, val_samples, region_maps, eval_tf, device, multi_angle=cfg["retrieval"]["multi_angle_eval"]
    )
    print(
        f"[Zero-Shot] Val R@1={zero_shot['recall@1']:.3f} | "
        f"R@5={zero_shot['recall@5']:.3f} | "
        f"Coarse Median Err={zero_shot['coarse_median_err_m']:.1f} m"
    )

    train_ds = CrossViewPairDataset(train_samples, region_maps, uav_train_tf, eval_tf)
    batch_size = min(cfg["retrieval"]["batch_size"], max(4, len(train_ds)))
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(train_ds) >= batch_size,
        num_workers=4,
        pin_memory=(device.type == "cuda"),
    )

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    history = {"backbone": backbone, "zero_shot": zero_shot, "epochs": []}
    best_r5 = zero_shot["recall@5"]
    best_r1 = zero_shot["recall@1"]

    # Save zero-shot checkpoint first as fallback
    torch.save({"backbone": backbone, "embed_dim": cfg["retrieval"]["embed_dim"], "img_size": img_size, "state_dict": model.state_dict()}, out_dir / "best.pt")

    total_epochs = freeze_epochs + finetune_epochs
    optimizer = None

    for epoch in range(1, total_epochs + 1):
        if epoch == 1:
            phase = "phase1_frozen_head"
            model.freeze_backbone()
            optimizer = torch.optim.AdamW(
                model.proj.parameters(),
                lr=cfg["retrieval"]["lr_head"],
                weight_decay=cfg["retrieval"]["weight_decay"],
            )
        elif epoch == freeze_epochs + 1:
            phase = "phase2_finetune_top_blocks"
            model.unfreeze_last_blocks(cfg["retrieval"]["unfreeze_last_n_blocks"])
            backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(
                [
                    {"params": backbone_params, "lr": cfg["retrieval"]["lr_backbone"]},
                    {"params": model.proj.parameters(), "lr": cfg["retrieval"]["lr_head"] * 0.5},
                ],
                weight_decay=cfg["retrieval"]["weight_decay"],
            )
        else:
            phase = "phase1_frozen_head" if epoch <= freeze_epochs else "phase2_finetune_top_blocks"

        model.train()
        losses = []
        for uav_t, sat_t in train_loader:
            uav_t, sat_t = uav_t.to(device), sat_t.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                uav_emb = model(uav_t)
                sat_emb = model(sat_t)
                loss = symmetric_infonce_loss(uav_emb, sat_emb, temperature=cfg["retrieval"]["temperature"])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.item()))

        val_metrics = evaluate_retrieval(
            model, val_samples, region_maps, eval_tf, device, multi_angle=cfg["retrieval"]["multi_angle_eval"]
        )
        mean_loss = float(np.mean(losses)) if losses else 0.0
        rec = {"epoch": epoch, "phase": phase, "train_loss": mean_loss, **val_metrics}
        history["epochs"].append(rec)

        print(
            f"[Epoch {epoch:02d}/{total_epochs:02d} | {phase}] "
            f"loss={mean_loss:.4f} | R@1={val_metrics['recall@1']:.3f} | "
            f"R@5={val_metrics['recall@5']:.3f} | CoarseMed={val_metrics['coarse_median_err_m']:.1f} m"
        )

        if (val_metrics["recall@5"] > best_r5) or (
            val_metrics["recall@5"] == best_r5 and val_metrics["recall@1"] >= best_r1
        ):
            best_r5 = val_metrics["recall@5"]
            best_r1 = val_metrics["recall@1"]
            torch.save(
                {
                    "backbone": backbone,
                    "embed_dim": cfg["retrieval"]["embed_dim"],
                    "img_size": img_size,
                    "state_dict": model.state_dict(),
                },
                out_dir / "best.pt",
            )

    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"[DONE] Saved best transfer-learned retriever to {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
