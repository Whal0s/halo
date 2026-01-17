from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import sys
from typing import Any

import torch
from torch.optim import SGD
from torch.utils.data import DataLoader
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

# Allow running either:
# - python -m src.train
# - python src/train.py
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.datasets.coco_detection import CocoDetectionForFasterRCNN, detection_collate_fn

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Halo CV - Train a pretrained Faster R-CNN on a COCO export")
    p.add_argument("--data-dir", type=Path, default=Path("data/roboflow"), help="Root data directory")
    p.add_argument(
        "--ann",
        type=Path,
        default=Path("train/_annotations.coco.json"),
        help="COCO annotation path relative to --data-dir",
    )
    p.add_argument(
        "--images",
        type=Path,
        default=Path("train"),
        help="Images directory relative to --data-dir",
    )
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight-decay", type=float, default=0.0005)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=0, help="Limit number of images for quick runs (0 = no limit)")
    p.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    p.add_argument("--print-freq", type=int, default=50)
    p.add_argument("--dry-run", action="store_true", help="Load model+data and run a single forward/backward step")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    data_dir: Path = args.data_dir
    ann_path: Path = data_dir / args.ann
    images_dir: Path = data_dir / args.images

    if not ann_path.exists():
        raise SystemExit(
            f"COCO annotations not found at: {ann_path}\n"
            f"Put your downloaded COCO JSON there, or pass --ann / --data-dir to match your layout."
        )

    if not images_dir.exists():
        raise SystemExit(
            f"Images directory not found at: {images_dir}\n"
            f"Put your images there, or pass --images / --data-dir to match your layout."
        )

    device: torch.device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    limit = None if args.limit == 0 else args.limit
    dataset = CocoDetectionForFasterRCNN(images_dir=images_dir, ann_path=ann_path, limit=limit)

    num_classes = len(dataset.mapping.label_to_name) + 1  # + background

    print("Dataset:")
    print(f"- images_dir:  {images_dir}")
    print(f"- annotations: {ann_path}")
    print(f"- num_images:  {len(dataset)}")
    print(f"- num_classes (incl background): {num_classes}")
    print(f"- device: {device}")
    print(f"- labels: {dataset.mapping.label_to_name}")

    # Help macOS python.org installs find a valid CA bundle for HTTPS downloads (torchvision pretrained weights).
    try:
        import certifi  # type: ignore

        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    except Exception:
        pass

    # Pretrained detector (COCO-pretrained weights) + replace head for our classes
    model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    model.to(device)

    data_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=detection_collate_fn,
    )

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = SGD(params, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    def _move_targets(ts: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for t in ts:
            out.append({k: (v.to(device) if torch.is_tensor(v) else v) for k, v in t.items()})
        return out

    print("\nTraining starting...")
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        it = 0

        for images, targets in data_loader:
            images = [img.to(device) for img in images]
            targets = _move_targets(targets)

            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            loss_val = float(loss.detach().cpu().item())
            epoch_loss += loss_val
            it += 1

            if it % args.print_freq == 0:
                loss_items = {k: float(v.detach().cpu().item()) for k, v in loss_dict.items()}
                print(f"[epoch {epoch+1}/{args.epochs} iter {it}] loss={loss_val:.4f} parts={loss_items}")

            if args.dry_run:
                print("Dry run complete (1 iteration).")
                break

        avg = epoch_loss / max(it, 1)
        print(f"[epoch {epoch+1}/{args.epochs}] avg_loss={avg:.4f} ({dt.datetime.now().isoformat(timespec='seconds')})")

        ckpt_path = args.output_dir / f"fasterrcnn_epoch{epoch+1}.pth"
        torch.save(
            {
                "epoch": epoch + 1,
                "created_at": dt.datetime.now().isoformat(),
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "num_classes": num_classes,
                "label_to_name": dataset.mapping.label_to_name,
                "args": vars(args),
            },
            ckpt_path,
        )
        print(f"Saved checkpoint: {ckpt_path}")

        if args.dry_run:
            break

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


