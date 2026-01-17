from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
from PIL import Image
from pycocotools.coco import COCO
from torch import Tensor
from torchvision.transforms import functional as TF


@dataclass(frozen=True)
class CocoCategoryMapping:
    """Maps COCO category ids -> contiguous labels suitable for torchvision detectors.

    torchvision detection models expect:
    - label 0 is background (not used in targets)
    - foreground labels are 1..num_classes-1
    """

    category_id_to_label: dict[int, int]
    label_to_name: dict[int, str]


def build_category_mapping(coco: COCO) -> CocoCategoryMapping:
    cat_ids = sorted(coco.getCatIds())
    # Make labels contiguous starting at 1 (0 is background)
    category_id_to_label = {cat_id: i + 1 for i, cat_id in enumerate(cat_ids)}
    cats = coco.loadCats(cat_ids)
    label_to_name = {category_id_to_label[c["id"]]: c.get("name", str(c["id"])) for c in cats}
    return CocoCategoryMapping(category_id_to_label=category_id_to_label, label_to_name=label_to_name)


class CocoDetectionForFasterRCNN(torch.utils.data.Dataset[tuple[Tensor, dict[str, Any]]]):
    """COCO detection dataset that returns (image_tensor, target_dict) for torchvision detectors."""

    def __init__(
        self,
        images_dir: Path,
        ann_path: Path,
        transforms: Callable[[Image.Image, dict[str, Any]], tuple[Tensor, dict[str, Any]]] | None = None,
        *,
        limit: int | None = None,
    ) -> None:
        self.images_dir = images_dir
        self.coco = COCO(str(ann_path))
        self.mapping = build_category_mapping(self.coco)
        self.transforms = transforms

        img_ids = sorted(self.coco.getImgIds())
        if limit is not None:
            img_ids = img_ids[:limit]
        self.img_ids = img_ids

    def __len__(self) -> int:
        return len(self.img_ids)

    def __getitem__(self, idx: int) -> tuple[Tensor, dict[str, Any]]:
        image_id = self.img_ids[idx]
        img_info = self.coco.loadImgs([image_id])[0]
        file_name = img_info["file_name"]
        img_path = self.images_dir / file_name

        img = Image.open(img_path).convert("RGB")

        ann_ids = self.coco.getAnnIds(imgIds=[image_id], iscrowd=None)
        anns = self.coco.loadAnns(ann_ids)

        boxes: list[list[float]] = []
        labels: list[int] = []
        areas: list[float] = []
        iscrowd: list[int] = []

        for a in anns:
            # COCO bbox is [x, y, width, height]
            x, y, w, h = a.get("bbox", [0, 0, 0, 0])
            if w <= 1 or h <= 1:
                continue
            x1, y1, x2, y2 = float(x), float(y), float(x + w), float(y + h)
            if x2 <= x1 or y2 <= y1:
                continue

            cat_id = int(a["category_id"])
            if cat_id not in self.mapping.category_id_to_label:
                continue

            boxes.append([x1, y1, x2, y2])
            labels.append(self.mapping.category_id_to_label[cat_id])
            areas.append(float(w * h))
            iscrowd.append(int(a.get("iscrowd", 0)))

        target: dict[str, Any] = {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([image_id], dtype=torch.int64),
            "area": torch.tensor(areas, dtype=torch.float32),
            "iscrowd": torch.tensor(iscrowd, dtype=torch.int64),
        }

        if self.transforms is not None:
            img_t, target = self.transforms(img, target)
        else:
            # Default: convert to tensor in [0,1]
            img_t = TF.to_tensor(img)

        return img_t, target


def detection_collate_fn(batch: list[tuple[Tensor, dict[str, Any]]]) -> tuple[list[Tensor], list[dict[str, Any]]]:
    images, targets = zip(*batch)
    return list(images), list(targets)


