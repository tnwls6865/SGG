from typing import Optional, Tuple

import torch
from PIL import Image
from torchvision.transforms import functional as F

from ovsgtr_reprod.utils.box_ops import box_xyxy_to_cxcywh


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _resize_shape(image_size: Tuple[int, int], short_side: int, max_size: int) -> Tuple[int, int]:
    width, height = image_size
    min_side = min(width, height)
    max_side = max(width, height)
    target_short = short_side
    if max_side / min_side * target_short > max_size:
        target_short = int(round(max_size * min_side / max_side))

    if width < height:
        new_width = target_short
        new_height = int(target_short * height / width)
    else:
        new_height = target_short
        new_width = int(target_short * width / height)
    return new_height, new_width


class EvalTransform:
    """Resize and normalize an image/target pair in the same format used by DETR-style models."""

    def __init__(
        self,
        short_side: int = 800,
        max_size: int = 1333,
        mean: Tuple[float, float, float] = IMAGENET_MEAN,
        std: Tuple[float, float, float] = IMAGENET_STD,
    ) -> None:
        self.short_side = short_side
        self.max_size = max_size
        self.mean = mean
        self.std = std

    def __call__(self, image: Image.Image, target: Optional[dict]) -> Tuple[torch.Tensor, Optional[dict]]:
        original_width, original_height = image.size
        new_height, new_width = _resize_shape(image.size, self.short_side, self.max_size)
        image = F.resize(image, (new_height, new_width))

        if target is not None:
            target = target.copy()
            if "boxes" in target:
                scale = torch.tensor(
                    [
                        new_width / original_width,
                        new_height / original_height,
                        new_width / original_width,
                        new_height / original_height,
                    ],
                    dtype=torch.float32,
                )
                target["boxes"] = target["boxes"] * scale
            target["size"] = torch.tensor([new_height, new_width], dtype=torch.int64)

        image_tensor = F.to_tensor(image)
        image_tensor = F.normalize(image_tensor, mean=self.mean, std=self.std)

        if target is not None and "boxes" in target:
            norm = torch.tensor([new_width, new_height, new_width, new_height], dtype=torch.float32)
            target["boxes"] = box_xyxy_to_cxcywh(target["boxes"]) / norm

        return image_tensor, target


def build_eval_transform() -> EvalTransform:
    return EvalTransform()

