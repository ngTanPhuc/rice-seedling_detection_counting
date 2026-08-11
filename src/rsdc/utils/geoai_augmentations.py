"""
Heavy augmentation transforms for the GeoAI (Mask R-CNN / Faster R-CNN) pipeline.

The ``geoai`` library's built-in ``get_transform(train=True)`` applies only two
augmentations — ``RandomHorizontalFlip(0.5)`` and ``RandomVerticalFlip(0.5)``.
This module provides YOLO-level augmentation diversity (scale, shear, HSV
jitter, more aggressive flips) so that Mask R-CNN and Faster R-CNN can be
trained with the same augmentation richness as the YOLO26m pipeline.

Key design decisions
--------------------
* Uses **Albumentations** rather than torchvision.transforms because standard
  torchvision transforms do *not* simultaneously transform bounding boxes and
  instance masks.  Albumentations' ``bbox_params`` and built-in mask support
  handle this automatically.
* Wrapped in an adapter class (``AlbumentationsForDetection``) so it matches
  the call signature expected by ``geoai``'s ``ObjectDetectionDataset``:
  ``(image_tensor: Tensor[C,H,W], target: Dict) -> (Tensor, Dict)``.
* Mosaic and MixUp are **not** included.  These are *batch-level* augmentations
  that blend multiple images, and the geoai training loop applies transforms
  *per-sample* inside ``Dataset.__getitem__`` (before batching / collation).
  Emulating them would require replacing the collate function, which is a much
  larger change and breaks the ``train_MaskRCNN_model`` abstraction.  The
  geometric + colour augmentations below already raise the augmentation count
  from 2 to 6, matching or exceeding YOLO's effective per-image augmentation set.
"""

from typing import Dict

import albumentations as A
import numpy as np
from scripts.prepare_geoai_dataset import TILE_SIZE
import torch


class AlbumentationsForDetection:
    """Adapter that lets Albumentations transforms work with geoai's detection dataset.

    geoai's ``ObjectDetectionDataset`` expects every transform to be a callable
    with the signature ``(image, target) -> (image, target)`` where:

    * ``image``  — ``torch.Tensor`` of shape ``[C, H, W]``, float, values in
      ``[0, 1]`` (already normalised by the dataset ``__getitem__``).
    * ``target`` — dict with keys ``boxes`` ``[N,4]``, ``labels`` ``[N]``,
      ``masks`` ``[N,H,W]``, ``area`` ``[N]``, ``iscrowd`` ``[N]``,
      ``image_id`` ``[1]``.

    Albumentations, by contrast, operates on:
    * ``image`` — numpy array ``HWC`` ``uint8``.
    * ``bboxes`` — list of ``[x_min, y_min, x_max, y_max]`` (pascal_voc).
    * ``masks`` — list of numpy ``[H, W]`` arrays.
    * Extra per-bbox metadata (labels, area, iscrowd) passed as parallel
      lists via ``label_fields`` in ``bbox_params``.

    This class performs both the forward and reverse conversions, so the rest
    of the geoai pipeline is none the wiser.
    """

    def __init__(self, transform: A.Compose):
        self.transform = transform

    def __call__(self, image: torch.Tensor, target: Dict) -> tuple:
        # Convert image: torch [C,H,W] float[0,1] -> numpy HWC uint8
        img_np = (image.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

        # Handle empty targets (no objects)
        boxes = target.get("boxes")
        if boxes is None or len(boxes) == 0:
            # No objects: Albumentations can still apply colour/geometric
            # transforms to the image alone, but bbox/mask fields are moot.
            transformed = self.transform(image=img_np)
            img_t = torch.from_numpy(transformed["image"]).permute(2, 0, 1).float() / 255.0
            new_target = dict(target)
            new_target["boxes"] = torch.zeros((0, 4), dtype=torch.float32)
            if "masks" in new_target:
                new_target["masks"] = torch.zeros((0, image.shape[1], image.shape[2]), dtype=torch.uint8)
            if "area" in new_target:
                new_target["area"] = torch.zeros((0,), dtype=torch.float32)
            if "iscrowd" in new_target:
                new_target["iscrowd"] = torch.zeros((0,), dtype=torch.int64)
            return img_t, new_target

        # Convert boxes: torch [N,4] -> list of [xmin,ymin,xmax,ymax]
        boxes_np = boxes.cpu().numpy()
        bboxes_list = [list(b) for b in boxes_np]

        # Collect parallel label fields expected by bbox_params 
        label_fields = {}
        for field in ("labels", "area", "iscrowd"):
            if field in target:
                val = target[field]
                if isinstance(val, torch.Tensor):
                    val = val.cpu().tolist()
                label_fields[field] = list(val)
            else:
                label_fields[field] = [1] * len(bboxes_list)

        # Convert masks: torch [N,H,W] -> list of numpy [H,W]
        mask_list = []
        masks = target.get("masks")
        if masks is not None and len(masks) > 0:
            mask_list = [m.cpu().numpy() for m in masks]

        # Apply Albumentations
        # bboxes, labels, area, iscrowd, masks are all transformed consistently
        # by Albumentations because they were declared as bbox label_fields and
        # passed as masks kwarg.
        transformed = self.transform(
            image=img_np,
            bboxes=bboxes_list,
            masks=mask_list if mask_list else None,
            **label_fields,
        )

        # Convert image back: numpy HWC uint8 -> torch [C,H,W] float[0,1]
        img_t = torch.from_numpy(transformed["image"]).permute(2, 0, 1).float() / 255.0

        # --- Rebuild target dict from Albumentations output ---
        new_target = dict(target)

        # With clip=True + min_visibility=0, Albumentations never drops boxes,
        # so the `masks` array stays index-aligned with the surviving boxes.
        # A box can still be clipped down to zero width/height though; drop
        # those boxes and their matching masks together to keep the alignment.
        new_bboxes = np.asarray(transformed["bboxes"], dtype=np.float32)
        if len(new_bboxes) > 0:
            widths = new_bboxes[:, 2] - new_bboxes[:, 0]
            heights = new_bboxes[:, 3] - new_bboxes[:, 1]
            keep = np.where((widths > 0) & (heights > 0))[0]

            new_target["boxes"] = torch.tensor(new_bboxes[keep], dtype=torch.float32)
            new_target["labels"] = torch.tensor(
                np.asarray(transformed["labels"])[keep], dtype=torch.int64
            )
            new_target["iscrowd"] = torch.tensor(
                np.asarray(transformed["iscrowd"])[keep], dtype=torch.int64
            )
            # Recompute area from the final clipped boxes instead of trusting
            # the label_field passed through unchanged (scale/crop changes it).
            kept_boxes = new_bboxes[keep]
            new_target["area"] = torch.tensor(
                (kept_boxes[:, 3] - kept_boxes[:, 1]) * (kept_boxes[:, 2] - kept_boxes[:, 0]),
                dtype=torch.float32,
            )

            # Prune masks in lockstep with the kept boxes.
            masks_out = transformed.get("masks")
            if len(keep) > 0 and masks_out is not None and len(masks_out) > 0:
                mask_tensors = [
                    torch.from_numpy(np.asarray(masks_out[i])).to(torch.uint8)
                    for i in keep
                ]
                new_target["masks"] = torch.stack(mask_tensors)
            else:
                new_target["masks"] = torch.zeros(
                    (0, image.shape[1], image.shape[2]), dtype=torch.uint8
                )
        else:
            # All boxes were cropped out of the image
            new_target["boxes"] = torch.zeros((0, 4), dtype=torch.float32)
            new_target["labels"] = torch.zeros((0,), dtype=torch.int64)
            new_target["area"] = torch.zeros((0,), dtype=torch.float32)
            new_target["iscrowd"] = torch.zeros((0,), dtype=torch.int64)
            new_target["masks"] = torch.zeros(
                (0, image.shape[1], image.shape[2]), dtype=torch.uint8
            )

        return img_t, new_target

def hsv_rgb_channels(image, **kwargs):
    rgb, extra = image[..., :3], image[..., 3:]
    rgb = A.HueSaturationValue(
        hue_shift_limit=10, sat_shift_limit=40, val_shift_limit=20, p=1.0
    )(image=rgb)["image"]
    return np.concatenate([rgb, extra], axis=-1)



def build_heavy_train_transform() -> AlbumentationsForDetection:
    """Construct the heavy augmentation pipeline for GeoAI training.

    Mirrors the YOLO26m augmentation philosophy — geometric variety (scale,
    shear, flips), colour jitter (HSV saturation + value), plus mild blur —
    so that the two pipelines are more directly comparable.

    Augmentations applied
    ---------------------
    | Augmentation        | YAML name match     | Probability |
    |---------------------|---------------------|-------------|
    | RandomScale         | scale=0.3           | 0.5         |
    | Affine (shear)      | shear=5°            | 0.3         |
    | HorizontalFlip      | fliplr=0.35         | 0.35        |
    | VerticalFlip        | flipud=0.4          | 0.4         |
    | HueSaturationValue  | HSV sat/value       | 0.5         |
    | MotionBlur          | (regularisation)    | 0.1         |
    | RandomBrightnessContrast | (colour jitter)| 0.3         |

    Returns
    -------
    AlbumentationsForDetection
        A callable transform matching geoai's ``(image, target) -> (image, target)``
        interface.
    """
    bbox_params = A.BboxParams(
        format="pascal_voc",
        label_fields=["labels", "area", "iscrowd"],
        # Never let Albumentations drop boxes here: it prunes bboxes + label_fields
        # in sync but NOT the separate `masks` array, so a box removed by
        # min_visibility would desync boxes vs masks.  Instead clip boxes to the
        # image bounds and prune degenerate (zero-area) boxes in the adapter,
        # together with their matching masks.
        min_visibility=0.0,
        clip=True,
        check_each_transform=True,
    )

    transform = A.Compose([
        # Geometric — scale jittering (resizes then crops/pads back via pad)
        A.RandomScale(scale_limit=0.3, p=0.5),
        A.PadIfNeeded(min_height=TILE_SIZE, min_width=TILE_SIZE, border_mode=0, p=1.0),
        A.CenterCrop(height=TILE_SIZE, width=TILE_SIZE, p=1.0),
        # Shear ±5°
        A.Affine(shear=(-5, 5), p=0.3, border_mode=0),
        # Flips
        A.HorizontalFlip(p=0.35),
        A.VerticalFlip(p=0.4),
        # Colour / HSV
        # A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=40, val_shift_limit=20, p=0.5),  # !The Hue only apply to 3 channel but the .tif are 4 channels
        A.Lambda(image=hsv_rgb_channels, p=0.5),
        A.RandomBrightnessContrast(
            brightness_limit=0.1, contrast_limit=0.1, p=0.3
        ),
        # Mild blur for regularisation
        A.MotionBlur(blur_limit=3, p=0.1),
    ], bbox_params=bbox_params)

    return AlbumentationsForDetection(transform)