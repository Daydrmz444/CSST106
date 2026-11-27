from functools import lru_cache
from io import BytesIO
from threading import Lock

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .common import ARCHIVED, RUNTIME, DependencyError, InputError, archived_panel, image_input, number, panel


SEGMENT_LOCK = Lock()


def load_truth(files, shape):
    upload = files.get("mask")
    if not upload or not upload.filename:
        return None
    try:
        with Image.open(BytesIO(upload.read())) as image:
            if image.format not in {"PNG", "BMP"}:
                raise InputError("Use a binary PNG or BMP ground-truth mask.")
            image = ImageOps.exif_transpose(image)
            if image.size != (shape[1], shape[0]):
                raise InputError(
                    f"The ground-truth mask must measure {shape[1]} ? {shape[0]} pixels, matching the image."
                )
            if image.mode not in {"1", "L", "I", "I;16", "I;16B", "I;16L"}:
                rgba = np.asarray(image.convert("RGBA"))
                if np.any(rgba[:, :, :3] != rgba[:, :, :1]) or np.any(rgba[:, :, 3] != 255):
                    raise InputError("Use an opaque binary mask with grayscale pixel values.")
                truth = rgba[:, :, 0]
            else:
                truth = np.asarray(image)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise InputError("Could not read the ground-truth mask.") from error
    values = set(np.unique(truth))
    if not (values <= {0, 255} or values <= {0, 1}):
        raise InputError("The ground-truth mask must have binary values 0 and 255, or 0 and 1.")
    return truth != 0


@lru_cache(maxsize=1)
def deeplab_model():
    try:
        import torch
        from CSST106_Labs.lab07_segmentation import semantic_model

        torch.set_num_threads(min(torch.get_num_threads(), 4))
        return semantic_model(RUNTIME / "weights" / "hub" / "checkpoints")
    except ImportError as error:
        raise DependencyError("DeepLabV3 requires matching PyTorch and TorchVision builds. See the README.") from error
    except (OSError, RuntimeError, ValueError, EOFError) as error:
        raise DependencyError(
            "Could not load DeepLabV3. Check the PyTorch/TorchVision versions and checkpoint listed in the README."
        ) from error


def model_input(image):
    height, width = image.shape[:2]
    scale = min(1, 1300 / max(height, width))
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    fitted = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA) if scale < 1 else image
    target_w, target_h = max(w, (h + 2) // 3), max(h, (w + 2) // 3)
    left, top = (target_w - w) // 2, (target_h - h) // 2
    if (target_w, target_h) != (w, h):
        fitted = cv2.copyMakeBorder(fitted, top, target_h - h - top, left, target_w - w - left,
                                    cv2.BORDER_CONSTANT, value=(104, 116, 124))
    return fitted, (slice(top, top + h), slice(left, left + w))


def semantic(image, module, sample):
    with SEGMENT_LOCK:
        engine = deeplab_model()
        fitted, crop = model_input(image)
        small_ids = module.semantic_ids(fitted, engine)[crop]
    height, width = image.shape[:2]
    ids = cv2.resize(small_ids, (width, height), interpolation=cv2.INTER_NEAREST)
    colored, overlay, legend = module.semantic_views(image, ids, engine[1].meta["categories"])
    return {
        "title": "DeepLabV3",
        "detail": f"{sample} ? ResNet-50 ? pretrained COCO with VOC labels",
        "cards": [
            panel("Original", image),
            panel("Class mask", colored),
            panel("Class overlay", overlay),
        ],
        "table": {"headings": ["Class ID", "Class", "Mask color (BGR)"],
                  "rows": [[idx, label, str(bgr)] for idx, label, bgr in legend]},
    }


def run(form, files):
    try:
        from CSST106_Labs import lab07_segmentation as module
    except ImportError as error:
        raise DependencyError("Install scikit-image from requirements.txt to run region growing.") from error

    uploaded = bool(files.get("image"))
    image = image_input(files, "image", "touching.png")
    height, width = image.shape[:2]
    defaults = (width // 2, height // 2) if uploaded else (115, 120)
    seed = tuple(number(form, f"seed_{axis}", default, 0, limit, allow_empty=True)
                 for axis, default, limit in zip(("x", "y"), defaults, (width - 1, height - 1)))
    tolerance = number(form, "tolerance", 15, 0, 255)
    dark = form.get("dark") == "1"
    truth = load_truth(files, (height, width))
    truth_label = "uploaded mask"
    if truth is None and not uploaded:
        truth = image_input(files, "mask", "touching_truth.png", grayscale=True) != 0
        truth_label = "touching_truth.png"
    masks, extra = module.classical(image, seed, tolerance, dark)
    display_names = {
        "Otsu": "Otsu", "Adaptive": "Adaptive thresholding", "Region growing": "Region growing",
        "Watershed mask": "Watershed mask", "Contour fills": "Edge-based contour filling",
    }
    cards = [panel("Original", image)]
    cards.extend(panel(display_names[name], mask, f"Seed {seed} ? tolerance {tolerance}" if name == "Region growing" else "")
                 for name, mask in masks.items())
    cards.extend(panel(name, view) for name, view in extra)
    groups = [{"title": "Classical segmentation", "detail": "Uploaded image" if uploaded else "touching.png", "cards": cards}]

    if truth is not None:
        rows = []
        for name, mask in masks.items():
            foreground = mask != 0
            union = np.count_nonzero(foreground | truth)
            score = f"{np.count_nonzero(foreground & truth) / union:.3f}" if union else "Undefined (empty union)"
            rows.append([display_names[name], score])
        groups.append({"title": "Ground-truth comparison", "detail": f"Binary foreground IoU ? {truth_label}",
                       "table": {"headings": ["Method", "IoU"], "rows": rows}})

    partial = False
    try:
        semantic_image = image if uploaded else image_input(files, "semantic_image", "bus.jpg")
        groups.append(semantic(semantic_image, module, "Uploaded image" if uploaded else "bus.jpg"))
    except DependencyError as error:
        partial = True
        group = {"title": "DeepLabV3", "notice": str(error)}
        archive = ARCHIVED / "lab07" / "bus" / "semantic.png"
        if not uploaded and archive.is_file():
            group["cards"] = [archived_panel("Archived class mask and overlay", archive, "Supplied DeepLabV3 run on bus.jpg")]
        groups.append(group)
    return {"groups": groups, "partial": partial}
