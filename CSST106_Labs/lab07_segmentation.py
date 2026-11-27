"""Classical and semantic segmentation with optional binary-mask IoU."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from skimage.segmentation import flood

if __package__:
    from .common import read_image, save_gallery
else:
    from common import read_image, save_gallery


def classical(image, seed, tolerance, dark):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    kind = cv2.THRESH_BINARY_INV if dark else cv2.THRESH_BINARY
    _, otsu = cv2.threshold(gray, 0, 255, kind | cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, kind, 31, 5)
    x, y = seed
    if not (0 <= y < gray.shape[0] and 0 <= x < gray.shape[1]):
        raise ValueError("Seed must be inside the image.")
    growing = flood(gray, (y, x), tolerance=tolerance, connectivity=1).astype(np.uint8) * 255

    kernel = np.ones((3, 3), np.uint8)
    cleaned = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, kernel)
    background_extent = cv2.dilate(cleaned, kernel, iterations=2)
    distance = cv2.distanceTransform(cleaned, cv2.DIST_L2, 5)
    cores = (distance > 0.45 * distance.max()).astype(np.uint8)
    _, markers = cv2.connectedComponents(cores)
    markers += 1
    markers[(background_extent > 0) & (cores == 0)] = 0
    cv2.watershed(image, markers)
    watershed_mask = (markers > 1).astype(np.uint8) * 255
    overlay = image.copy()
    overlay[markers == -1] = (0, 0, 255)

    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(gray)
    for contour in contours:
        if cv2.contourArea(contour) >= 10:
            cv2.drawContours(filled, [contour], -1, 255, cv2.FILLED)
    masks = {"Otsu": otsu, "Adaptive": adaptive, "Region growing": growing,
             "Watershed mask": watershed_mask, "Contour fills": filled}
    return masks, [("Canny boundaries", edges), ("Watershed boundaries", overlay)]


def semantic_model(model_dir=None):
    import torch
    from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights

    weights = DeepLabV3_ResNet50_Weights.DEFAULT
    if model_dir is None:
        model = deeplabv3_resnet50(weights=weights)
    else:
        state = torch.hub.load_state_dict_from_url(
            weights.url, model_dir=str(model_dir), map_location="cpu", check_hash=True, weights_only=True,
        )
        model = deeplabv3_resnet50(weights=None, weights_backbone=None,
                                   num_classes=len(weights.meta["categories"]), aux_loss=True)
        model.load_state_dict(state)
    return model.eval(), weights


def semantic_ids(image, engine):
    import torch
    from PIL import Image

    model, weights = engine
    pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    with torch.inference_mode():
        logits = model(weights.transforms()(pil).unsqueeze(0))["out"]
        resized = torch.nn.functional.interpolate(
            logits, size=image.shape[:2], mode="bilinear", align_corners=False)
        return resized.argmax(1)[0].cpu().numpy().astype(np.uint8)


def semantic_views(image, ids, categories):
    palette = np.random.default_rng(42).integers(55, 256, (len(categories), 3),
                                                  dtype=np.uint8)
    palette[0] = 0
    legend = [(int(i), categories[i], palette[i].tolist()) for i in np.unique(ids)]
    color = palette[ids]
    blended = cv2.addWeighted(image, 0.6, color, 0.4, 0)
    return color, blended, legend


def semantic(image, output):
    engine = semantic_model()
    ids = semantic_ids(image, engine)
    color, blended, classes = semantic_views(image, ids, engine[1].meta["categories"])
    legend = "\n".join(f"{i} {label} BGR {bgr}" for i, label, bgr in classes)
    cv2.imwrite(str(output / "semantic_ids.png"), ids)
    (output / "classes.txt").write_text(legend, encoding="utf-8")
    save_gallery(output / "semantic.png", [("Original", image), ("Class mask", color),
                                           ("Class overlay", blended)])
    print(legend)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--seed", nargs=2, type=int, metavar=("X", "Y"))
    parser.add_argument("--tolerance", type=int, default=15)
    parser.add_argument("--dark", action="store_true", help="Use dark foreground polarity")
    parser.add_argument("--semantic", action="store_true")
    parser.add_argument("--truth", help="Binary ground truth PNG, white foreground")
    args = parser.parse_args()
    if not 0 <= args.tolerance <= 255:
        parser.error("--tolerance must be between 0 and 255.")
    image = read_image(args.image)
    height, width = image.shape[:2]
    out = Path("outputs/lab07") / Path(args.image).stem
    out.mkdir(parents=True, exist_ok=True)
    masks, extra = classical(image, args.seed or (width//2, height//2), args.tolerance, args.dark)
    save_gallery(out / "classical.png", [("Original", image), *masks.items(), *extra])
    if args.truth:
        truth = cv2.cvtColor(read_image(args.truth), cv2.COLOR_BGR2GRAY) > 127
        if truth.shape != (height, width):
            parser.error("Ground truth must have the same dimensions as the input image.")
        lines = []
        for name, mask in masks.items():
            foreground = mask > 0
            union = np.count_nonzero(foreground | truth)
            intersection = np.count_nonzero(foreground & truth)
            lines.append(f"{name}: {intersection / union:.3f}" if union else f"{name}: undefined")
        results = "\n".join(lines)
        (out / "iou.txt").write_text(results, encoding="utf-8")
        print(results)
    if args.semantic:
        semantic(image, out)


if __name__ == "__main__":
    main()
