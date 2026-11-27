"""Image operations, edge detection, histogram enhancement, and local features."""
import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

if __package__:
    from .common import plt, read_image, save_gallery
else:
    from common import plt, read_image, save_gallery


def image_operations(image):
    height, width = image.shape[:2]
    x, y = width // 2, height // 2
    changed = image.copy()
    changed[y, x] = (0, 0, 255)
    patch = changed[max(0, y-5):y+6, max(0, x-5):x+6]
    zoom = cv2.resize(patch, (220, 220), interpolation=cv2.INTER_NEAREST)
    roi = image[height//4:height-height//4, width//4:width-width//4]
    small = cv2.resize(image, (max(1, width//2), max(1, height//2)), interpolation=cv2.INTER_AREA)
    return changed, (x, y), [
        ("Original", image), ("Grayscale", cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)),
        ("Edited pixel enlarged", zoom), ("Center crop", roi),
        (f"Resized to {small.shape[1]} × {small.shape[0]}", small),
        ("90° clockwise", cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)),
    ]


def lab1(image, out):
    height, width, channels = image.shape
    changed, (x, y), panels = image_operations(image)
    print(f"H × W × C = {height} × {width} × {channels}")
    print(f"BGR at (x={x}, y={y}): {image[y, x].tolist()} -> {changed[y, x].tolist()}")
    save_gallery(out / "images.png", panels)


def edge_maps(image, low=100, high=200):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)
    canny = cv2.Canny(blur, low, high)
    return gray, magnitude, canny


def lab2(image, out):
    gray, magnitude, canny = edge_maps(image)
    save_gallery(out / "edges.png", [("Original grayscale", gray),
                                      ("Sobel magnitude", magnitude), ("Canny", canny)])


def contrast_variants(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    stretched = gray.copy()
    if gray.min() != gray.max():
        stretched = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
    original_y = yuv[:, :, 0].copy()
    yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
    variants = {"Original": gray, "Global equalization": cv2.equalizeHist(gray),
                "Linear stretch": stretched,
                "CLAHE": cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)}
    return variants, cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR), original_y


def lab3(image, out):
    variants, color, _ = contrast_variants(image)
    save_gallery(out / "color.png", [("Original color", image), ("Equalized Y channel", color)], cols=2)
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    for i, (title, variant) in enumerate(variants.items()):
        axes[0, i].imshow(variant, cmap="gray", vmin=0, vmax=255)
        axes[0, i].set_title(title)
        axes[0, i].axis("off")
        axes[1, i].hist(variant.ravel(), bins=256, range=(0, 256))
        axes[1, i].set(xlabel="Intensity", ylabel="Pixels", xlim=(0, 255))
    fig.tight_layout()
    fig.savefig(out / "histograms.png", dpi=150)
    plt.close(fig)


def feature_detectors(threshold):
    detectors = [("SIFT", cv2.SIFT_create(), cv2.NORM_L2),
                 ("ORB", cv2.ORB_create(nfeatures=1000), cv2.NORM_HAMMING)]
    try:
        surf = cv2.xfeatures2d.SURF_create(hessianThreshold=threshold)
        upright = cv2.xfeatures2d.SURF_create(hessianThreshold=threshold, upright=True)
        detectors.extend([("SURF", surf, cv2.NORM_L2), ("U-SURF", upright, cv2.NORM_L2)])
    except (AttributeError, cv2.error):
        pass
    return detectors


def match_features(gray_a, gray_b, detector, norm):
    start = perf_counter()
    ka, da = detector.detectAndCompute(gray_a, None)
    kb, db = detector.detectAndCompute(gray_b, None)
    elapsed = (perf_counter() - start) * 1000
    pairs = []
    if da is not None and db is not None and len(db) >= 2:
        pairs = cv2.BFMatcher(norm).knnMatch(da, db, k=2)
    matches = [pair[0] for pair in pairs
               if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]
    return ka, kb, len(pairs), matches, elapsed


def lab4(image, other, out, threshold):
    gray_a, gray_b = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in (image, other)]
    detectors = feature_detectors(threshold)
    if len(detectors) == 2:
        print("SURF unavailable. SIFT and ORB will run. See README for a SURF-enabled build.")
    else:
        with (out / "surf_thresholds.csv").open("w") as summary:
            print("hessian_threshold,keypoints_a,keypoints_b", file=summary)
            for level in (threshold / 2, threshold, threshold * 2):
                detector = cv2.xfeatures2d.SURF_create(hessianThreshold=level)
                print(f"{level:g},{len(detector.detect(gray_a))},{len(detector.detect(gray_b))}",
                      file=summary)
    flags = cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    with (out / "feature_summary.csv").open("w") as summary:
        print("method,keypoints_a,keypoints_b,ratio_matches,detect_and_describe_ms", file=summary)
        for name, detector, norm in detectors:
            ka, kb, _, matches, elapsed = match_features(gray_a, gray_b, detector, norm)
            print(f"{name},{len(ka)},{len(kb)},{len(matches)},{elapsed:.3f}", file=summary)
            marked = cv2.drawKeypoints(image, ka, None, (255, 0, 0), flags)
            matched = cv2.drawMatches(image, ka, other, kb, matches[:60], None,
                                      flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
            save_gallery(out / f"{name}.png", [(f"{name} keypoints", marked),
                          (f"{len(matches)} matches passed ratio test (up to 60 shown)", matched)], 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lab", type=int, choices=(1, 2, 3, 4))
    parser.add_argument("image")
    parser.add_argument("--other")
    parser.add_argument("--hessian", type=float, default=400)
    args = parser.parse_args()
    out = Path("outputs") / f"lab{args.lab:02}"
    out.mkdir(parents=True, exist_ok=True)
    im = read_image(args.image)
    if args.lab == 4:
        if not args.other:
            parser.error("Lab 4 requires --other with a second image.")
        if not np.isfinite(args.hessian) or args.hessian <= 0:
            parser.error("--hessian must be a positive finite number.")
        lab4(im, read_image(args.other), out, args.hessian)
    else:
        {1: lab1, 2: lab2, 3: lab3}[args.lab](im, out)
