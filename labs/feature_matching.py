import csv

import cv2

from CSST106_Labs.labs01_04 import feature_detectors, match_features

from .common import ARCHIVED, archived_panel, image_input, number, panel


SURF_SETUP = (
    "SURF and U-SURF require a Python OpenCV build with opencv_contrib xfeatures2d and "
    "OPENCV_ENABLE_NONFREE=ON. See the README for setup. SIFT and ORB remain available."
)


def fit(image):
    longest = max(image.shape[:2])
    if longest <= 1600:
        return image
    height, width = image.shape[:2]
    size = (max(3, round(width * 1600 / longest)), max(3, round(height * 1600 / longest)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def archive():
    directory = ARCHIVED / "lab04"
    with (directory / "feature_summary.csv").open(encoding="utf-8", newline="") as summary:
        archived = {row["method"]: row for row in csv.DictReader(summary)}
    return {
        "title": "Archived SURF and U-SURF results",
        "detail": "Supplied lab outputs for scene.jpg and scene_rotated.jpg · Hessian threshold 400.",
        "cards": [
            archived_panel(name, directory / f"{name}.png",
                           f"{archived[name]['keypoints_a']} keypoints in A · "
                           f"{archived[name]['keypoints_b']} in B · "
                           f"{archived[name]['ratio_matches']} matches passed the ratio test")
            for name in ("SURF", "U-SURF")
        ],
    }


def run(form, files):
    first = fit(image_input(files, "image", "scene.jpg"))
    second = fit(image_input(files, "image_b", "scene_rotated.jpg"))
    hessian = number(form, "hessian", 400, 1, 50000, float)
    gray_a, gray_b = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in (first, second)]
    detectors = feature_detectors(hessian)
    partial = len(detectors) == 2
    groups = [{"title": "SURF and U-SURF", "notice": SURF_SETUP}] if partial else []
    flags = cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    for name, detector, norm in detectors:
        ka, kb, count, matches, elapsed = match_features(gray_a, gray_b, detector, norm)
        detail = (f"{len(ka):,} keypoints in A · {len(kb):,} in B · {count:,} k-NN candidate pairs · "
                  f"{len(matches):,} passed the 0.75 ratio test · {elapsed:.1f} ms detection and description")
        if name in {"SURF", "U-SURF"}:
            detail += f" · Hessian threshold {hessian:g}"
        groups.append({"title": name, "detail": detail, "cards": [
            panel("Image A keypoints", cv2.drawKeypoints(first, ka, None, (255, 0, 0), flags)),
            panel("Image B keypoints", cv2.drawKeypoints(second, kb, None, (255, 0, 0), flags)),
            panel("Candidate matches", cv2.drawMatches(
                first, ka, second, kb, matches[:60], None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
            ), f"{min(len(matches), 60)} retained matches shown"),
        ]})
    if partial and not files.get("image") and not files.get("image_b"):
        groups.append(archive())
    return {"groups": groups, "partial": partial}
