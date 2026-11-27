import cv2
import numpy as np

from CSST106_Labs.labs01_04 import edge_maps

from .common import InputError, image_input, number, panel


def run(form, files):
    image = image_input(files, "image", "scene.jpg")
    low = number(form, "low", 100, 0, 254)
    high = number(form, "high", 200, 1, 255)
    if low >= high:
        raise InputError("The Canny low threshold must be lower than the high threshold.")
    gray, magnitude, edges = edge_maps(image, low, high)
    view = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return {"groups": [{"detail": "Both detectors use the same 3 × 3 Gaussian-smoothed image.", "cards": [
        panel("Original grayscale", gray),
        panel("Sobel magnitude", view, "3 × 3 Sobel · normalized for display"),
        panel("Canny edge map", edges, f"Thresholds {low} and {high}"),
    ]}]}
