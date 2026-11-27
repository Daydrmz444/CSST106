from CSST106_Labs.labs01_04 import image_operations

from .common import image_input, panel, png


def run(form, files):
    image = image_input(files, "image", "scene.jpg")
    edited, (x, y), views = image_operations(image)
    original, grayscale, zoom, crop, resized, rotation = [view for _, view in views]
    height, width = original.shape[:2]
    return {"groups": [{"cards": [
        panel("Original", original, f"{width} × {height} px · {original.shape[2]} channels"),
        panel("Grayscale", grayscale, "Single-channel intensity"),
        {**panel("Edited pixel", zoom, f"Magnified view · ({x}, {y}) set to red"), "download": png(edited)},
        panel("Center crop", crop, f"{crop.shape[1]} × {crop.shape[0]} px"),
        panel("Resized image", resized, f"{resized.shape[1]} × {resized.shape[0]} px · 50% scale"),
        panel("90° clockwise", rotation, "Width and height interchanged"),
    ]}]}
