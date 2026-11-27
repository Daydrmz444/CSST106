import cv2

from CSST106_Labs.labs01_04 import contrast_variants

from .common import image_input, panel


def run(form, files):
    image = image_input(files, "image", "scene.jpg")
    variants, color, original_y = contrast_variants(image)
    gray = variants["Original"]
    low, high = int(gray.min()), int(gray.max())
    stretched = variants["Linear stretch"]
    equalized = variants["Global equalization"]
    clahe = variants["CLAHE"]
    output_y = cv2.cvtColor(color, cv2.COLOR_BGR2YUV)[:, :, 0]
    range_note = "Input already spans 0–255" if (low, high) == (0, 255) else "Min–max intensity remap"
    return {"groups": [
        {"title": "Grayscale contrast", "cards": [
            panel("Original", gray, f"Input range {low}–{high}", histogram=gray),
            panel("Linear stretch", stretched, range_note, histogram=stretched),
            panel("Global equalization", equalized, "Full-image cumulative histogram", histogram=equalized),
            panel("CLAHE", clahe, "8 × 8 tiles · clip limit 2.0", histogram=clahe),
        ]},
        {"title": "Color luminance example", "detail": "Equalization changes the Y channel in YUV.",
         "cards": [
             panel("Original color", image, "Input luminance histogram", histogram=original_y),
             panel("Equalized Y channel", color, "Output luminance histogram", histogram=output_y),
         ]},
    ]}
