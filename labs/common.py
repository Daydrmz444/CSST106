import base64
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


ROOT = Path(__file__).resolve().parent.parent
COURSE = ROOT / "CSST106_Labs"
SAMPLES = COURSE / "samples"
ARCHIVED = COURSE / "outputs"
RUNTIME = ROOT / ".runtime"
MAX_PIXELS = 8_000_000


class InputError(ValueError):
    pass


class DependencyError(RuntimeError):
    pass


def read_image(data, label="image", *, grayscale=False):
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG", "WEBP", "BMP"}:
                raise InputError(f"Use a PNG, JPEG, WebP or BMP file for {label}.")
            if image.width * image.height > MAX_PIXELS:
                raise InputError(f"The {label} exceeds the 8-megapixel limit.")
            if min(image.size) < 3:
                raise InputError(f"The {label} must be at least 3 × 3 pixels.")
            image = ImageOps.exif_transpose(image)
            if grayscale:
                return np.array(image.convert("L"))
            return cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise InputError(f"Could not read the {label}. Choose a valid image file.") from error


def image_input(files, field, sample=None, *, grayscale=False):
    upload = files.get(field)
    if upload and upload.filename:
        return read_image(upload.read(), field.replace("_", " "), grayscale=grayscale)
    if sample:
        return read_image((SAMPLES / sample).read_bytes(), grayscale=grayscale)
    return None


def number(form, field, default, lowest, highest, cast=int, *, allow_empty=False):
    supplied = form.get(field, default)
    if allow_empty and supplied == "":
        supplied = default
    try:
        value = cast(supplied)
        if lowest <= value <= highest:
            return value
    except (TypeError, ValueError):
        pass
    raise InputError(f"{field.replace('_', ' ').capitalize()} must be between {lowest} and {highest}.")


def png(image):
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("Could not encode the processed image.")
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def panel(title, image, detail="", *, histogram=None):
    result = {"title": title, "image": png(image), "detail": detail}
    if histogram is not None:
        result["histogram"] = np.bincount(histogram.ravel(), minlength=256).tolist()
    return result


def archived_panel(title, path, detail=""):
    return {
        "title": title,
        "image": "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii"),
        "detail": detail,
    }
