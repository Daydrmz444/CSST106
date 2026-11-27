import re
import math
import os
import tempfile
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path
from threading import Lock
from uuid import uuid4

import cv2

from CSST106_Labs.lab06_yolo11 import load_model, predict as predict_yolo

from .common import ARCHIVED, RUNTIME, SAMPLES, DependencyError, InputError, image_input, number, png


VIDEO_OUTPUTS = RUNTIME / "videos"
DETECTION_LOCK = Lock()
VIDEO_TYPES = {".mp4", ".mov", ".avi", ".webm"}
MAX_FRAMES = 450


@lru_cache(maxsize=1)
def detector():
    os.environ.setdefault("YOLO_CONFIG_DIR", str(RUNTIME / "ultralytics"))
    try:
        import torch
    except (ImportError, OSError, RuntimeError) as error:
        raise DependencyError("Install matching PyTorch and TorchVision builds plus requirements-models.txt.") from error

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    weights = RUNTIME / "weights" / "yolo11n.pt"
    weights.parent.mkdir(parents=True, exist_ok=True)
    try:
        return load_model(weights)
    except ImportError as error:
        raise DependencyError("Install requirements-models.txt for YOLO11 inference.") from error
    except (FileNotFoundError, OSError, RuntimeError, ValueError, EOFError) as error:
        raise DependencyError("Could not load YOLO11 weights. Install yolo11n.pt in .runtime/weights and restart the app.") from error


def predict(image, confidence):
    with DETECTION_LOCK:
        return predict_yolo(detector(), image, conf=confidence, verbose=False)[0]


def records(result):
    return [
        [result.names[int(label)], f"{score:.1%}", ", ".join(f"{coordinate:.0f}" for coordinate in box)]
        for label, score, box in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(),
                                     result.boxes.xyxy.tolist())
    ]


def resize_video_frame(frame):
    height, width = frame.shape[:2]
    scale = min(1, 1280 / max(height, width))
    target = tuple(max(2, int(dimension * scale) // 2 * 2) for dimension in (width, height))
    return cv2.resize(frame, target, interpolation=cv2.INTER_AREA) if (width, height) != target else frame


def annotate_video(path, output, confidence):
    try:
        from imageio_ffmpeg import write_frames
    except ImportError as error:
        raise DependencyError("Install imageio-ffmpeg from requirements-models.txt for video output.") from error

    capture = cv2.VideoCapture(str(path))
    writer = None
    counts = Counter()
    poster = None
    frame_count = 0
    try:
        if not capture.isOpened():
            raise InputError("Could not open the video. Use a readable MP4, MOV, AVI or WebM.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        reported = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not math.isfinite(fps) or not 1 <= fps <= 120:
            raise InputError("The video needs a readable frame rate between 1 and 120 fps.")
        limit = min(MAX_FRAMES, int(15 * fps + .01))
        if reported > limit:
            raise InputError("Choose a clip of at most 15 seconds and 450 frames.")
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_count >= limit:
                raise InputError("Choose a clip of at most 15 seconds and 450 frames.")
            if frame.shape[0] * frame.shape[1] > 8_000_000:
                raise InputError("Video frames must be 8 megapixels or smaller.")
            inference = predict(resize_video_frame(frame), confidence)
            annotated = inference.plot()
            counts.update(row[0] for row in records(inference))
            if writer is None:
                height, width = annotated.shape[:2]
                poster = png(annotated)
                writer = write_frames(str(output), (width, height), pix_fmt_in="bgr24", fps=fps,
                                      codec="libx264", macro_block_size=1,
                                      output_params=["-movflags", "+faststart"], ffmpeg_timeout=15)
                writer.send(None)
            if annotated.shape[:2] != (height, width):
                annotated = cv2.resize(annotated, (width, height))
            writer.send(annotated.tobytes())
            frame_count += 1
    except OSError as error:
        raise DependencyError("Video encoding failed. Check that imageio-ffmpeg can run its FFmpeg binary.") from error
    finally:
        capture.release()
        if writer is not None:
            writer.close()
    if not frame_count or not output.exists() or not output.stat().st_size:
        raise InputError("The clip contains no readable frames.")
    return poster, frame_count, counts


def video_group(files, confidence):
    VIDEO_OUTPUTS.mkdir(parents=True, exist_ok=True)
    cutoff = time.time() - 24 * 60 * 60
    for previous in VIDEO_OUTPUTS.glob("*.mp4"):
        try:
            if previous.stat().st_mtime < cutoff:
                previous.unlink(missing_ok=True)
        except (FileNotFoundError, PermissionError):
            continue

    with tempfile.TemporaryDirectory(dir=RUNTIME) as work:
        work = Path(work)
        upload = files.get("image")
        if upload and upload.filename:
            suffix = Path(upload.filename).suffix.lower()
            if suffix not in VIDEO_TYPES:
                raise InputError("Use an MP4, MOV, AVI or WebM file for video inference.")
            path = work / ("input" + suffix)
            upload.save(path)
        else:
            path = SAMPLES / "bus_clip.mp4"
        output = work / "annotated.mp4"
        poster, frames, counts = annotate_video(path, output, confidence)
        name = f"{uuid4()}.mp4"
        output.replace(VIDEO_OUTPUTS / name)

    url = f"/media/detection/{name}"
    return {
        "title": "Video detections",
        "detail": f"{frames} processed frames · {sum(counts.values())} frame detections · source audio omitted",
        "cards": [{"title": "YOLO11 annotated video", "video": url, "poster": poster, "download": url}],
        "table": {"headings": ["Class", "Detections across frames"], "rows": counts.most_common()} if counts else None,
    }


def run(form, files):
    media = form.get("media", "image")
    confidence = number(form, "confidence", .25, .01, 1, float)
    if media == "video":
        groups = [video_group(files, confidence)]
    elif media in {"image", "camera"}:
        image = image_input(files, "image", "bus.jpg")
        inference = predict(image, confidence)
        detections = records(inference)
        groups = [{
            "title": "Webcam snapshot" if media == "camera" else "Image detections",
            "detail": f"{len(detections)} detections · confidence threshold {confidence:.0%}",
            "cards": [{"title": "YOLO11 annotated image", "image": png(inference.plot())}],
            "table": {"headings": ["Class", "Confidence", "Box (x1, y1, x2, y2)"], "rows": detections} if detections else None,
        }]
    else:
        raise InputError("Choose image, video or webcam snapshot.")

    archive = ARCHIVED / "lab06" / "coco8_validation.log"
    if archive.is_file():
        report = archive.read_text(encoding="utf-8")
        keys = [("Box precision", "precision"), ("Box recall", "recall"),
                ("mAP@0.50", "mAP50"), ("mAP@0.50:0.95", "mAP50-95")]
        rows = []
        for label, metric in keys:
            match = re.search(rf"^metrics/{metric}\(B\):\s*([0-9.]+)", report, re.MULTILINE)
            if match:
                rows.append([label, match.group(1)])
        if rows:
            groups.append({
                "title": "Archived COCO8 pipeline test",
                "detail": "Supplied one-epoch smoke test ? YOLO11n validation on four COCO8 images.",
                "table": {"headings": ["Metric", "Value"], "rows": rows},
            })
    groups.append({"title": "Assignment dataset", "detail": "Custom training and evaluation pending. Supply the annotated dataset and its split."})
    return {"groups": groups}
