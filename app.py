from importlib import import_module

from flask import Flask, abort, jsonify, render_template, request, send_from_directory
from werkzeug.exceptions import HTTPException

from labs.common import COURSE, RUNTIME, SAMPLES, DependencyError, InputError


LABS = {
    "01": dict(title="Image Processing", report_title="Introduction to Computer Vision", module="image_processing", samples=["scene.jpg"],
               description="Compare the original image with five foundational transformations.",
               formats="PNG, JPG, WebP or BMP", action="Run processing"),
    "02": dict(title="Edge Detection", report_title="Sobel and Canny Edge Detection", module="edge_detection", samples=["scene.jpg"],
               description="Compare changes in intensity with the edges isolated by Sobel and Canny.",
               formats="PNG, JPG, WebP or BMP", action="Run edge detection"),
    "03": dict(title="Histogram Equalization", report_title="Histogram Equalization and Contrast Adjustment", module="histogram", samples=["scene.jpg"],
               description="Compare contrast enhancement methods and see how they redistribute intensities.",
               formats="PNG, JPG, WebP or BMP", action="Run equalization"),
    "04": dict(title="Feature Matching", report_title="SURF Feature Detection and Matching", module="feature_matching", samples=["scene.jpg", "scene_rotated.jpg"],
               description="Compare keypoints and candidate matches across four local feature detectors.",
               formats="PNG, JPG, WebP or BMP", action="Run feature matching"),
    "05": dict(title="PCA Eigenfaces", report_title="PCA Eigenfaces and SVM", module="eigenfaces", samples=[],
               description="Inspect an LFW evaluation using principal components and a support vector machine.",
               action="Load LFW evaluation"),
    "06": dict(title="YOLO11 Object Detection", report_title="Object Detection with YOLO11", module="detection", samples=["bus.jpg", "bus_clip.mp4"],
               description="Run YOLO11 inference and inspect predicted classes, bounding boxes, and confidence.",
               formats="PNG, JPG, WebP, BMP, MP4, MOV, AVI or WebM", action="Run detection"),
    "07": dict(title="Image Segmentation", report_title="Image Segmentation", module="segmentation", samples=["touching.png", "bus.jpg"],
               description="Compare classical masks and a DeepLabV3 semantic overlay on the supplied examples or your own image.",
               formats="PNG, JPG, WebP or BMP", action="Run segmentation"),
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024


@app.get("/")
def index():
    return render_template("overview.html")


@app.get("/labs/<lab_id>")
def lab(lab_id):
    if lab_id not in LABS:
        abort(404)
    report = next((COURSE / "Reports").glob(f"CSST106_Lab_{lab_id}_*.pdf"), None)
    return render_template("lab.html", labs=LABS, lab_id=lab_id, lab=LABS[lab_id], report=report)


@app.post("/api/labs/<lab_id>")
def process(lab_id):
    if lab_id not in LABS:
        abort(404)
    try:
        form, files = request.form, request.files
        if form.get("source") == "upload" or (lab_id == "06" and form.get("media") == "camera"):
            required = ("image", "image_b") if lab_id == "04" else ("image",)
            if any(field not in files or not files[field].filename for field in required):
                raise InputError("Choose both images." if lab_id == "04" else "Choose a file or capture a camera frame.")
        result = import_module("labs." + LABS[lab_id]["module"]).run(form, files)
        return jsonify(result)
    except InputError as error:
        return jsonify(error=str(error)), 400
    except DependencyError as error:
        return jsonify(error=str(error)), 503
    except HTTPException:
        raise
    except Exception:
        app.logger.exception("Lab %s processing failed", lab_id)
        return jsonify(error="Processing failed. Check the local server log for details."), 500


@app.errorhandler(413)
def too_large(_error):
    return jsonify(error="The request exceeds 64 MB. Choose smaller files or a shorter clip."), 413


@app.get("/media/detection/<uuid:video_id>.mp4")
def video_result(video_id):
    return send_from_directory(RUNTIME / "videos", f"{video_id}.mp4", max_age=0)



@app.get("/samples/<filename>")
def sample_file(filename):
    if not any(filename in lab["samples"] for lab in LABS.values()):
        abort(404)
    return send_from_directory(SAMPLES, filename)


@app.get("/reports/<filename>")
def report_file(filename):
    if not filename.endswith(".pdf"):
        abort(404)
    return send_from_directory(COURSE / "Reports", filename, as_attachment=request.args.get("view") != "inline")
