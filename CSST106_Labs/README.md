# CSST106 Computer Vision Laboratories 01 to 07

For the local Web UI and report screenshots, see the [project README](../README.md).

Python implementations based on the seven supplied laboratory handouts. Run commands from this directory with Python 3.11 or 3.12. Lab numbering follows the files. The edge handout says Activity 3 internally, and the detection handout mentions YOLOv8 in its filename but assigns YOLO11 in its body.

## Setup

Create a virtual environment, activate it, and run the commands below. On Windows, the virtual environment activation command is `.venv\Scripts\Activate.ps1` in PowerShell. On Linux/macOS it is `source .venv/bin/activate`.

```sh
python -m venv .venv
python -m pip install -r requirements.txt
# Extra dependencies for Labs 6 and 7 semantic segmentation
python -m pip install ultralytics torchvision
```

Use a separate environment for the SURF-enabled OpenCV build so the wheel cannot shadow the custom build.

## Lab commands

```sh
python labs01_04.py 1 samples/scene.jpg
python labs01_04.py 2 samples/scene.jpg
python labs01_04.py 3 samples/scene.jpg
python labs01_04.py 4 samples/scene.jpg --other samples/scene_rotated.jpg --hessian 400
python lab05_eigenfaces.py
python lab06_yolo11.py predict --source 0 --show
python lab06_yolo11.py predict --source samples/bus.jpg
python lab06_yolo11.py predict --source samples/bus_clip.mp4
python lab06_yolo11.py train --data dataset.yaml
python lab06_yolo11.py val --data dataset.yaml --weights outputs/lab06/train/weights/best.pt
python lab06_yolo11.py predict --source new_image.jpg --weights outputs/lab06/train/weights/best.pt
python lab07_segmentation.py samples/touching.png --seed 115 120 --truth samples/touching_truth.png
python lab07_segmentation.py samples/bus.jpg --semantic
```

Lab 2 requests `input.jpg`. Pass that supplied image if you have it. The bundled scene is the demonstration input. Lab 3 results are clearer when tested on additional low-contrast and unevenly lit images. Lab 4 uses the same image pair for each method. The SURF-enabled run also saves a threshold sweep at half, equal to, and twice the specified threshold. Lab 5 downloads LFW on its first run and writes the evaluation and plots to `outputs/lab05`. Lab 7 accepts `--dark` for a dark foreground and `--seed X Y` to select an interior pixel.

### SURF setup

You need an OpenCV build with matching OpenCV and opencv_contrib source tags. In its CMake configuration, pass `-DOPENCV_EXTRA_MODULES_PATH=/path/to/opencv_contrib/modules -DOPENCV_ENABLE_NONFREE=ON -DBUILD_opencv_python3=ON` and point `Python3_EXECUTABLE` at the environment's Python. Build and install OpenCV into that environment. Verify `python -c "import cv2; print(cv2.xfeatures2d.SURF_create())"` before running Lab 4. Standard wheels may expose the method but disable its implementation. The script reports that condition and still produces the SIFT and ORB comparisons.

### Custom YOLO11 data

Collect and annotate your chosen objects. Keep related frames or near-duplicates together when splitting. Organize images under `images/train` and `images/val`, and matching same-stem text labels under `labels/train` and `labels/val`. Each annotation line contains `class_id x_center y_center width height`, with zero-based classes and coordinates normalized by the image width and height. Copy `dataset.example.yaml` to `dataset.yaml` and set its real path and class names. Review the actual run folder printed by Ultralytics if a repeated run gets a numeric suffix. For a separate labeled test split, add `test: images/test` and run the `test` command in place of `val`. Keep validation and test results labeled by split. Pretrained YOLO11 and DeepLab weights download on first use.

### Evidence

The packaged outputs demonstrate stages that ran in this workspace. The scene photo is scikit-learn's bundled China sample image. Its rotated copy was derived from that image. The bus photo is the demo image distributed with Ultralytics. The touching circles and reference mask were generated for Lab 7. These images are examples. The final printed submission should use screenshots captured from the integrated Web UI. The report identifies which runs still need evidence.

The YOLO11 training and validation logs use COCO8 for a smoke test only. The provided dataset template is for the separate assignment run on a dataset you collect and annotate. The bus clip contains repeated frames of the Ultralytics photo and verifies the video input path.

The Lab 4 and Lab 7 handouts ask for answers on A4 paper. Their report sections contain the corresponding answers. Lab 5 has a commented Python implementation and a PDF report section, alongside its generated LFW figures and classification report.
