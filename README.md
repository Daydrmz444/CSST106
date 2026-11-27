# CSST106 Computer Vision Lab Web UI

A local Flask app for Lab Activities 01–07. It uses the Python algorithms and sample files in [CSST106_Labs/](CSST106_Labs/) and links to the supplied PDF report from each page. The Overview follows the supplied Figma screenshot with a near-black palette, blackletter title, and a grayscale rendering of the bundled scene. The locally served Germania One, Inter, and IBM Plex Mono fonts and their license files are in [static/fonts/](static/fonts/). The lab pages display the original colors of the processing outputs.

## Setup and launch

Run these commands from the project root in PowerShell with Python 3.11.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-data.txt
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1
.\.venv\Scripts\python.exe -m pip install -r requirements-models.txt
.\.venv\Scripts\python.exe -m flask --app app run --host 127.0.0.1 --port 8062
```

Open [the local app](http://127.0.0.1:8062). Choose **Open Lab 01** or select **Labs**. Use the Lab 01 through Lab 07 tabs to switch activities and select **View Lab Report** on any lab page to open its PDF in a pop-up. Use **Download PDF** in the pop-up to save a copy. The base requirements cover Labs 01–04, viewing the original Lab 05 evidence, and classical segmentation. Install the data requirements to reproduce Lab 05. Install the model requirements and matched PyTorch/TorchVision pair for Lab 06 and DeepLabV3. On macOS or Linux, use `.venv/bin/python` and the [PyTorch installation commands](https://pytorch.org/get-started/locally/) for your platform.

## Reproduce the lab outputs

| Lab | Inputs and procedure |
| --- | --- |
| 01 · Image Processing | Select **Sample** and **Run processing**. The supplied `scene.jpg` goes through grayscale conversion, a center-pixel edit, center crop, 50% resize, and 90° clockwise rotation. The edited-pixel card also links to the full edited image. |
| 02 · Edge Detection | Run the supplied scene with Canny thresholds 100 and 200. The shared Python algorithm applies a 3 × 3 Gaussian blur before computing both edge maps. Upload `input.jpg` if you have the handout’s separate image. |
| 03 · Histogram Equalization | Select **Run equalization** for the supplied scene. The page shows the original, linear stretch, global equalization, CLAHE, and the YUV luminance example, with 256-bin intensity histograms. Each group uses a shared count scale. |
| 04 · Feature Matching | Use `scene.jpg` and `scene_rotated.jpg` or upload two images. Start at Hessian threshold 400. The results show k-NN candidate counts and matches retained by the 0.75 ratio test, with up to 60 retained matches drawn. |
| 05 · PCA Eigenfaces | Select **Load LFW evaluation** to view the supplied eigenfaces, variance plot, SVM metrics, and misclassifications. Run the command below to generate your own archive. |
| 06 · YOLO11 Object Detection | Select **Image** or **Video** and run the supplied `bus.jpg` or `bus_clip.mp4` at confidence 0.25. For a webcam snapshot, enable the camera and run detection on the current frame. |
| 07 · Image Segmentation | Run the samples to segment `touching.png` using seed (115, 120), tolerance 15, and its bundled ground-truth mask. DeepLabV3 runs on the supplied `bus.jpg`. Upload your own image to apply all methods to it. Provide a matching binary mask to compute classical foreground IoU. |

Uploads support PNG, JPEG, WebP, and BMP images. Lab 06 accepts MP4, MOV, AVI, and WebM clips up to 15 seconds and 450 frames. The request limit is 64 MB, and images and video frames have an 8-megapixel limit. Annotated videos are H.264 MP4 without source audio. The app stores them under `.runtime/videos/` and clears expired outputs when another video runs.

### Lab 04 · SURF and U-SURF

The standard OpenCV wheel runs SIFT and ORB. The UI displays a setup message when SURF initialization fails and labels the included SURF and U-SURF figures as archived results for the supplied image pair at Hessian threshold 400.

To run SURF on current inputs, use matching OpenCV and `opencv_contrib` source tags. Configure CMake with `OPENCV_ENABLE_NONFREE=ON`, `BUILD_opencv_python3=ON`, and `OPENCV_EXTRA_MODULES_PATH` pointing to the contrib checkout’s `modules` folder. Point `PYTHON3_EXECUTABLE` at your venv interpreter and use the resulting Python bindings as its sole `cv2` provider. [OpenCV build instructions](https://docs.opencv.org/4.x/d3/d52/tutorial_windows_install.html) · [SURF API](https://docs.opencv.org/4.x/d5/df7/classcv_1_1xfeatures2d_1_1SURF.html)

```powershell
.\.venv\Scripts\python.exe -c "import cv2; print(cv2.xfeatures2d.SURF_create(400))"
```

### Lab 05 · Reproduce the supplied LFW evaluation

```powershell
.\.venv\Scripts\python.exe -m CSST106_Labs.lab05_eigenfaces --data-home .runtime/lfw --output .runtime/lab05
```

The original evaluation uses funneled LFW identities with at least 70 images, a resize factor of 0.4, an 80/20 holdout split with seed 42, and 150 whitened randomized PCA components fitted on the training data. It trains a class-balanced RBF SVM on those projections and evaluates on 258 held-out faces. The supplied archive reports 84.88% test accuracy and 94.56% retained variance. The first reproduction downloads LFW. Reload Lab 05 to view the locally generated archive. [scikit-learn LFW loader](https://scikit-learn.org/1.7/modules/generated/sklearn.datasets.fetch_lfw_people.html)

### Labs 06 and 07 · Model weights and training

- **YOLO11n** uses `.runtime/weights/yolo11n.pt`. Ultralytics can fetch the weight file on the first run. For offline setup, save the published checkpoint at that path. [YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/) · [YOLO11n weights](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt)
- **DeepLabV3** uses the TorchVision ResNet-50 checkpoint trained on the COCO subset with VOC labels. It downloads to `.runtime/weights/hub/checkpoints/` on first use. For offline setup, place the published checkpoint in that folder. The classical methods remain usable if model setup fails. [TorchVision model documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.segmentation.deeplabv3_resnet50.html) · [DeepLabV3 checkpoint](https://download.pytorch.org/models/deeplabv3_resnet50_coco-cd0a2569.pth)
- **COCO8 pipeline test** is the archived one-epoch smoke test in the supplied Lab 06 logs. Its four-image validation results are labeled separately in the UI. [Supplied COCO8 validation log](CSST106_Labs/outputs/lab06/coco8_validation.log)

Assignment training and evaluation are pending the annotated dataset. Copy [dataset.example.yaml](CSST106_Labs/dataset.example.yaml) to `dataset.yaml` and set the real dataset path, classes, and splits. The supplied CLI uses 640 px images and defaults to 100 epochs. Adjust the checkpoint path if a repeated run creates a numbered directory.

```powershell
.\.venv\Scripts\python.exe -m CSST106_Labs.lab06_yolo11 train --data dataset.yaml --weights .runtime/weights/yolo11n.pt
.\.venv\Scripts\python.exe -m CSST106_Labs.lab06_yolo11 val --data dataset.yaml --weights outputs/lab06/train/weights/best.pt
```

Use `test` in place of `val` if the dataset YAML declares a separate labeled test split. The [supplied lab README](CSST106_Labs/README.md) has the standalone commands for the other activities.

## Report screenshots

See [screenshots/](screenshots/) for seven desktop captures, one per lab. They show live output for the supplied samples and mark previously generated results as archived. The [original samples](CSST106_Labs/samples/) and [report PDFs](CSST106_Labs/Reports/) retain their supplied filenames. [app.py](app.py) defines the routes, and [labs/](labs/) contains the thin Web UI adapters. Weights, downloaded datasets, and local outputs are ignored under `.runtime/`.
