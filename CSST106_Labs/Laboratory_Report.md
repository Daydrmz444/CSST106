# CSST106 Computer Vision Laboratory Report

## Lab 01 Introduction to Computer Vision

**Objective**  Load an image, inspect its array representation, and perform basic image operations in OpenCV.

**Procedure**  Load a color image and inspect height, width, and channel count. Read the center pixel using image[y, x]. In a copy, set the pixel to BGR (0, 0, 255). Convert the original to grayscale, crop its center, resize it to half its width and height, and rotate it 90 degrees clockwise.

**Discussion**  The demonstration image measured 427 × 640 × 3 (height × width × channels). The center pixel at (320, 213) changed from BGR (197, 192, 213) to red. The resized image measured 320 × 213 pixels. The grayscale image stores one intensity per pixel, and the 90-degree rotation interchanges the height and width.

**Conclusion**  An image is an array of pixel values. OpenCV stores a loaded color image in BGR order. Cropping selects a region, resizing resamples pixels, and rotation changes their positions. These operations can prepare images for inspection and recognition.

![Lab 01 execution output](outputs/lab01/images.png)

## Lab 02 Sobel and Canny Edge Detection

**Objective**  Compare gradient magnitude and thresholded edges on the same image.

**Procedure**  Convert the input to grayscale and smooth it using a 3 × 3 Gaussian kernel. Compute horizontal and vertical Sobel derivatives and combine them with sqrt(Gx² + Gy²). Run Canny on the same smoothed image with thresholds of 100 and 200. Display the original grayscale image and the two maps side by side.

**Discussion**  The sample execution produced a graded Sobel magnitude map and a binary Canny map. Sobel retains a range of gradient strengths, so its responses can appear broader. Canny uses non-maximum suppression to thin responses and hysteresis to keep strong edges and connected weak edges. The supplied attachments had no separate input.jpg, so the result uses the bundled sample scene.

**Conclusion**  Sobel is useful when gradient strength matters. Canny is useful when a thin boundary map is needed. Smoothing and threshold selection affect the edges retained.

![Lab 02 execution output](outputs/lab02/edges.png)

## Lab 03 Histogram Equalization and Contrast Adjustment

**Objective**  Compare global histogram equalization, linear stretching, and CLAHE.

**Procedure**  Compute the 256-bin grayscale histogram. Apply equalizeHist, min-max stretching, and CLAHE with a clip limit of 2 and an 8 × 8 tile grid. Plot each result and its histogram on the same intensity scale. For the color demonstration, equalize Y after converting from BGR to YUV.

**Discussion**  Histogram equalization remaps intensities using the normalized cumulative distribution so frequently occupied intensity ranges can spread out. It can reveal details in low-contrast images, such as dark features in a document scan. Linear stretching scales the original minimum and maximum to the target range. CLAHE equalizes local tiles, clips tall histogram bins, redistributes the excess, and interpolates between tiles.

**Conclusion**  Global equalization changes contrast across the whole image. CLAHE addresses locally uneven contrast and limits enhancement of noise. Both methods can amplify noise or artifacts, so compare the actual images and histograms before selecting one.

![Lab 03 execution output](outputs/lab03/histograms.png)

## Lab 04 SURF Feature Detection and Matching

**Objective**  Detect keypoints and match an image pair using SURF, U-SURF, SIFT, and ORB.

**Procedure**  Use the same original and rotated images for each detector. Start SURF at a Hessian threshold of 400. Match SURF and SIFT descriptors using L2 distance, and ORB descriptors using Hamming distance. Keep matches for which the nearest descriptor distance is below 0.75 times the second-nearest distance. Render keypoints and matches.

**Discussion**  A higher Hessian threshold generally leaves fewer SURF keypoints because weak responses are rejected. Descriptors encode a keypoint's local appearance for matching across views. SURF approximates Hessian filters using integral images and uses Haar-wavelet responses in its descriptor. SIFT uses gradient-based descriptors and ORB uses binary descriptors, which often enable faster matching. U-SURF skips orientation estimation and is most useful when the views have little rotation.

**Execution evidence**  Matches passing the ratio test on the same pair: SIFT 793, ORB 404, SURF 522, U-SURF 122. Each count measures candidate correspondences. The CSV includes detection and description time. Original-image SURF keypoint counts were 2555 at threshold 200, 1950 at threshold 400, 1295 at threshold 800.

**Conclusion**  Changing the Hessian cutoff affected the number of SURF detections. The rotated pair also lets us compare orientation-aware SURF with U-SURF. Match counts and runtime depend on the input, settings, and hardware.

![Lab 04 execution output](outputs/lab04/SURF.png)

[Algorithm or model documentation](https://docs.opencv.org/4.x/d5/df7/classcv_1_1xfeatures2d_1_1SURF.html)

## Lab 05 PCA Eigenfaces and SVM

**Objective**  Reduce the dimensionality of face images and evaluate recognition on held-out LFW images.

**Procedure**  Load LFW with at least 70 images per person and resize=0.4. Split 80/20 with random state 42. Fit 150-component randomized PCA with whitening on training faces only. Reshape the first 12 components into eigenfaces. Fit a balanced RBF SVM on training projections and run a classification report on test projections.

**Discussion**  The first component captures the largest variance and the second captures the largest remaining variance in a perpendicular direction. Centering removes the training mean, so PCA describes variation around the mean face. Whitening divides each retained projection by the square root of its estimated variance. This gives the retained coordinates comparable training scales for RBF distances, though small-variance noise can gain influence.

**Execution evidence**  Samples: 1288. Dimensions: 50 x 37. Classes: 7. Train/test: 1030/258. Model components: 150. Exact full-spectrum components for 90%: 85. Variance retained by the randomized 150-component model: 94.56%. Test accuracy: 84.88%. Eigenfaces 1–3 show overall facial contrast, side-to-side shading, and a broad face/background contrast pattern. Eigenfaces 148–150 show finer local patterns. Several test mistakes show turned faces or strong side lighting, suggesting the pixel projections respond to pose and illumination.

**Conclusion**  PCA reduces computation and can remove redundant pixel variation, while discarding some low-variance details that may identify a person. Recognition uses the retained eigenface weights. Compare the first and last three images for broad lighting or facial structure versus finer variation. For actual misclassifications, inspect pose, lighting, and occlusion and report only what the failure images support.

![Lab 05 execution output](outputs/lab05/variance.png)

![Lab 05 execution output](outputs/lab05/first_and_last.png)

[Algorithm or model documentation](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)

## Lab 06 Object Detection With YOLO11

**Objective**  Run pretrained object detection, train on a custom labeled dataset, and assess detection quality.

**Procedure**  Run the pretrained yolo11n.pt checkpoint on a webcam or a saved image or video. Observe the class, bounding box, confidence, and inference time. Label your chosen objects using normalized YOLO bounding boxes. Set paths and classes in dataset.yaml and train at 640 pixels for 100 epochs. Evaluate best.pt on labeled validation or separate test data and try it on new media.

**Discussion**  Image classification assigns a class to an entire image. Object detection identifies and locates multiple instances. A store camera can draw separate boxes around each visible bottle and cup and assign a class and confidence to every detection. Precision measures the fraction of predictions that are correct under the evaluation rules. Recall measures the fraction of annotated objects detected. mAP summarizes average precision across classes and specified IoU thresholds.

**Execution evidence**  The pretrained checkpoint detected four people and one bus on the sample bus image, with 89.3 ms of model inference on CPU. The video pipeline saved four annotated frames from a clip made from the same photo. Webcam verification and training and evaluation on the student's own annotated dataset still need evidence. A one-epoch COCO8 smoke test exercised training and validation. On its four validation images, precision was 0.7508, recall 0.9333, mAP50 0.9493, and mAP50-95 0.6597. These metrics describe COCO8 only.

**Conclusion**  Pretrained and custom results need their own evidence. Report webcam or image detections from the pretrained run and save the custom model's validation metrics and new-image detections after training on your labeled dataset.

![Lab 06 execution output](outputs/lab06/predict-2/bus.jpg)

[Algorithm or model documentation](https://docs.ultralytics.com/models/yolo11/)

## Lab 07 Image Segmentation

**Objective**  Compare thresholding, region-based, edge-based, and semantic segmentation.

**Procedure**  Use Otsu and adaptive Gaussian thresholding on a grayscale image. Grow a region from a selected seed using an intensity tolerance. Use distance-transform markers and watershed to separate touching objects. Close Canny boundaries and fill external contours. Use pretrained DeepLabV3 to predict pixel classes for a complex scene, then save a class mask, overlay, and label legend.

**Discussion**  Thresholding is fast and works for simple foreground/background separation, but changing illumination can cause errors. Region-based methods group connected pixels and can separate touching regions, but their results depend on seeds or markers. Edge-based segmentation preserves visible boundaries, but broken or noisy edges can prevent a reliable fill. Semantic segmentation assigns class labels even in complex scenes, but weights have a fixed vocabulary and require more computation.

**Execution evidence**  On the included touching-circles example, binary-mask IoU was 1.000 for Otsu, 0.245 for adaptive thresholding, 0.669 for seed-based region growing, 0.971 for watershed, and 0.982 for contour filling. Those values describe this example only. The Otsu mask covered both circles but did not separate their instances. DeepLabV3 also labeled pixels as bus, person, and background on the sample bus image. The class mask and legend are included in the code package.

**Conclusion**  Choose the method that matches the image and output. Compare binary masks against a reference using IoU = intersection divided by union. Evaluate semantic IoU separately with ground-truth class masks when available.

![Lab 07 execution output](outputs/lab07/touching/classical.png)

![Lab 07 execution output](outputs/lab07/bus/semantic.png)

[Algorithm or model documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.segmentation.deeplabv3_resnet50.html)
