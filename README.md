# Face Mask Detection

A real-time face mask detection system based on **EfficientNetV2**, **OpenCV**, and **ESP32-CAM**.

The project includes two independent parts:

- Model Training
- Real-time Inference

The laptop acts as the upper computer for inference, while ESP32-CAM is responsible for image acquisition.

---

# Directory Structure

```text
Mask/
│
├── README.md
├── config.py                     # Global configuration
├── inference.py                  # Real-time inference entry
│
├── train/                        # Model training
│   ├── dataset/                  # Training dataset
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   │
│   ├── runs/                     # TensorBoard logs
│   │
│   ├── efficientnetv2_logs/      # Training logs
│   │
│   ├── train.py           # Training script
│   │
│   └── mask_efficientnet_v2.pth  # Trained model
│
├── dtc/                          # Face detection module
│   ├── face_detect.py            # Face detector wrapper
│   │
│   ├── weights_ssd/              # SSD face detector
│   │
│   └── yunet_onnx/               # YuNet ONNX model
│
├── clsfy_test/                   # Classification test
│   ├── test_imgs/
│   └── tdemo.py
│
└── docs/                         # Images for README
    ├── architecture.png
    ├── demo.gif
    └── result.png
```

---

# Project Overview

This project implements a real-time face mask detection system based on transfer learning.

The workflow consists of:

1. ESP32-CAM captures images.
2. Images are transmitted to the laptop through WiFi.
3. OpenCV detects the face region.
4. The detected face is cropped and preprocessed.
5. EfficientNetV2 performs mask classification.
6. The prediction result is displayed in real time.

---

# Pipeline

```text
ESP32-CAM
      │
      ▼
WiFi Video Stream
      │
      ▼
OpenCV
      │
      ▼
Face Detection
      │
      ▼
Face Crop
      │
      ▼
Image Resize (224×224)
      │
      ▼
EfficientNetV2
      │
      ▼
Mask / No Mask
      │
      ▼
Display Result
```

---

# Model

Backbone

- EfficientNetV2-S

Framework

- PyTorch
- TorchVision

Input Size

- 224 × 224

Loss Function

- CrossEntropyLoss

Optimizer

- Adam

Output Classes

- Mask
- No Mask

---

# Face Detection

Two face detection methods are provided.

### SSD Face Detector

```
dtc/
    weights_ssd/
```

### YuNet Face Detector

```
dtc/
    yunet_onnx/
```

The detector implementation is encapsulated in

```
dtc/face_detect.py
```

which can be easily replaced by other detectors in the future.

---

# Model Training

Training script

```bash
python train/efficientnet.py
```

The trained model will be saved as

```
train/mask_efficientnet_v2.pth
```

TensorBoard

```bash
tensorboard --logdir train/runs
```

---

# Real-time Inference

Run

```bash
python inference.py
```

The inference pipeline:

```
Camera
    ↓
Face Detection
    ↓
Crop Face
    ↓
EfficientNetV2
    ↓
Prediction
```

---

# Classification Test

Single-image testing

```bash
python clsfy_test/tdemo.py
```

Test images are stored in

```
clsfy_test/test_imgs/
```

---

# Environment

- Python 3.11
- PyTorch
- TorchVision
- OpenCV
- NumPy
- Pillow

Install dependencies

```bash
pip install -r requirements.txt
```

---

# Future Improvements

- ConvNeXt
- MobileNetV4
- YOLO Face Detector
- Multi-face Detection
- ONNX Export
- TensorRT Deployment
- Quantization
- FPS Optimization

---

# Author

Face Mask Detection Project based on EfficientNetV2 and OpenCV.
