# YOLOv8 + MiDaS Depth Fusion
Real-time Object Detection + Monocular Depth Estimation using OpenCV, Ultralytics YOLOv8, and Intel MiDaS.

## Tech overview
<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue.svg" />
  <img src="https://img.shields.io/badge/Computer%20Vision-OpenCV%204.x-orange.svg" />
  <img src="https://img.shields.io/badge/YOLOv8-Ultralytics-yellow.svg" />
  <img src="https://img.shields.io/badge/MiDaS-Depth%20Estimation-green.svg" />  
</p>

---
##  Overview

This project integrates **YOLOv8 object detection** with **MiDaS monocular depth estimation** to create a unified **real-time Computer Vision pipeline** that runs through a webcam.
The system takes each webcam frame, performs object detection, extracts a depth map, and fuses the results for visual inspection.

## Setup
### **1. Create & activate virtual environment**
```
python3 -m venv .venv
source .venv/bin/activate
```
### **2. Install required libraries**
``
pip install ultralytics opencv-python torch torchvision timm numpy
``

---
## **Script Overview & Usage**

| File Name                | Mode     | Description                                      |
|--------------------------|----------|--------------------------------------------------|
| yolov8_test.py           | Image    | Runs YOLOv8 object detection on a single image.  |
| yolov8_webcam.py         | Webcam   | Real-time YOLOv8 object detection via webcam.    |
| midas_test.py            | Image    | Runs MiDaS depth estimation on a single image.   |
| midas_webcam.py          | Webcam   | Real-time MiDaS depth estimation via webcam.     |
| yolov8_midas.py          | Image    | Combined YOLOv8 + MiDaS on a single image.       |
| yolov8_midas_webcam.py   | Webcam   | Combined YOLOv8 + MiDaS real-time pipeline.      |

# **Running the Combined Pipeline**
The main script for real-time object detection + depth estimation:

``
python yolov8_midas_webcam.py
``

This opens a webcam window showing:

-   YOLOv8 bounding boxes + labels
    
-   MiDaS depth estimation
    
-   Fused output visualized live

           
# **Changing Models (YOLO & MiDaS)**

The project is built to make model-swapping easy.

## **1. Changing the YOLO Model**
Inside your YOLO script:
```
from ultralytics import YOLO
yolo = YOLO("yolov8n.pt")   # Change this filename
```
Replace  "yolov8n.pt"  with:
| Model        | Description       |
|--------------|-------------------|
| yolov8n.pt   | Nano – fastest    |
| yolov8s.pt   | Small – balanced  |
| yolov8m.pt   | Medium            |
| yolov8l.pt   | Large             |
| yolov8x.pt   | Extra large       |

## **2. Changing the MiDaS Model**

Inside your code:
```
model_type = "MiDaS_small"
midas = torch.hub.load("intel-isl/MiDaS", model_type)
```
| Model Name        | Speed        | Accuracy       | Description / Ideal Use Case            |
|-------------------|--------------|----------------|------------------------------------------|
| MiDaS_small       | ⭐⭐⭐⭐⭐   | ⭐⭐      | Best for real-time webcam on laptops     |
| MiDaS_v21_small   | ⭐⭐⭐⭐⭐   | ⭐⭐      | Efficient small model, smooth performance |
| DPT_Hybrid        | ⭐⭐⭐   | ⭐⭐⭐⭐      | Balanced choice between speed & quality   |
| DPT_Large         | ⭐       | ⭐⭐⭐⭐⭐  | Highest quality depth maps, offline use   |

#### **Updating MiDaS Transforms Based on Model Type**

Different MiDaS models require **different image preprocessing transforms**.
If you switch the MiDaS model (e.g., from  MiDaS_small  →  DPT_Hybrid), you  **must also update the transforms**  to match the model’s architecture.

MiDaS provides a built-in transform loader:

``
midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
``

Once loaded, choose the correct transform depending on your model:

```
if model_type in ["DPT_Large", "DPT_Hybrid"]:
    transform = midas_transforms.dpt_transform
else:
    transform = midas_transforms.small_transform
```

### **Current Example Usage**
```
model_type = "DPT_Hybrid"
midas = torch.hub.load("intel-isl/MiDaS", model_type)

midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")


if model_type in ["DPT_Large", "DPT_Hybrid"]:
    transform = midas_transforms.dpt_transform
else:
    transform = midas_transforms.small_transform

input_batch = transform(frame).to(device)
```
