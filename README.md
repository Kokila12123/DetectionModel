# Roadside Trash Object Detection Pipeline

This directory contains the code, configuration, and tools to train, evaluate, deploy, and export a YOLO-based trash object detection model. This is an independent module designed to run alongside the existing TensorFlow/Keras Road Cleanliness Classifier in the Android application.

## Overview & Architecture

The system operates as two independent models processing the same input image:

```
                  Road Image
                       │
             ┌─────────┴─────────┐
             ▼                   ▼
      Cleanliness            YOLO Trash
      Classifier             Detector
     (Model 1, Keras)     (Model 2, YOLO)
             │                   │
             ▼                   ▼
    Road cleanliness      waste object boxes,
   (Slightly/Very Dirty)    classes & scores
             │                   │
             └─────────┬─────────┘
                       ▼
             Combined Output overlay
```

* **Model 1 (Completed Keras Model)**: Predicts overall road cleanliness (`Clean`, `Slightly_Dirty`, `Very_Dirty`).
* **Model 2 (This YOLO Model)**: Localizes and classifies trash objects inside the image.

---

## Target Classes & Mapping

The raw Roboflow dataset classes (`Plastic`, `Paper`, `Glass`, `Metal`, `Waste`) are mapped to the user-requested target categories. This structure is built to easily support future custom class additions (e.g. `Leaves`, `Branches`, `Construction Debris`):

| Target Class | ID | Mapped Raw Categories | Future Expandability Slot |
|---|---|---|---|
| **Plastic** | 0 | bottle, bag, wrapper, polystyrene, packaging, container, lid, cup_plastic | |
| **Paper_Cardboard** | 1 | paper, newspaper, cardboard, carton, magazine, book, paper_cup | |
| **Glass** | 2 | glass, bottle_glass, broken_glass | |
| **Metal** | 3 | can, metal, aluminum, foil, steel, iron | |
| **Food_Wet_Waste** | 4 | (Empty - reserved for organic waste / food) | Slot for `Leaves`, `Branches`, `Garden Waste` |
| **Mixed_Waste** | 5 | waste, any unmapped categories / general trash | Slot for `Construction Debris`, `Sand/Mud` |

---

## Project Structure

```text
trash_detection_model/
├── dataset/
│   ├── raw/                 # Unzipped raw dataset
│   └── processed/           # YOLO formatted images/labels split
│       ├── images/          # train/val/test splits
│       ├── labels/          # train/val/test split annotations
│       └── data.yaml        # Dataset configuration file
├── outputs/
│   ├── exported/            # Exported ONNX & TFLite (Float32, Float16) models
│   ├── graphs/              # F1 curve, confusion matrix, loss curves
│   ├── metrics/             # metrics_summary.json, validation curves
│   ├── predictions/         # CLI inference annotated images
│   └── weights/             # best.pt and last.pt weights
├── utils/
│   ├── dataset_prep.py      # Dataset unpacking and format converter
│   └── organize_outputs.py  # Output directories file manager
├── train.py                 # Training script (CUDA check, early stopping)
├── evaluate.py              # Performance evaluation & graphs copying
├── detect.py                # Prediction CLI and Python API function
├── export.py                # Model exporter (ONNX, TFLite via onnx2tf)
├── requirements.txt         # Python virtual environment dependencies
└── class_mapping.md         # Detailed category mapping documentation
```

---

## Installation & Setup

1. Create and activate a Python virtual environment:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

---

## Running the Pipeline

### 1. Dataset Extraction & Preprocessing
Unpack your raw zip file and process it into YOLO-compliant format:
```powershell
python utils/dataset_prep.py --zip_path "C:/Users/yashw/Downloads/Trash Detection.v14i.tensorflow.zip"
```

### 2. Model Training
Runs training with automatic device detection (GPU CUDA fallback to CPU), automatic batch size allocation, and early stopping patience of 15 epochs:
```powershell
python train.py
```
*Outputs are saved under `outputs/weights/` and validation plots under `outputs/graphs/`.*

### 3. Model Evaluation
Calculate metrics, per-class average precision, and export confusion matrices on the validation set:
```powershell
python evaluate.py
```
*Outputs per-class average precision and saves summary to `outputs/metrics/metrics_summary.json`.*

### 4. Bounding Box Inference (CLI & API with Road Surface Filtering)
Run inference from CLI on any image file. By default, this applies a fixed camera Horizon Filter (ignores top 40% of the image) and Dashboard Filter (ignores bottom 5% of the image) to target road surfaces and ignore background/vehicle structures:
```powershell
python detect.py --source "dataset/processed/images/test/000000_jpg.rf.d63f280021dbe6bf447fa7848040a8a4.jpg"
```
*Options `--roi-top` and `--roi-bottom` can be customized (e.g. `--roi-top 0.0 --roi-bottom 1.0` to disable the filter).*
*Prediction output is saved inside `outputs/predictions/` with horizon boundary overlays.*

#### Reusable Python API Function
You can import `detect_trash` into other scripts:
```python
from detect import detect_trash

# Standard usage (uses defaults: roi_top=0.40, roi_bottom=0.95, roi_left=0.05, roi_right=0.95)
detections = detect_trash("path/to/image.jpg")

# Disable filtering (process entire frame)
all_detections = detect_trash("path/to/image.jpg", roi_top=0.0, roi_bottom=1.0, roi_left=0.0, roi_right=1.0)

print(detections)
# Output format:
# [
#     {
#         "category": "Food_Wet_Waste",
#         "confidence": 0.7314,
#         "bbox": [142, 273, 1449, 720]
#     }
# ]
```

### 5. Exporting Models (Android Compatibility)
Convert the trained PyTorch model to ONNX and Google TFLite (Float32 and Float16 weights) for integration into your Android application:
```powershell
python export.py
```
*Models are exported inside `outputs/exported/`:*
* `best.onnx` (36.2 MB)
* `best_float32.tflite` (35.8 MB)
* `best_float16.tflite` (18.0 MB)

### 6. Live Mobile Web Camera Demo (Client-Server)
To test the model live using your smartphone camera connected to your laptop:
1. Navigate to the `web_demo` folder:
   ```powershell
   cd web_demo
   ```
2. Start the server:
   ```powershell
   python app.py
   ```
3. Type the printed local IP address (e.g. `https://192.168.X.X:5000`) into your smartphone's web browser (ensure both devices are on the same Wi-Fi).
4. Point your camera at a road surface and click **Capture & Upload**!
   * The phone UI is **camera-only** for simple driving tests.
   * The laptop server runs YOLO11s, **overlays a detailed HUD detection log** (timestamp, status, counts, ROI settings), and **saves the annotated image persistently** inside `outputs/saved_detections/`.

---

## Model Performance Summary

Model trained using **YOLO11s** (Small) architecture (parameters: 9.4M, GFLOPs: 21.5) with Early Stopping triggering at Epoch 82 (best results observed at Epoch 67):

* **Overall Precision**: `0.5622`
* **Overall Recall**: `0.3333`
* **Overall F1-Score**: `0.4185`
* **mAP @ 0.5**: `0.3656`
* **mAP @ 0.5:0.95**: `0.3084`

### Per-Class Average Precision (mAP@0.5)

* **Plastic**: `0.6310`
* **Metal**: `0.4370`
* **Paper / Cardboard**: `0.3355`
* **Glass**: `0.3578`
* **Food / Wet Waste**: `0.2487` (Organic trash/leaves/branches)
* **Mixed Waste / Trash**: `0.1837` (Road debris/curbs/soil piles)
