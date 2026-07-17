import os
import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

# Pre-load class mapping (for fallback or checking)
TARGET_CLASSES = ["Plastic", "Paper_Cardboard", "Glass", "Metal", "Food_Wet_Waste", "Mixed_Waste"]

# Global model cache to avoid reloading model on every detect_trash call
_MODEL_CACHE = {}

def get_model(weights_path="outputs/weights/best.pt"):
    """Helper to get or load the YOLO model from cache."""
    # Fallback to pretrained weights if trained weights are not available yet
    w_path = Path(weights_path)
    if not w_path.exists():
        # Look for default weights
        for fallback_weights in ["yolo11n.pt", "yolov8n.pt"]:
            if Path(fallback_weights).exists():
                weights_path = fallback_weights
                break
        else:
            weights_path = "yolov8n.pt" # default fallback download
            
    if weights_path not in _MODEL_CACHE:
        print(f"Loading YOLO model from {weights_path}...")
        _MODEL_CACHE[weights_path] = YOLO(weights_path)
    return _MODEL_CACHE[weights_path]

def detect_trash(image, weights_path="outputs/weights/best.pt", conf=0.25,
                 roi_top=0.40, roi_bottom=0.95, roi_left=0.05, roi_right=0.95):
    """
    Exposes a clean API for trash object detection with road ROI filtering.
    
    Args:
        image: Can be a file path (str or Path), a numpy array (BGR OpenCV image), or a PIL Image.
        weights_path: Path to model weights (defaults to best.pt).
        conf: Confidence threshold for predictions.
        roi_top: Vertical cutoff for horizon (fraction of height 0.0 to 1.0, e.g. 0.40 to keep bottom 60%).
        roi_bottom: Vertical cutoff for dashboard (fraction of height 0.0 to 1.0, e.g. 0.95).
        roi_left: Left margin cutoff (fraction of width 0.0 to 1.0, e.g. 0.05).
        roi_right: Right margin cutoff (fraction of width 0.0 to 1.0, e.g. 0.95).
        
    Returns:
        A list of dictionaries representing the detected waste objects on the road surface:
        [
            {
                "category": "Plastic",
                "confidence": 0.96,
                "bbox": [xmin, ymin, xmax, ymax]
            },
            ...
        ]
    """
    model = get_model(weights_path)
    
    # Run inference
    results = model(image, conf=conf, verbose=False)
    
    detections = []
    if not results:
        return detections
        
    result = results[0] # Single image result
    h, w = result.orig_shape
    boxes = result.boxes
    names = result.names
    
    for box in boxes:
        # Get coordinates, confidence, class ID
        # coordinates are in [xmin, ymin, xmax, ymax] format
        xyxy = box.xyxy[0].tolist()
        bbox = [int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])]
        confidence = float(box.conf[0])
        cls_id = int(box.cls[0])
        
        # Calculate centers/bottom coordinates for ROI filtering
        x_center = (bbox[0] + bbox[2]) / 2.0
        y_bottom = float(bbox[3])
        
        # Apply ROI road filtering
        if roi_top is not None and y_bottom < roi_top * h:
            continue
        if roi_bottom is not None and y_bottom > roi_bottom * h:
            continue
        if roi_left is not None and x_center < roi_left * w:
            continue
        if roi_right is not None and x_center > roi_right * w:
            continue
            
        # Get class name
        category = names.get(cls_id, "Mixed_Waste")
        
        detections.append({
            "category": category,
            "confidence": round(confidence, 4),
            "bbox": bbox
        })
        
    return detections

def run_cli_inference(source, weights_path="outputs/weights/best.pt", conf=0.25,
                      roi_top=0.40, roi_bottom=0.95, roi_left=0.05, roi_right=0.95):
    """Runs inference from CLI arguments and saves road-filtered prediction images."""
    import shutil
    dest_dir = Path("outputs/predictions")
    dest_dir.mkdir(parents=True, exist_ok=True)
    
    # Check if source is digit (webcam)
    if source.isdigit():
        print("Webcam streaming inference is not supported by custom ROI visualizer CLI. Please pass an image or folder path.")
        return
        
    source_path = Path(source)
    if source_path.is_file():
        image_files = [source_path]
    elif source_path.is_dir():
        image_files = list(source_path.glob("*.jpg")) + list(source_path.glob("*.png")) + list(source_path.glob("*.jpeg"))
    else:
        print(f"Error: Source {source} not found.")
        return
        
    print(f"Running road-filtered inference on {len(image_files)} image(s)...")
    for img_path in image_files:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
            
        h, w, _ = img.shape
        
        # Get filtered detections
        detections = detect_trash(img, weights_path=weights_path, conf=conf,
                                  roi_top=roi_top, roi_bottom=roi_bottom, 
                                  roi_left=roi_left, roi_right=roi_right)
                                  
        # Draw road horizon boundary line (subtle orange line)
        if roi_top is not None:
            y_horizon = int(roi_top * h)
            cv2.line(img, (0, y_horizon), (w, y_horizon), (0, 165, 255), 2)
            cv2.putText(img, "Horizon Cutoff (Road Filter)", (10, y_horizon - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1, cv2.LINE_AA)
            
        # Draw vehicle hood/dashboard line if specified
        if roi_bottom is not None:
            y_dash = int(roi_bottom * h)
            cv2.line(img, (0, y_dash), (w, y_dash), (0, 0, 255), 2)
            cv2.putText(img, "Dashboard Cutoff", (10, y_dash + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                        
        # Draw lateral road cutoffs
        if roi_left is not None:
            x_left = int(roi_left * w)
            cv2.line(img, (x_left, 0), (x_left, h), (128, 128, 128), 1, cv2.LINE_4)
        if roi_right is not None:
            x_right = int(roi_right * w)
            cv2.line(img, (x_right, 0), (x_right, h), (128, 128, 128), 1, cv2.LINE_4)
            
        # Draw filtered detection bounding boxes and labels
        for det in detections:
            bbox = det["bbox"]
            category = det["category"]
            confidence = det["confidence"]
            
            # Choose color based on category
            color_map = {
                "Plastic": (255, 0, 0),       # Blue
                "Paper_Cardboard": (0, 255, 0), # Green
                "Glass": (0, 255, 255),       # Yellow
                "Metal": (255, 0, 255),       # Magenta
                "Food_Wet_Waste": (0, 128, 255), # Orange
                "Mixed_Waste": (0, 0, 255)     # Red
            }
            color = color_map.get(category, (0, 255, 0))
            
            # Draw box
            cv2.rectangle(img, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 3)
            
            # Draw label
            label = f"{category} {confidence:.2f}"
            (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(img, (bbox[0], bbox[1] - text_h - 10), (bbox[0] + text_w, bbox[1]), color, -1)
            cv2.putText(img, label, (bbox[0], bbox[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                        
        # Save output image
        dest_path = dest_dir / img_path.name
        cv2.imwrite(str(dest_path), img)
        print(f"Saved road-filtered prediction image: {dest_path.name}")
            
    print(f"Prediction results successfully saved inside: {dest_dir.resolve()}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO Trash Detection Inference CLI with Road Filtering")
    parser.add_argument("--source", type=str, required=True, help="Path to image or folder of images")
    parser.add_argument("--weights", type=str, default="outputs/weights/best.pt", help="Path to weights file")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--roi-top", type=float, default=0.40, help="Horizon cutoff (0.0 to 1.0)")
    parser.add_argument("--roi-bottom", type=float, default=0.95, help="Dashboard cutoff (0.0 to 1.0)")
    
    args = parser.parse_args()
    
    run_cli_inference(args.source, args.weights, args.conf, args.roi_top, args.roi_bottom)
