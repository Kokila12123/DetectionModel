import os
import sys
import shutil
import cv2
import numpy as np
from pathlib import Path

# Add parent directory to sys.path
sys.path.append(str(Path(__file__).parent.parent))

# Class names mapping
TARGET_CLASSES = [
    "Plastic",          # 0
    "Paper_Cardboard",  # 1
    "Glass",            # 2
    "Metal",            # 3
    "Food_Wet_Waste",   # 4  <-- We map leaves/branches here
    "Mixed_Waste"       # 5  <-- We map soilpiles/general debris here
]

def map_class_by_filename(filename):
    """Determines class ID based on filename keywords."""
    name_lower = filename.lower()
    if "leaves" in name_lower:
        return 4 # Food_Wet_Waste (Organic)
    elif "branches" in name_lower or "branch" in name_lower:
        return 4 # Food_Wet_Waste (Organic wood)
    else:
        return 5 # Mixed_Waste (dirt piles, trash piles, soil piles)

def segment_debris(img, filename):
    """
    Applies HSV thresholding and Canny edge grouping to segment roadside debris/trash piles.
    Returns a list of YOLO-formatted boxes: [class_id, x_center, y_center, box_w, box_h]
    """
    h, w, _ = img.shape
    
    # 1. Define Road Surface ROI (lower 60% of the image)
    roi_top = int(0.35 * h)
    roi_bottom = int(0.95 * h)
    roi_img = img[roi_top:roi_bottom, :]
    
    # 2. Get class ID based on filename
    class_id = map_class_by_filename(filename)
    
    # 3. Detect textured regions (Canny edges)
    gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 30, 100)
    
    # 4. Color-based thresholding (Asphalt is low in saturation and gray)
    hsv = cv2.cvtColor(roi_img, cv2.COLOR_BGR2HSV)
    # Asphalt: Saturation < 55, Value 40 to 220
    # Any pixel outside this range is potential debris/trash
    _, sat, val = cv2.split(hsv)
    color_mask = cv2.threshold(sat, 50, 255, cv2.THRESH_BINARY)[1]
    
    # Also capture brown dirt/leaves in low saturation
    # Hue: 5 to 25 (Orange/Brown), Saturation: 20 to 255, Value: 30 to 200
    lower_brown = np.array([5, 20, 30])
    upper_brown = np.array([25, 255, 200])
    brown_mask = cv2.inRange(hsv, lower_brown, upper_brown)
    
    # Combine masks
    combined_mask = cv2.bitwise_or(edges, color_mask)
    combined_mask = cv2.bitwise_or(combined_mask, brown_mask)
    
    # 5. Morphological closing to group points into a unified "pile" box
    # We use a large kernel to merge scattered leaves/branches
    kernel_size = 21
    if "leaves" in filename.lower() or "branches" in filename.lower():
        kernel_size = 35 # larger grouping for spread out leaves/twigs
        
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    grouped = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
    grouped = cv2.dilate(grouped, kernel, iterations=1)
    
    # 6. Find contours
    contours, _ = cv2.findContours(grouped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    boxes = []
    min_area = 1000 # Ignore small noise
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
            
        x, y, box_w_px, box_h_px = cv2.boundingRect(cnt)
        
        # Adjust y coordinate to full image space
        y_full = y + roi_top
        
        # Convert to YOLO format (normalized coordinates: center_x, center_y, width, height)
        x_center = (x + box_w_px / 2.0) / w
        y_center = (y_full + box_h_px / 2.0) / h
        norm_w = box_w_px / w
        norm_h = box_h_px / h
        
        # Clamp to [0, 1]
        x_center = max(0.0, min(1.0, x_center))
        y_center = max(0.0, min(1.0, y_center))
        norm_w = max(0.0, min(1.0, norm_w))
        norm_h = max(0.0, min(1.0, norm_h))
        
        boxes.append([class_id, x_center, y_center, norm_w, norm_h])
        
    return boxes

def main():
    print("Starting RoadDataset semi-automated annotation...")
    
    dataset_dir = Path("C:/Users/yashw/.gemini/antigravity/scratch/RoadDataset")
    verify_dir = Path("outputs/auto_label_verify")
    verify_dir.mkdir(parents=True, exist_ok=True)
    
    # Clean output folder
    for file in verify_dir.glob("*.jpg"):
        file.unlink()
        
    # We only annotate SligthlyDirty and VeryDirty directories
    # CleanRoad has 0 annotations (background images)
    categories = ["SligthlyDirty", "VeryDirty"]
    
    total_annotated = 0
    total_boxes = 0
    
    for cat in categories:
        cat_dir = dataset_dir / cat
        if not cat_dir.exists():
            print(f"Directory {cat_dir} not found. Skipping.")
            continue
            
        print(f"\nProcessing category: {cat}...")
        image_files = list(cat_dir.glob("*.png")) + list(cat_dir.glob("*.jpg")) + list(cat_dir.glob("*.jpeg"))
        
        for img_path in image_files:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
                
            h, w, _ = img.shape
            
            # Segment the trash/debris pile
            boxes = segment_debris(img, img_path.name)
            
            # Create corresponding YOLO label text file next to the image file
            txt_path = img_path.with_suffix(".txt")
            with open(txt_path, 'w') as f:
                for box in boxes:
                    f.write(f"{box[0]} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f} {box[4]:.6f}\n")
                    total_boxes += 1
            
            # Save visual verification image
            annotated_img = img.copy()
            
            # Draw horizon line (orange)
            y_horizon = int(0.35 * h)
            cv2.line(annotated_img, (0, y_horizon), (w, y_horizon), (0, 165, 255), 2)
            cv2.putText(annotated_img, "Horizon Cutoff", (10, y_horizon - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1, cv2.LINE_AA)
            
            # Draw generated boxes
            for box in boxes:
                class_id, xc, yc, bw, bh = box
                category = TARGET_CLASSES[class_id]
                
                # Convert back to pixel coordinates
                xmin = int((xc - bw/2.0) * w)
                ymin = int((yc - bh/2.0) * h)
                xmax = int((xc + bw/2.0) * w)
                ymax = int((yc + bh/2.0) * h)
                
                color = (0, 255, 0) if class_id == 4 else (0, 0, 255) # Green for organic, Red for mixed
                
                # Draw box
                cv2.rectangle(annotated_img, (xmin, ymin), (xmax, ymax), color, 3)
                
                # Draw label
                label = f"{category}"
                cv2.putText(annotated_img, label, (xmin, ymin - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
            
            # Save visual output file
            verify_file_path = verify_dir / f"{cat}_{img_path.stem}_annotated.jpg"
            cv2.imwrite(str(verify_file_path), annotated_img)
            total_annotated += 1
            
    print(f"\nCompleted! Annotated {total_annotated} images, generated {total_boxes} boxes.")
    print(f"Verification annotated images saved inside: {verify_dir.resolve()}")

if __name__ == "__main__":
    main()
