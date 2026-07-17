import os
import sys
import shutil
import zipfile
import csv
import yaml
from pathlib import Path

# Target categories requested by the user
TARGET_CLASSES = [
    "Plastic",
    "Paper_Cardboard",
    "Glass",
    "Metal",
    "Food_Wet_Waste",
    "Mixed_Waste"
]

# Mapping rules for 64-class Roboflow raw labels (YOLO format)
MAPPING_RULES = {
    "Plastic": ["bottle", "bag", "wrapper", "container", "lid", "cup", "plastic", "packaging", "polystyrene", "pet", "cup_plastic"],
    "Paper_Cardboard": ["paper", "newspaper", "cardboard", "carton", "magazine", "book", "paper_cup"],
    "Glass": ["glass", "bottle_glass", "broken_glass"],
    "Metal": ["can", "metal", "aluminum", "foil", "steel", "iron"],
    "Food_Wet_Waste": ["food", "fruit", "vegetable", "organic", "wet", "apple", "banana", "orange"],
    # Any other labels default to "Mixed_Waste"
}

# CSV class mapping for the 5-class TensorFlow CSV export format
CSV_CLASS_MAPPING = {
    "Plastic": "Plastic",
    "Paper": "Paper_Cardboard",
    "Glass": "Glass",
    "Metal": "Metal",
    "Waste": "Mixed_Waste"
}

def map_class_name(raw_name):
    """Maps a raw class name to one of the target categories based on rules."""
    name_lower = raw_name.lower()
    
    # Check exclusions first to avoid misclassifications
    if "paper" in name_lower:
        return "Paper_Cardboard"
    if "glass" in name_lower:
        return "Glass"
    if "metal" in name_lower:
        return "Metal"
    if "food" in name_lower or "organic" in name_lower:
        return "Food_Wet_Waste"
        
    # Check regular rules
    for target, keywords in MAPPING_RULES.items():
        if target in ["Paper_Cardboard", "Glass", "Metal", "Food_Wet_Waste"]:
            continue
        for kw in keywords:
            if kw in name_lower:
                return target
                
    return "Mixed_Waste"

def extract_zip(zip_path, extract_to):
    """Extracts a dataset zip file to the raw directory."""
    print(f"Extracting zip archive: {zip_path}...")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        print(f"Extraction completed. Extracted to: {extract_to}")
        return True
    except Exception as e:
        print(f"Failed to extract zip file: {e}")
        return False

def get_yolo_paths(base_path):
    """Helper to detect where images and labels are located in Roboflow YOLO format."""
    base = Path(base_path)
    splits = ["train", "valid", "test"]
    detected_splits = {}
    
    for split in splits:
        split_dir = base / split
        if split_dir.exists():
            img_dir = split_dir / "images"
            lbl_dir = split_dir / "labels"
            if img_dir.exists():
                detected_splits[split] = (img_dir, lbl_dir)
                continue
                
        alt_img_dir = base / "images" / split
        alt_lbl_dir = base / "labels" / split
        if alt_img_dir.exists():
            detected_splits[split] = (alt_img_dir, alt_lbl_dir)
            continue
            
    return detected_splits

def process_yolo_format(raw_dir, processed_dir):
    """Processes the dataset if it's already in YOLO format."""
    yaml_candidates = list(raw_dir.glob("**/data.yaml")) + [raw_dir / "data.yaml"]
    original_yaml_path = None
    for c in yaml_candidates:
        if c.exists():
            original_yaml_path = c
            break
            
    if not original_yaml_path:
        print("Error: data.yaml not found in dataset/raw directory.")
        return False
        
    print(f"Reading original dataset config from {original_yaml_path}")
    with open(original_yaml_path, 'r') as f:
        config = yaml.safe_load(f)
        
    raw_names = config.get("names", {})
    if isinstance(raw_names, list):
        raw_names = {i: name for i, name in enumerate(raw_names)}
        
    # Create Class Mapping
    mappings = {}
    class_mapping_doc = ["# Class Mapping Summary (YOLO Format)\n\n"]
    class_mapping_doc.append("This document records the mapping from Roboflow's original classes to the 6 target categories.\n\n")
    class_mapping_doc.append("| Original Class ID | Original Class Name | Target Mapped Class |\n")
    class_mapping_doc.append("| --- | --- | --- |\n")
    
    for raw_id, raw_name in sorted(raw_names.items()):
        target_name = map_class_name(raw_name)
        target_id = TARGET_CLASSES.index(target_name)
        mappings[raw_id] = {
            "name": raw_name,
            "target_name": target_name,
            "target_id": target_id
        }
        class_mapping_doc.append(f"| {raw_id} | {raw_name} | **{target_name}** |\n")
        
    mapping_md_path = Path("class_mapping.md")
    with open(mapping_md_path, 'w') as f:
        f.writelines(class_mapping_doc)
    print(f"Class mapping documentation written to {mapping_md_path.resolve()}")
    
    raw_root = original_yaml_path.parent
    splits = get_yolo_paths(raw_root)
    
    if not splits:
        print("Error: Could not identify train/val/test splits or images/labels in raw dataset.")
        return False
        
    for split in ["train", "val", "test"]:
        (processed_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (processed_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        
    for split, (img_src_dir, lbl_src_dir) in splits.items():
        dest_split = "val" if split == "valid" else split
        dest_img_dir = processed_dir / "images" / dest_split
        dest_lbl_dir = processed_dir / "labels" / dest_split
        
        images = [f for f in os.listdir(img_src_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))]
        for img_name in images:
            shutil.copy2(img_src_dir / img_name, dest_img_dir / img_name)
            
            txt_name = Path(img_name).with_suffix(".txt").name
            src_lbl_path = lbl_src_dir / txt_name
            dest_lbl_path = dest_lbl_dir / txt_name
            
            if src_lbl_path.exists():
                with open(src_lbl_path, 'r') as rf_lbl:
                    lines = rf_lbl.readlines()
                
                new_lines = []
                for line in lines:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    try:
                        orig_class_id = int(parts[0])
                        if orig_class_id in mappings:
                            new_class_id = mappings[orig_class_id]["target_id"]
                            parts[0] = str(new_class_id)
                            new_lines.append(" ".join(parts) + "\n")
                    except ValueError:
                        continue
                
                with open(dest_lbl_path, 'w') as wf_lbl:
                    wf_lbl.writelines(new_lines)
            else:
                with open(dest_lbl_path, 'w') as wf_lbl:
                    pass
    return True

def process_csv_format(raw_dir, processed_dir):
    """Processes and converts the TensorFlow CSV format to YOLO format."""
    print("Processing TensorFlow CSV format and converting to YOLO format...")
    
    # Document the mappings
    class_mapping_doc = ["# Class Mapping Summary (CSV Format)\n\n"]
    class_mapping_doc.append("This document records the mapping from Roboflow's CSV classes to the 6 target categories.\n\n")
    class_mapping_doc.append("| Original CSV Class Name | Target Mapped Class |\n")
    class_mapping_doc.append("| --- | --- |\n")
    for csv_class, target in CSV_CLASS_MAPPING.items():
        class_mapping_doc.append(f"| {csv_class} | **{target}** |\n")
        
    mapping_md_path = Path("class_mapping.md")
    with open(mapping_md_path, 'w') as f:
        f.writelines(class_mapping_doc)
    print(f"Class mapping documentation written to {mapping_md_path.resolve()}")
    
    # Map splits: CSV has folders 'train', 'valid', 'test'
    splits_mapping = {
        "train": "train",
        "valid": "val",
        "test": "test"
    }
    
    for csv_split, target_split in splits_mapping.items():
        csv_split_dir = raw_dir / csv_split
        if not csv_split_dir.exists():
            print(f"Warning: Split directory {csv_split_dir} does not exist.")
            continue
            
        csv_file = csv_split_dir / "_annotations.csv"
        if not csv_file.exists():
            # Try searching in raw_dir
            csv_file = raw_dir / f"{csv_split}_annotations.csv"
            if not csv_file.exists():
                print(f"Error: Could not find annotations CSV for split {csv_split}")
                continue
                
        print(f"Processing split '{csv_split}' -> '{target_split}' from {csv_file}...")
        
        # Create output folders
        dest_img_dir = processed_dir / "images" / target_split
        dest_lbl_dir = processed_dir / "labels" / target_split
        dest_img_dir.mkdir(parents=True, exist_ok=True)
        dest_lbl_dir.mkdir(parents=True, exist_ok=True)
        
        # Parse annotations CSV
        annotations = {}
        with open(csv_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                filename = row["filename"]
                w = float(row["width"])
                h = float(row["height"])
                cls_name = row["class"]
                xmin = float(row["xmin"])
                ymin = float(row["ymin"])
                xmax = float(row["xmax"])
                ymax = float(row["ymax"])
                
                # Check class mapping
                mapped_class = CSV_CLASS_MAPPING.get(cls_name, "Mixed_Waste")
                mapped_class_id = TARGET_CLASSES.index(mapped_class)
                
                # YOLO format: class_id x_center y_center width height (all normalized)
                # Compute YOLO normalized coordinates
                x_center = (xmin + xmax) / 2.0 / w
                y_center = (ymin + ymax) / 2.0 / h
                box_w = (xmax - xmin) / w
                box_h = (ymax - ymin) / h
                
                # Clamp values to [0, 1] to avoid out of bounds
                x_center = max(0.0, min(1.0, x_center))
                y_center = max(0.0, min(1.0, y_center))
                box_w = max(0.0, min(1.0, box_w))
                box_h = max(0.0, min(1.0, box_h))
                
                yolo_line = f"{mapped_class_id} {x_center:.6f} {y_center:.6f} {box_w:.6f} {box_h:.6f}\n"
                
                if filename not in annotations:
                    annotations[filename] = []
                annotations[filename].append(yolo_line)
                
        # Copy images and write labels
        copied_images = 0
        written_labels = 0
        
        # Search for files in the CSV directory
        for img_path in csv_split_dir.glob("*"):
            if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp', '.webp']:
                # Copy image
                dest_img_path = dest_img_dir / img_path.name
                shutil.copy2(img_path, dest_img_path)
                copied_images += 1
                
                # Write label
                txt_name = img_path.with_suffix(".txt").name
                dest_lbl_path = dest_lbl_dir / txt_name
                
                lines = annotations.get(img_path.name, [])
                with open(dest_lbl_path, 'w', encoding='utf-8') as lf:
                    lf.writelines(lines)
                written_labels += 1
                
        print(f"  Processed {copied_images} images and {written_labels} labels.")
        
    return True

def main():
    print("YOLO Trash Detection Dataset Prep utility running...")
    
    raw_dir = Path("dataset/raw")
    processed_dir = Path("dataset/processed")
    
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Handle Zip File extraction if provided or found
    zip_path = None
    if len(sys.argv) > 1:
        zip_path = sys.argv[1]
    else:
        # Check standard locations
        standard_zips = [
            Path("C:/Users/yashw/Downloads/Trash Detection.v14i.tensorflow.zip"),
            Path("Trash Detection.v14i.tensorflow.zip")
        ]
        for path in standard_zips:
            if path.exists():
                zip_path = str(path)
                break
                
    if zip_path:
        # Extract the zip file
        extract_success = extract_zip(zip_path, raw_dir)
        if not extract_success:
            print("Failed to extract zip file. Exiting.")
            return
    else:
        # Check if the raw files are already there
        if not any(raw_dir.iterdir()):
            print("Error: No zip file path provided, and 'dataset/raw/' is empty.")
            print("Please run: python utils/dataset_prep.py <path_to_zip_file>")
            return
            
    # 2. Detect dataset format in dataset/raw/
    # If there are any CSV files, it is TensorFlow CSV format
    csv_files = list(raw_dir.glob("**/*.csv"))
    
    success = False
    if csv_files:
        success = process_csv_format(raw_dir, processed_dir)
    else:
        success = process_yolo_format(raw_dir, processed_dir)
        
    if success:
        # Write processed data.yaml
        processed_yaml = {
            "path": str(processed_dir.resolve()).replace("\\", "/"),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": len(TARGET_CLASSES),
            "names": TARGET_CLASSES
        }
        
        processed_yaml_path = processed_dir / "data.yaml"
        with open(processed_yaml_path, 'w') as f:
            yaml.dump(processed_yaml, f, default_flow_style=False)
            
        print(f"Processed dataset configuration written to {processed_yaml_path.resolve()}")
        print("Dataset preparation and label mapping completed successfully!")
    else:
        print("Dataset processing failed.")

if __name__ == "__main__":
    main()
