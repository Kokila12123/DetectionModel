import os
import shutil
import random
from pathlib import Path

def main():
    print("Starting dataset merging pipeline...")
    
    road_dataset_dir = Path("C:/Users/yashw/.gemini/antigravity/scratch/RoadDataset")
    processed_dir = Path("dataset/processed")
    
    if not road_dataset_dir.exists():
        print(f"Error: RoadDataset not found at {road_dataset_dir}")
        return
        
    # Categories in RoadDataset
    categories = {
        "CleanRoad": 0,       # Background images (no boxes)
        "SligthlyDirty": 1,   # Some boxes
        "VeryDirty": 2        # Many boxes
    }
    
    # Target splits
    splits = ["train", "val"]
    
    # Group images and labels
    all_pairs = []
    
    for cat_name in categories.keys():
        cat_dir = road_dataset_dir / cat_name
        if not cat_dir.exists():
            continue
            
        # Get all image files
        images = list(cat_dir.glob("*.jpg")) + list(cat_dir.glob("*.png")) + list(cat_dir.glob("*.jpeg"))
        print(f"Found {len(images)} images in {cat_name}")
        
        for img_path in images:
            # Check if corresponding label txt file exists
            lbl_path = img_path.with_suffix(".txt")
            all_pairs.append({
                "img": img_path,
                "lbl": lbl_path if lbl_path.exists() else None,
                "cat": cat_name
            })
            
    # Shuffle pairs to distribute randomly across train/val splits
    random.seed(42)
    random.shuffle(all_pairs)
    
    # Split: 85% train, 15% val
    split_idx = int(0.85 * len(all_pairs))
    train_pairs = all_pairs[:split_idx]
    val_pairs = all_pairs[split_idx:]
    
    print(f"\nMerging dataset splits:")
    print(f"  * Train split addition: {len(train_pairs)} images")
    print(f"  * Val split addition:   {len(val_pairs)} images")
    
    def copy_pairs(pairs, split_name):
        dest_img_dir = processed_dir / "images" / split_name
        dest_lbl_dir = processed_dir / "labels" / split_name
        
        dest_img_dir.mkdir(parents=True, exist_ok=True)
        dest_lbl_dir.mkdir(parents=True, exist_ok=True)
        
        copied_imgs = 0
        copied_lbls = 0
        
        for pair in pairs:
            img_src = pair["img"]
            lbl_src = pair["lbl"]
            cat_name = pair["cat"]
            
            # Form clean non-colliding destination file names
            new_name = f"road_{cat_name}_{img_src.stem}"
            dest_img_path = dest_img_dir / f"{new_name}{img_src.suffix}"
            dest_lbl_path = dest_lbl_dir / f"{new_name}.txt"
            
            # Copy image
            shutil.copy2(img_src, dest_img_path)
            copied_imgs += 1
            
            # Write/Copy label
            if lbl_src and lbl_src.exists():
                shutil.copy2(lbl_src, dest_lbl_path)
                copied_lbls += 1
            else:
                # Background image (write empty file)
                with open(dest_lbl_path, 'w') as f:
                    pass
                    
        print(f"    -> Copied {copied_imgs} images and {copied_lbls} labels to {split_name} split.")
        
    copy_pairs(train_pairs, "train")
    copy_pairs(val_pairs, "val")
    
    print("\nDataset merging completed successfully!")

if __name__ == "__main__":
    main()
