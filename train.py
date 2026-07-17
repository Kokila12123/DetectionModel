import os
import shutil
import torch
from pathlib import Path
from ultralytics import YOLO

def check_gpu():
    """Detects if CUDA is available and returns the appropriate device string."""
    if torch.cuda.is_available():
        print(f"CUDA is available! Found GPU: {torch.cuda.get_device_name(0)}")
        return 0
    else:
        print("CUDA is NOT available. Falling back to CPU training.")
        return "cpu"

def main():
    print("Initializing YOLO Training Pipeline...")
    
    # 1. Check dataset existence
    data_yaml = Path("dataset/processed/data.yaml")
    if not data_yaml.exists():
        print(f"Error: Processed dataset configuration not found at {data_yaml}.")
        print("Please run 'python utils/dataset_prep.py' first to prepare the dataset.")
        return
        
    # 2. Select Device
    device = check_gpu()
    
    # 3. Load Model (YOLO11s with YOLOv8s fallback)
    model = None
    try:
        print("Attempting to load Ultralytics YOLO11s pretrained model...")
        # Ultralytics will automatically download the pretrained weights if they aren't local
        model = YOLO("yolo11s.pt")
        print("YOLO11s loaded successfully.")
    except Exception as e:
        print(f"Could not load YOLO11s: {e}")
        print("Falling back to YOLOv8s...")
        try:
            model = YOLO("yolov8s.pt")
            print("YOLOv8s loaded successfully.")
        except Exception as e2:
            print(f"Critical Error: Failed to load both YOLO11s and YOLOv8s: {e2}")
            return
            
    # 4. Start Training
    print("Starting model training...")
    try:
        results = model.train(
            data=str(data_yaml.resolve()).replace("\\", "/"),
            epochs=100,
            imgsz=640,
            batch=-1,               # Auto batch size
            device=device,          # Auto detected GPU/CPU
            patience=15,            # Early stopping patience (epochs with no improvement)
            save=True,              # Save checkpoints
            project="outputs",      # Target project directory
            name="yolo_train",      # Run name inside project dir
            exist_ok=True           # Overwrite if exists
        )
        print("Training finished successfully.")
    except Exception as train_error:
        print(f"Training failed: {train_error}")
        return
        
    # 5. Organise and Copy Outputs
    print("Organising training outputs...")
    
    # Source paths created by Ultralytics: outputs/yolo_train/ or runs/detect/outputs/yolo_train/
    run_dir = Path("outputs/yolo_train")
    if not run_dir.exists():
        run_dir = Path("runs/detect/outputs/yolo_train")
        
    if not run_dir.exists():
        print("Error: Training run directory was not found in outputs/yolo_train or runs/detect/outputs/yolo_train.")
        return
        
    # Target directories
    weights_dest = Path("outputs/weights")
    graphs_dest = Path("outputs/graphs")
    metrics_dest = Path("outputs/metrics")
    
    weights_dest.mkdir(parents=True, exist_ok=True)
    graphs_dest.mkdir(parents=True, exist_ok=True)
    metrics_dest.mkdir(parents=True, exist_ok=True)
    
    # Move/Copy Weights
    best_weights = run_dir / "weights" / "best.pt"
    last_weights = run_dir / "weights" / "last.pt"
    
    if best_weights.exists():
        shutil.copy2(best_weights, weights_dest / "best.pt")
        print(f"Copied best weights to {weights_dest / 'best.pt'}")
    else:
        print("Warning: best.pt weights not found.")
        
    if last_weights.exists():
        shutil.copy2(last_weights, weights_dest / "last.pt")
        print(f"Copied last weights to {weights_dest / 'last.pt'}")
    else:
        print("Warning: last.pt weights not found.")
        
    # Copy metrics, training curves, and validation plots
    # YOLO v8/v11 saves curves with 'Box' prefix for detection tasks
    plot_mappings = {
        "results.png": "results.png",
        "results.csv": "results.csv",
        "confusion_matrix.png": "confusion_matrix.png",
        "confusion_matrix_normalized.png": "confusion_matrix_normalized.png",
        "BoxF1_curve.png": "F1_curve.png",
        "BoxP_curve.png": "P_curve.png",
        "BoxR_curve.png": "R_curve.png",
        "BoxPR_curve.png": "PR_curve.png"
    }
    
    for src_name, dest_name in plot_mappings.items():
        src_file = run_dir / src_name
        if src_file.exists():
            shutil.copy2(src_file, graphs_dest / dest_name)
            # Copy specific performance curves also to metrics directory
            if dest_name in ["confusion_matrix.png", "F1_curve.png", "PR_curve.png", "results.csv"]:
                shutil.copy2(src_file, metrics_dest / dest_name)
            print(f"Copied {src_name} -> outputs/graphs/{dest_name}")
        else:
            print(f"Warning: {src_name} not found in run directory.")
            
    print("Output organisation completed successfully.")

if __name__ == "__main__":
    main()
