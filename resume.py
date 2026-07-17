import os
import shutil
from pathlib import Path
from ultralytics import YOLO

def main():
    print("Resuming YOLO Training Pipeline...")
    
    # 1. Load last checkpoint
    last_checkpoint = Path("runs/detect/outputs/yolo_train/weights/last.pt")
    if not last_checkpoint.exists():
        print(f"Error: Last checkpoint not found at {last_checkpoint}")
        print("Please run train.py first to start training.")
        return
        
    print(f"Loading checkpoint {last_checkpoint}...")
    model = YOLO(last_checkpoint)
    
    # 2. Resume training
    print("Resuming training...")
    try:
        results = model.train(resume=True)
        print("Training finished successfully.")
    except Exception as train_error:
        print(f"Training failed: {train_error}")
        return
        
    # 3. Organise outputs
    print("Organising training outputs...")
    run_dir = Path("runs/detect/outputs/yolo_train")
    if not run_dir.exists():
        run_dir = Path("outputs/yolo_train")
        
    if not run_dir.exists():
        print("Error: Training run directory was not found.")
        return
        
    weights_dest = Path("outputs/weights")
    graphs_dest = Path("outputs/graphs")
    metrics_dest = Path("outputs/metrics")
    
    weights_dest.mkdir(parents=True, exist_ok=True)
    graphs_dest.mkdir(parents=True, exist_ok=True)
    metrics_dest.mkdir(parents=True, exist_ok=True)
    
    best_weights = run_dir / "weights" / "best.pt"
    last_weights = run_dir / "weights" / "last.pt"
    
    if best_weights.exists():
        shutil.copy2(best_weights, weights_dest / "best.pt")
        print(f"Copied best weights to {weights_dest / 'best.pt'}")
    if last_weights.exists():
        shutil.copy2(last_weights, weights_dest / "last.pt")
        print(f"Copied last weights to {weights_dest / 'last.pt'}")
        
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
            if dest_name in ["confusion_matrix.png", "F1_curve.png", "PR_curve.png", "results.csv"]:
                shutil.copy2(src_file, metrics_dest / dest_name)
            print(f"Copied {src_name} -> outputs/graphs/{dest_name}")
            
    print("Output organisation completed successfully.")

if __name__ == "__main__":
    main()
