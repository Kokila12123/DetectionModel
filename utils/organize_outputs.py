import shutil
from pathlib import Path

def main():
    print("Reorganising training outputs...")
    
    # Actual source directory where Ultralytics saved everything
    # (since project='outputs' WDDM prefix is runs/detect/outputs/yolo_train)
    run_dir = Path("runs/detect/outputs/yolo_train")
    if not run_dir.exists():
        print(f"Error: Source directory {run_dir} does not exist.")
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
        print(f"Successfully copied best.pt to {weights_dest / 'best.pt'}")
    else:
        print("Warning: best.pt weights not found.")
        
    if last_weights.exists():
        shutil.copy2(last_weights, weights_dest / "last.pt")
        print(f"Successfully copied last.pt to {weights_dest / 'last.pt'}")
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
            
    print("Reorganisation completed successfully!")

if __name__ == "__main__":
    main()
