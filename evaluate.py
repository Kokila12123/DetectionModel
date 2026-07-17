import json
from pathlib import Path
from ultralytics import YOLO

def main():
    print("Initializing YOLO Evaluation Pipeline...")
    
    # 1. Check weights and dataset
    weights_path = Path("outputs/weights/best.pt")
    data_yaml = Path("dataset/processed/data.yaml")
    
    if not weights_path.exists():
        print(f"Error: Trained model weights not found at {weights_path}.")
        print("Please train the model first by running 'python train.py'.")
        return
        
    if not data_yaml.exists():
        print(f"Error: Processed dataset configuration not found at {data_yaml}.")
        return
        
    # 2. Load trained model
    print(f"Loading best model weights from {weights_path}...")
    try:
        model = YOLO(weights_path)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        return
        
    # 3. Run validation
    print("Evaluating model on validation dataset split...")
    try:
        metrics = model.val(
            data=str(data_yaml.resolve()).replace("\\", "/"),
            project="outputs",
            name="yolo_eval",
            exist_ok=True
        )
        print("Evaluation run completed.")
    except Exception as eval_error:
        print(f"Evaluation failed: {eval_error}")
        return
        
    # 4. Extract and Save Metrics
    print("Extracting and saving evaluation metrics...")
    
    metrics_dest = Path("outputs/metrics")
    metrics_dest.mkdir(parents=True, exist_ok=True)
    
    # Extract overall metrics
    # Note: Ultralytics metrics objects store maps and other statistics
    try:
        summary = {
            "fitness": float(metrics.fitness) if hasattr(metrics, "fitness") else None,
            "mean_results": {
                "precision": float(metrics.results_dict.get("metrics/precision(B)", 0)),
                "recall": float(metrics.results_dict.get("metrics/recall(B)", 0)),
                "mAP50": float(metrics.results_dict.get("metrics/mAP50(B)", 0)),
                "mAP50_95": float(metrics.results_dict.get("metrics/mAP50-95(B)", 0))
            },
            "per_class_AP": {}
        }
        
        # Calculate F1 score
        precision = summary["mean_results"]["precision"]
        recall = summary["mean_results"]["recall"]
        if precision + recall > 0:
            summary["mean_results"]["f1_score"] = 2 * (precision * recall) / (precision + recall)
        else:
            summary["mean_results"]["f1_score"] = 0.0
            
        # Get class mappings to resolve names
        names = model.names
        
        # Per class metrics
        for i, class_name in names.items():
            # Align with ap_class_index since some classes might be absent from evaluation
            if hasattr(metrics, "ap_class_index") and i in metrics.ap_class_index:
                ap_idx = list(metrics.ap_class_index).index(i)
                class_ap50 = float(metrics.box.ap50[ap_idx]) if ap_idx < len(metrics.box.ap50) else 0.0
                class_ap = float(metrics.box.ap[ap_idx]) if ap_idx < len(metrics.box.ap) else 0.0
            else:
                class_ap50 = 0.0
                class_ap = 0.0
                
            summary["per_class_AP"][class_name] = {
                "AP50": class_ap50,
                "AP50_95": class_ap
            }
            
        # Save summary JSON
        summary_path = metrics_dest / "metrics_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=4)
            
        print(f"Metrics summary written to {summary_path.resolve()}")
        
        # Print metrics to console
        print("\n" + "="*40)
        print(" EVALUATION RESULTS SUMMARY")
        print("="*40)
        print(f"Precision:    {precision:.4f}")
        print(f"Recall:       {recall:.4f}")
        print(f"F1 Score:     {summary['mean_results']['f1_score']:.4f}")
        print(f"mAP@0.5:      {summary['mean_results']['mAP50']:.4f}")
        print(f"mAP@0.5:0.95: {summary['mean_results']['mAP50_95']:.4f}")
        print("-"*40)
        print("Per-Class AP@0.5:")
        for name, class_metrics in summary["per_class_AP"].items():
            print(f"  {name:18}: {class_metrics['AP50']:.4f}")
        print("="*40)
        
    except Exception as parse_error:
        print(f"Warning: Failed to extract structured metrics JSON: {parse_error}")
        
    # Copy created confusion matrix and curves to metrics directory
    eval_dir = Path("outputs/yolo_eval")
    if not eval_dir.exists():
        eval_dir = Path("runs/detect/outputs/yolo_eval")
        
    if eval_dir.exists():
        import shutil
        plot_mappings = {
            "confusion_matrix.png": "confusion_matrix.png",
            "confusion_matrix_normalized.png": "confusion_matrix_normalized.png",
            "BoxF1_curve.png": "F1_curve.png",
            "BoxP_curve.png": "P_curve.png",
            "BoxR_curve.png": "R_curve.png",
            "BoxPR_curve.png": "PR_curve.png"
        }
        for src_name, dest_name in plot_mappings.items():
            src = eval_dir / src_name
            if src.exists():
                shutil.copy2(src, metrics_dest / dest_name)
                shutil.copy2(src, Path("outputs/graphs") / dest_name)
        print("Evaluation plots copied to outputs/metrics/ and outputs/graphs/")

if __name__ == "__main__":
    main()
