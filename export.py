import shutil
from pathlib import Path
from ultralytics import YOLO

def main():
    print("Initializing YOLO Model Export Pipeline...")
    
    # 1. Verify weights exist
    weights_path = Path("outputs/weights/best.pt")
    if not weights_path.exists():
        print(f"Error: Trained model weights not found at {weights_path}.")
        print("Please train the model first by running 'python train.py'.")
        return
        
    export_dest = Path("outputs/exported")
    export_dest.mkdir(parents=True, exist_ok=True)
    
    # 2. Load model
    print(f"Loading best weights from {weights_path}...")
    try:
        model = YOLO(weights_path)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        return
        
    # 3. Export to ONNX
    print("\n--- Exporting to ONNX ---")
    try:
        # Export the model
        onnx_file = model.export(format="onnx", simplify=True)
        print(f"ONNX export completed: {onnx_file}")
        
        # Verify and move to destination
        src_onnx = Path(onnx_file)
        if src_onnx.exists():
            dest_onnx = export_dest / src_onnx.name
            shutil.copy2(src_onnx, dest_onnx)
            print(f"Successfully moved ONNX model to {dest_onnx.resolve()}")
    except Exception as onnx_error:
        print(f"Failed to export to ONNX: {onnx_error}")
        
    # 4. Export to TensorFlow Lite (TFLite)
    print("\n--- Exporting to TensorFlow Lite (TFLite) ---")
    try:
        onnx_file = export_dest / "best.onnx"
        if not onnx_file.exists():
            print(f"Error: ONNX model not found at {onnx_file}. TFLite conversion requires ONNX model.")
            return
        import sys
        import subprocess
        
        # Resolve onnx2tf executable path relative to sys.prefix
        onnx2tf_exe = Path(sys.prefix) / "Scripts" / "onnx2tf.exe" if sys.platform.startswith("win") else Path(sys.prefix) / "bin" / "onnx2tf"
        if not onnx2tf_exe.exists():
            onnx2tf_exe = "onnx2tf" # Fallback to system path
            
        tflite_temp_dir = export_dest / "tflite_temp"
        tflite_temp_dir.mkdir(parents=True, exist_ok=True)
        
        # Run onnx2tf CLI command
        cmd = [
            str(onnx2tf_exe),
            "-i", str(onnx_file.resolve()),
            "-o", str(tflite_temp_dir.resolve())
        ]
        
        print(f"Running command: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            print("onnx2tf conversion completed successfully.")
            # Copy converted float32 and float16 tflite files to target destination
            tflite_32 = tflite_temp_dir / "best_float32.tflite"
            tflite_16 = tflite_temp_dir / "best_float16.tflite"
            
            if tflite_32.exists():
                shutil.copy2(tflite_32, export_dest / "best_float32.tflite")
                print(f"Successfully copied float32 TFLite model to {export_dest / 'best_float32.tflite'}")
            if tflite_16.exists():
                shutil.copy2(tflite_16, export_dest / "best_float16.tflite")
                print(f"Successfully copied float16 TFLite model to {export_dest / 'best_float16.tflite'}")
                
            # Clean up temp folder
            shutil.rmtree(tflite_temp_dir)
        else:
            print(f"onnx2tf conversion failed: {result.stderr}")
            # Try fallback to standard TFLite export via Ultralytics if on Linux/macOS
            print("Falling back to Ultralytics built-in export...")
            tflite_file = model.export(format="tflite", imgsz=640, int8=False)
            print(f"Ultralytics TFLite export completed: {tflite_file}")
            src_tflite = Path(tflite_file)
            if src_tflite.exists():
                shutil.copy2(src_tflite, export_dest / "best.tflite")
                print(f"Successfully copied TFLite model to {export_dest / 'best.tflite'}")
                
    except Exception as tflite_error:
        print(f"Failed to export to TFLite: {tflite_error}")
        print("Please check if TensorFlow and onnx2tf are correctly installed in your python environment.")

if __name__ == "__main__":
    main()
