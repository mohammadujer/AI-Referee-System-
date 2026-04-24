# notebooks/train_yolov8.py
# ============================================================
#  AI Referee System — YOLOv8 Training Script
#  Run cell-by-cell in Google Colab
# ============================================================
#
# This script is formatted as a Python file with section comments.
# In Colab, paste each section into a separate cell.
#
# WHAT YOU'LL DO:
#   1. Mount Google Drive
#   2. Install dependencies
#   3. Download a football dataset from Roboflow
#   4. Train YOLOv8 for 50 epochs
#   5. Evaluate the model
#   6. Download your trained weights
#
# ESTIMATED TIME: ~30-60 minutes on a T4 GPU (free Colab tier)
# REQUIRED: Enable GPU in Colab → Runtime → Change runtime type → T4 GPU
# ============================================================


# ─────────────────────────────────────────────────────────────────────────────
# CELL 1: Check GPU and mount Drive
# ─────────────────────────────────────────────────────────────────────────────
import subprocess
result = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
print(result.stdout if result.returncode == 0 else "⚠️ No GPU found! Go to Runtime > Change runtime type > T4 GPU")

from google.colab import drive
drive.mount('/content/drive')
print("✅ Drive mounted at /content/drive")


# ─────────────────────────────────────────────────────────────────────────────
# CELL 2: Install dependencies
# ─────────────────────────────────────────────────────────────────────────────
# Run these shell commands in Colab (prefix with !)
# !pip install ultralytics roboflow supervision -q

# In a .py file we use subprocess:
import subprocess, sys

packages = ["ultralytics", "roboflow", "supervision"]
for pkg in packages:
    subprocess.run([sys.executable, "-m", "pip", "install", pkg, "-q"])
    print(f"✅ Installed {pkg}")

import ultralytics
ultralytics.checks()  # Prints system info and confirms CUDA is working


# ─────────────────────────────────────────────────────────────────────────────
# CELL 3: Download dataset from Roboflow
# ─────────────────────────────────────────────────────────────────────────────
#
# OPTION A: Use the DFL Bundesliga Ball Detection dataset (recommended)
# https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc
#
# Sign up at roboflow.com (free), get your API key, then run:
#
#   from roboflow import Roboflow
#   rf = Roboflow(api_key="YOUR_API_KEY")
#   project = rf.workspace("roboflow-jvuqo").project("football-players-detection-3zvbc")
#   dataset = project.version(1).download("yolov8")
#
# OR OPTION B: Use a local dataset you've annotated yourself (see ANNOTATING section below)
#
# ─────────────────────────────────────────────────────────────────────────────
# ANNOTATING YOUR OWN DATA (beginner guide):
# ─────────────────────────────────────────────────────────────────────────────
#
# Step 1: Record or download a football match video
# Step 2: Extract frames using this code:

import cv2, os

def extract_frames(video_path: str, output_dir: str, every_n: int = 10):
    """
    Extract every Nth frame from a video for annotation.
    
    Args:
        video_path: Input video file
        output_dir: Where to save frames
        every_n: Extract 1 frame every N frames (reduce dataset size)
    """
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % every_n == 0:
            filename = f"frame_{saved_count:05d}.jpg"
            cv2.imwrite(os.path.join(output_dir, filename), frame,
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
            saved_count += 1

        frame_count += 1

    cap.release()
    print(f"Saved {saved_count} frames to {output_dir}")

# Usage:
# extract_frames("match.mp4", "frames/", every_n=15)

# Step 3: Go to https://roboflow.com → Create project → Upload frames → Annotate
#   - Draw bounding boxes around: ball, players, referee, goalkeeper
#   - Export as "YOLOv8" format → Download to Colab


# ─────────────────────────────────────────────────────────────────────────────
# CELL 4: Configure training
# ─────────────────────────────────────────────────────────────────────────────
import yaml, os

# This is your dataset.yaml — edit paths to match where Roboflow saved your data
DATASET_YAML = "/content/football-players-detection-3zvbc-1/data.yaml"

# Training hyperparameters
TRAIN_CONFIG = {
    "model":     "yolov8n.pt",   # Start from pretrained YOLOv8 nano
                                   # Options: yolov8n (fastest) → yolov8s → yolov8m → yolov8l
    "data":      DATASET_YAML,
    "epochs":    50,               # 50 epochs is a good starting point
    "imgsz":     640,              # Input image size (must be multiple of 32)
    "batch":     16,               # Reduce to 8 if you get CUDA out-of-memory errors
    "lr0":       0.01,             # Initial learning rate
    "patience":  15,               # Stop early if validation loss doesn't improve
    "project":   "/content/runs", # Where to save results
    "name":      "football_referee",
    "device":    0,                # 0 = first GPU, 'cpu' for CPU
    "workers":   2,
    "save":      True,
    "plots":     True,             # Save training plots (loss curves, PR curve)
    "val":       True,
    "augment":   True,             # Use data augmentation (mosaic, flips, etc.)
    "degrees":   5.0,              # Rotation augmentation (degrees)
    "translate": 0.1,
    "scale":     0.3,
    "fliplr":    0.5,              # Horizontal flip probability
    "hsv_h":     0.015,            # Hue augmentation
    "hsv_s":     0.5,
    "hsv_v":     0.3,
}

print("Training config:")
for k, v in TRAIN_CONFIG.items():
    print(f"  {k}: {v}")


# ─────────────────────────────────────────────────────────────────────────────
# CELL 5: Train the model
# ─────────────────────────────────────────────────────────────────────────────
from ultralytics import YOLO

# Load pretrained YOLOv8 nano (downloads ~6MB if not cached)
model = YOLO(TRAIN_CONFIG["model"])

print("🚀 Starting training...")
print("📊 Watch the training progress below. Key metrics:")
print("   - box_loss: How well bounding boxes are predicted")
print("   - cls_loss: How well classes (ball/player/ref) are predicted")
print("   - dfl_loss: Distribution focal loss (box regression quality)")
print("   - mAP50: Mean Average Precision at IoU=0.5 (higher is better)")
print()

results = model.train(
    data=TRAIN_CONFIG["data"],
    epochs=TRAIN_CONFIG["epochs"],
    imgsz=TRAIN_CONFIG["imgsz"],
    batch=TRAIN_CONFIG["batch"],
    lr0=TRAIN_CONFIG["lr0"],
    patience=TRAIN_CONFIG["patience"],
    project=TRAIN_CONFIG["project"],
    name=TRAIN_CONFIG["name"],
    device=TRAIN_CONFIG["device"],
    workers=TRAIN_CONFIG["workers"],
    save=True,
    plots=True,
    augment=TRAIN_CONFIG["augment"],
    degrees=TRAIN_CONFIG["degrees"],
    translate=TRAIN_CONFIG["translate"],
    scale=TRAIN_CONFIG["scale"],
    fliplr=TRAIN_CONFIG["fliplr"],
    hsv_h=TRAIN_CONFIG["hsv_h"],
    hsv_s=TRAIN_CONFIG["hsv_s"],
    hsv_v=TRAIN_CONFIG["hsv_v"],
)

print("\n✅ Training complete!")
print(f"Best weights saved at: {results.save_dir}/weights/best.pt")


# ─────────────────────────────────────────────────────────────────────────────
# CELL 6: Evaluate the model
# ─────────────────────────────────────────────────────────────────────────────
# Load the BEST checkpoint (not last) for evaluation
best_weights = f"{TRAIN_CONFIG['project']}/{TRAIN_CONFIG['name']}/weights/best.pt"
eval_model = YOLO(best_weights)

# Run validation on the val split
val_results = eval_model.val(data=DATASET_YAML, device=0)

print("\n📊 Validation Results:")
print(f"  mAP50:    {val_results.box.map50:.4f}  (target: > 0.75)")
print(f"  mAP50-95: {val_results.box.map:.4f}")
print(f"  Precision: {val_results.box.mp:.4f}")
print(f"  Recall:    {val_results.box.mr:.4f}")

# Per-class results
print("\nPer-class mAP50:")
class_names = ["ball", "player", "referee", "goalkeeper"]
for i, name in enumerate(class_names):
    if i < len(val_results.box.maps):
        print(f"  {name}: {val_results.box.maps[i]:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# CELL 7: Test inference on a sample frame
# ─────────────────────────────────────────────────────────────────────────────
import cv2
from IPython.display import Image as IPImage, display
import numpy as np

# Path to a test image (use any football image)
test_image = "/content/sample_frame.jpg"  # Upload a frame from your video

if os.path.exists(test_image):
    test_results = eval_model(test_image, conf=0.4, iou=0.45)
    annotated = test_results[0].plot()  # YOLOv8 built-in visualization
    
    # Save and display
    cv2.imwrite("/content/test_output.jpg", annotated)
    display(IPImage("/content/test_output.jpg"))
    print(f"Detected {len(test_results[0].boxes)} objects")
else:
    print(f"Test image not found at {test_image}")
    print("Upload a frame with: from google.colab import files; files.upload()")


# ─────────────────────────────────────────────────────────────────────────────
# CELL 8: Copy weights to Google Drive (so you don't lose them!)
# ─────────────────────────────────────────────────────────────────────────────
import shutil

drive_save_dir = "/content/drive/MyDrive/ai_referee_models/"
os.makedirs(drive_save_dir, exist_ok=True)

# Copy best weights
src_weights = f"{TRAIN_CONFIG['project']}/{TRAIN_CONFIG['name']}/weights/best.pt"
dst_weights = os.path.join(drive_save_dir, "best.pt")
shutil.copy2(src_weights, dst_weights)

print(f"✅ Weights saved to Google Drive: {dst_weights}")
print("   Download from Drive and put in your project's models/ folder")


# ─────────────────────────────────────────────────────────────────────────────
# CELL 9 (Optional): Run full video inference in Colab
# ─────────────────────────────────────────────────────────────────────────────
# Upload your video to Colab, then run inference directly with YOLOv8:

def run_video_inference_colab(video_path: str, weights_path: str, output_path: str):
    """
    Quick video inference using YOLOv8's built-in tracking.
    This is simpler than our full pipeline — use it for quick testing in Colab.
    """
    from ultralytics import YOLO
    model = YOLO(weights_path)

    # YOLOv8's built-in track mode uses ByteTrack automatically
    results = model.track(
        source=video_path,
        save=True,
        conf=0.4,
        iou=0.45,
        tracker="bytetrack.yaml",
        project="/content/colab_outputs",
        name="tracked_video",
        device=0,
        stream=True  # Stream results instead of loading all into memory
    )

    # Iterate to trigger processing (generator-based)
    frame_count = 0
    for r in results:
        frame_count += 1
        if frame_count % 100 == 0:
            print(f"  Processed {frame_count} frames...")

    print(f"✅ Done! Output saved to /content/colab_outputs/tracked_video/")

# Usage:
# from google.colab import files
# files.upload()  # Upload your video
# run_video_inference_colab("match_clip.mp4", best_weights, "output.mp4")
