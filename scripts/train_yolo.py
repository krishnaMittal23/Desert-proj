#!/usr/bin/env python3
"""Fine-tune YOLOv8n on the Gazebo camouflage dataset."""
import os, shutil, sys
from ultralytics import YOLO
WS = os.environ.get("CAMO_WS", "/mnt/c/ES-proj/Desert-proj")
LOCAL = os.path.expanduser("~/camo_data")
epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 60
init = sys.argv[2] if len(sys.argv) > 2 else "yolov8n.pt"        # start weights (e.g. a previous best.pt to fine-tune)
run = sys.argv[3] if len(sys.argv) > 3 else "camo_yolo"          # output folder under runs/
if os.path.exists(LOCAL): shutil.rmtree(LOCAL)
shutil.copytree(os.path.join(WS, "dataset"), LOCAL)
open(os.path.join(LOCAL, "data.yaml"), "w").write(
    f"path: {LOCAL}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n  1: vehicle/tent\n  2: animal\n")
m = YOLO(init)
m.train(data=os.path.join(LOCAL, "data.yaml"), epochs=epochs, imgsz=800, batch=8, device=0, workers=2,
        project=os.path.join(WS, "runs"), name=run, exist_ok=True, patience=20,
        degrees=0, flipud=0.5, fliplr=0.5, mosaic=1.0, hsv_h=0.015, hsv_s=0.5, hsv_v=0.3, plots=True)
r = m.val()
print("mAP50", r.box.map50, "mAP50-95", r.box.map)
