#!/bin/bash
source /mnt/c/ES-proj/Desert-proj/env.sh
cd /tmp && python3 /mnt/c/ES-proj/Desert-proj/scripts/train_yolo.py ${1:-60} ${2:-yolov8n.pt} ${3:-camo_yolo}
