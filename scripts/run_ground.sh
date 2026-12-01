#!/bin/bash
# usage: run_ground.sh [mode=yolo|baseline] [seed=42]   (used by run_ground.bat)
source /mnt/c/ES-proj/Desert-proj/env.sh
MODE=${1:-yolo}; SEED=${2:-42}
cd /mnt/c/ES-proj/Desert-proj/scripts
if [ "$(python3 -c "import json;print(json.load(open('../worlds/targets.json')).get('seed'))" 2>/dev/null)" != "$SEED" ] \
   || [ ! -f ../worlds/desert.sdf ]; then
  python3 gen_desert.py --seed $SEED
fi
cd /tmp && ros2 launch camo_ros ground.launch.py mode:=$MODE
