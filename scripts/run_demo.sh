#!/bin/bash
# usage: run_demo.sh [mode=yolo|baseline] [seed=42] [rviz]
#   RViz is off by default (it halves the detector frame rate on a laptop GPU); pass "rviz" to open it
source /mnt/c/ES-proj/Desert-proj/env.sh
MODE=${1:-yolo}; SEED=${2:-42}
RVIZ=false; [ "$3" = "rviz" ] && RVIZ=true
cd /mnt/c/ES-proj/Desert-proj/scripts
if [ "$(python3 -c "import json;print(json.load(open('../worlds/targets.json')).get('seed'))" 2>/dev/null)" != "$SEED" ] \
   || [ ! -f ../worlds/forest.sdf ]; then
  python3 gen_desert.py --seed $SEED
fi
cd /tmp && ros2 launch camo_ros demo.launch.py gui:=true rviz:=$RVIZ mode:=$MODE
