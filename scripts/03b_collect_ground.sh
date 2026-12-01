#!/bin/bash
# Ground-level training data for the keyboard-driven ground mode: spawns the ground scout in each generated world
# and teleports it 6-32 m from targets at ground level (labels come from its bounding-box camera).
# usage: 03b_collect_ground.sh [samples_per_world] [seeds...]   (default 200 per world, seeds 1 2 3 4 5)
source /mnt/c/ES-proj/Desert-proj/env.sh
N=${1:-200}; shift
SEEDS=${@:-1 2 3 4 5}
WS=/mnt/c/ES-proj/Desert-proj
cd $WS/scripts
for S in $SEEDS; do
  echo "=== ground data, world seed $S"
  python3 gen_desert.py --seed $S | tail -1
  WORLD=$(python3 -c "import json;print(json.load(open('../worlds/world_info.json'))['world'])")
  cd /tmp
  gz sim -s -r --headless-rendering $WS/worlds/$WORLD.sdf > /tmp/gz_collect.log 2>&1 &
  GZ=$!
  sleep 45
  ros2 run ros_gz_sim create -world $WORLD -file $WS/models/ground_scout/model.sdf -name ground_scout -x -79 -y -91 -z 30 > /tmp/spawn.log 2>&1
  ros2 run ros_gz_bridge parameter_bridge \
    /ground/camera/image@sensor_msgs/msg/Image[gz.msgs.Image \
    /ground/camera/boxes@vision_msgs/msg/Detection2DArray[gz.msgs.AnnotatedAxisAligned2DBox_V \
    /world/$WORLD/set_pose@ros_gz_interfaces/srv/SetEntityPose > /tmp/bridge_collect.log 2>&1 &
  BR=$!
  sleep 4
  timeout 1800 ros2 run camo_ros dataset_node --ros-args -p n_samples:=$N -p tag:=g$S -p neg_fraction:=${NEG:-0.2} \
      -p view:=ground -p entity:=ground_scout -p image_topic:=/ground/camera/image -p box_topic:=/ground/camera/boxes
  kill $BR $GZ 2>/dev/null; sleep 3; pkill -f "gz sim" 2>/dev/null; sleep 2
  cd $WS/scripts
done
echo COLLECT_DONE
