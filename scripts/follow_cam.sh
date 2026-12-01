#!/bin/bash
# make the Gazebo GUI chase-cam follow a model (retries until the GUI is up)
# usage: follow_cam.sh [model=camo_drone] [offset_x=-14] [offset_z=8]
source /mnt/c/ES-proj/Desert-proj/env.sh
TARGET=${1:-camo_drone}; OX=${2:--14}; OZ=${3:-8}
for i in $(seq 1 30); do
  gz service -s /gui/follow --reqtype gz.msgs.StringMsg --reptype gz.msgs.Boolean --timeout 2000 --req "data: \"$TARGET\"" 2>/dev/null | grep -q true && break
  sleep 3
done
gz service -s /gui/follow/offset --reqtype gz.msgs.Vector3d --reptype gz.msgs.Boolean --timeout 2000 --req "x: $OX, y: 0, z: $OZ" 2>/dev/null
echo CHASE_CAM_READY
