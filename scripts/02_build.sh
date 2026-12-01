#!/bin/bash
source /opt/ros/jazzy/setup.bash
cd /mnt/c/ES-proj/Desert-proj
colcon build --symlink-install --base-paths src --build-base ~/desert_build --install-base ~/desert_install 2>&1 | tail -8
