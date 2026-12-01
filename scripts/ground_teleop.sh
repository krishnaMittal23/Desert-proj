#!/bin/bash
# keyboard controls for the ground scout (opened in its own window by run_ground.bat)
source /opt/ros/jazzy/setup.bash
cat <<'TXT'
==========================================================
  GROUND SCOUT CONTROLS  (keep THIS window selected)
----------------------------------------------------------
   i : forward        , : backward       k : STOP
   j : turn left      l : turn right
   u / o : forward + turn left / right
   q / z : faster / slower (all)   w / x : faster / slower (speed only)
   Ctrl+C : quit the controls
----------------------------------------------------------
  The scout follows the sand automatically. YOLO boxes
  appear in the "Ground Scout Camera" window.
==========================================================
Waiting 25 s for the simulator to start...
TXT
sleep 25
exec ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -r cmd_vel:=/ground/cmd_vel_teleop -p speed:=2.5 -p turn:=0.7
