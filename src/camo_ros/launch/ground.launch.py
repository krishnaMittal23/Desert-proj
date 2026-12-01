"""Ground mode: drive a scout rover through the desert with the keyboard while YOLO detects targets on its camera.

  ros2 launch camo_ros ground.launch.py [mode:=yolo|baseline] [gui:=true] [viewer:=true] [conf:=0.30]
  keyboard (separate terminal):
  ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -r cmd_vel:=/ground/cmd_vel_teleop
"""
import os, json
import numpy as np
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, TimerAction
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

WS = os.environ.get("CAMO_WS", "/mnt/c/ES-proj/Desert-proj")
INFO = json.load(open(os.path.join(WS, "worlds", "world_info.json")))
SPAWN = (-79.0, -91.0, 0.78)            # beside the helipad, facing into the desert (north-east)


def terrain_z(x, y):
    h = np.load(os.path.join(WS, "models", INFO["terrain_dir"], "textures", "heightmap.npy"))
    n, S = h.shape[0], float(INFO["size"])
    i = int(round((0.5 - y / S) * (n - 1))); j = int(round((x / S + 0.5) * (n - 1)))
    return float(h[i, j]) * float(INFO["height"])


BRIDGE = [
    "/ground/camera/image@sensor_msgs/msg/Image[gz.msgs.Image",
    "/ground/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry",
    "/ground/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
    "/camo/image_annotated@sensor_msgs/msg/Image]gz.msgs.Image",     # Gazebo's "AI detections (live)" panel
]


def generate_launch_description():
    a = lambda n, d: DeclareLaunchArgument(n, default_value=d)
    world = os.path.join(WS, "worlds", INFO["sdf"])
    sdf = os.path.join(WS, "models", "ground_scout", "model.sdf")
    z0 = terrain_z(SPAWN[0], SPAWN[1]) + 0.1
    return LaunchDescription([
        a("mode", "yolo"), a("gui", "true"), a("viewer", "true"), a("conf", "0.30"),
        ExecuteProcess(cmd=["gz", "sim", "-r", world], output="screen", condition=IfCondition(LaunchConfiguration("gui"))),
        ExecuteProcess(cmd=["gz", "sim", "-s", "-r", "--headless-rendering", world], output="screen",
                       condition=UnlessCondition(LaunchConfiguration("gui"))),
        Node(package="ros_gz_bridge", executable="parameter_bridge", arguments=BRIDGE, output="log"),
        TimerAction(period=6.0, actions=[
            Node(package="ros_gz_sim", executable="create", output="screen",
                 arguments=["-world", INFO["world"], "-file", sdf, "-name", "ground_scout",
                            "-x", str(SPAWN[0]), "-y", str(SPAWN[1]), "-z", f"{z0:.2f}", "-Y", str(SPAWN[2])])]),
        TimerAction(period=9.0, actions=[
            Node(package="camo_ros", executable="ground_node", output="screen"),
            Node(package="camo_ros", executable="detector_node", name="ground_detector", output="screen",
                 parameters=[{"mode": LaunchConfiguration("mode"), "conf": LaunchConfiguration("conf"),
                              "image_topic": "/ground/camera/image", "det_topic": "/ground/detections",
                              "annotated_topic": "/camo/image_annotated"}]),
            Node(package="camo_ros", executable="viewer_node", name="ground_viewer", output="log",
                 parameters=[{"image_topic": "/camo/image_annotated", "status_topic": "/ground/status",
                              "title": "Camouflage Detection - Ground Scout Camera"}],
                 condition=IfCondition(LaunchConfiguration("viewer"))),
        ]),
        TimerAction(period=12.0, actions=[
            ExecuteProcess(cmd=["bash", os.path.join(WS, "scripts", "follow_cam.sh"), "ground_scout", "-9", "4"],
                           output="screen", condition=IfCondition(LaunchConfiguration("gui")))]),
    ])
