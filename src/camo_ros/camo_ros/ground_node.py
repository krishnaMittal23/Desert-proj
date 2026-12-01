#!/usr/bin/env python3
"""Ground scout controller: drive a rover across the desert with the keyboard while YOLO watches its camera.

sub : /ground/cmd_vel_teleop (Twist from teleop_twist_keyboard), /ground/odom (Odometry),
      /ground/detections (Detection2DArray from the ground detector)
pub : /ground/cmd_vel (Twist to Gazebo VelocityControl), /ground/status (String for the viewer)

The rover has no physics wheels: like the drone it is moved by velocity commands. This node adds the vertical
velocity that keeps it on the terrain (heightmap lookup with a short look-ahead, so it climbs dunes smoothly),
limits speed and turn rate, and stops it at the edge of the map.
"""
import math, time
import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import String
from vision_msgs.msg import Detection2DArray
from .common import TerrainSampler, quat_to_yaw, CLASS_NAMES, TERRAIN_SIZE


class GroundNode(Node):
    def __init__(self):
        super().__init__("ground_scout")
        P = self.declare_parameter
        P("max_speed", 6.0)          # m/s
        P("max_turn", 1.2)           # rad/s
        P("clearance", 0.03)         # height of the model origin above the sand (m)
        P("edge", TERRAIN_SIZE / 2 - 6)
        P("min_conf", 0.45)          # detections at or above this are announced in the log
        g = lambda k: self.get_parameter(k).value
        self.vmax, self.wmax, self.clear, self.edge, self.min_conf = g("max_speed"), g("max_turn"), g("clearance"), g("edge"), g("min_conf")
        self.terrain = TerrainSampler()
        self.pos, self.yaw = None, 0.0
        self.cmd = Twist()
        self.dets, self.best, self.last_announce = 0, "", 0.0
        self.create_subscription(Twist, "/ground/cmd_vel_teleop", self.on_cmd, 10)
        self.create_subscription(Odometry, "/ground/odom", self.on_odom, 10)
        self.create_subscription(Detection2DArray, "/ground/detections", self.on_det, 5)
        self.pub = self.create_publisher(Twist, "/ground/cmd_vel", 10)
        self.pub_status = self.create_publisher(String, "/ground/status", 2)
        self.create_timer(0.05, self.loop)
        self.create_timer(0.5, self.status)
        self.get_logger().info("ground scout ready: drive with the keyboard window (i = forward, j/l = turn, k = stop)")

    def on_cmd(self, m):
        self.cmd = m

    def on_odom(self, m):
        p = m.pose.pose.position
        self.pos = np.array([p.x, p.y, p.z]); self.yaw = quat_to_yaw(m.pose.pose.orientation)

    def on_det(self, m):
        good = [d for d in m.detections if d.results and d.results[0].hypothesis.score >= 0.35]
        self.dets = len(good)
        if good:
            b = max(good, key=lambda d: d.results[0].hypothesis.score)
            k, s = int(b.results[0].hypothesis.class_id), b.results[0].hypothesis.score
            self.best = f"{CLASS_NAMES[k % 3]} {s:.2f}"
            if s >= self.min_conf and time.time() - self.last_announce > 2.0 and self.pos is not None:
                self.last_announce = time.time()
                self.get_logger().info(f"*** SPOTTED {CLASS_NAMES[k % 3]} (conf {s:.2f}) from ({self.pos[0]:.0f}, {self.pos[1]:.0f})")
        else:
            self.best = ""

    def ground_z(self, x, y):
        # highest sand under the rover and 1.5 m ahead, so it rides over dune crests instead of sinking into them
        hx, hy = math.cos(self.yaw), math.sin(self.yaw)
        return max(self.terrain.z(x + hx * a, y + hy * a) for a in (-1.0, 0.0, 1.5)) + self.clear

    def loop(self):
        if self.pos is None:
            return
        vx = max(-self.vmax, min(self.vmax, self.cmd.linear.x))
        wz = max(-self.wmax, min(self.wmax, self.cmd.angular.z))
        nx, ny = self.pos[0] + math.cos(self.yaw) * vx * 0.5, self.pos[1] + math.sin(self.yaw) * vx * 0.5
        if max(abs(nx), abs(ny)) > self.edge and max(abs(nx), abs(ny)) > max(abs(self.pos[0]), abs(self.pos[1])):
            vx = 0.0                                                      # do not drive off the map
        vz = max(-4.0, min(4.0, 3.0 * (self.ground_z(self.pos[0], self.pos[1]) - self.pos[2])))
        t = Twist(); t.linear.x, t.linear.z, t.angular.z = float(vx), float(vz), float(wz)
        self.pub.publish(t)

    def status(self):
        if self.pos is None:
            return
        hd = (90 - math.degrees(self.yaw)) % 360                           # compass-style heading, 0 = +y (north)
        s = f"GROUND | x {self.pos[0]:5.0f} y {self.pos[1]:5.0f} | speed {self.cmd.linear.x:4.1f} m/s | heading {hd:3.0f} | det {self.dets}"
        if self.best:
            s += f" | {self.best}"
        self.pub_status.publish(String(data=s))


def main():
    rclpy.init(); rclpy.spin(GroundNode()); rclpy.shutdown()


if __name__ == "__main__":
    main()
