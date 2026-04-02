#!/usr/bin/env python3
"""
Target Pose: green marker spawn and EE orientation computation.
"""
import sys
import os
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(__file__), 'kuka_refuel_ws', 'src',
    'kuka_kr6_gazebo', 'scripts')))
from ik_geometric import rot

# ── Default target (reachable by KUKA KR6 R700) ──────────────────
TARGET_XYZ_DEFAULT = np.array([0.55, 0.30, 0.50])

# EE orientation: tool axis pointing +Y (toward the target)
R_TOOL_INTO_CAR_KUKA = np.array([
    [0.,  0.,  1.],
    [1.,  0.,  0.],
    [0.,  1.,  0.]])

R_TOOL_INTO_CAR_UR5 = np.array([
    [ 0.,  0., -1.],
    [ 0.,  1.,  0.],
    [ 1.,  0.,  0.]])

INLET_SIZE = (0.06, 0.005, 0.06)

# Green marker SDF
TARGET_MARKER_SDF = """<?xml version="1.0" ?>
<sdf version="1.5">
  <model name="refuel_target">
    <static>true</static>
    <link name="link">
      <visual name="vis">
        <geometry><box><size>0.06 0.005 0.06</size></box></geometry>
        <material><ambient>0.0 0.85 0.0 1</ambient><diffuse>0.0 0.90 0.0 1</diffuse></material>
      </visual>
    </link>
  </model>
</sdf>"""


def get_inlet_pose(target_xyz, yaw=0.0, robot="kuka"):
    """Compute EE target position and orientation matrix."""
    R_yaw = rot(np.array([0., 0., 1.]), yaw)
    if robot == "ur5":
        inlet_R = R_yaw @ R_TOOL_INTO_CAR_UR5
    else:
        inlet_R = R_yaw @ R_TOOL_INTO_CAR_KUKA
    return target_xyz.copy(), inlet_R


def get_preapproach_pose(inlet_xyz, inlet_R, standoff=0.08, robot="kuka"):
    """Pull back from the target along the approach normal."""
    if robot == "ur5":
        approach_dir = inlet_R[:, 1]  # UR5 flange Y-axis is the tool axis
    else:
        approach_dir = inlet_R[:, 0]  # KUKA flange X-axis is the tool axis
    preapproach_xyz = inlet_xyz - standoff * approach_dir
    return preapproach_xyz, inlet_R


def spawn_target_marker(target_xyz, ros2_node=None):
    """Spawn a green square marker at the target pose in Gazebo (ROS2).

    Parameters
    ----------
    target_xyz : array-like
        [x, y, z] position for the marker in world frame.
    ros2_node : rclpy.node.Node
        Active rclpy node used to call the /spawn_entity service.
        Callers must pass their node reference; this function does not
        call rclpy.init() or create a node itself.

    ROS1 equivalent: rospy.ServiceProxy('/gazebo/spawn_sdf_model', SpawnModel)
    Deprecated ROS1 version: deprecated/car_model.ros1.py
    """
    import rclpy
    from gazebo_msgs.srv import SpawnEntity
    from geometry_msgs.msg import Pose

    if ros2_node is None:
        print("  [car_model] spawn_target_marker: ros2_node is required in ROS2 mode")
        return

    client = ros2_node.create_client(SpawnEntity, '/spawn_entity')
    if not client.wait_for_service(timeout_sec=5.0):
        print("  [car_model] /spawn_entity service not available")
        return

    req = SpawnEntity.Request()
    req.name = "refuel_target"
    req.xml = TARGET_MARKER_SDF
    req.reference_frame = "world"
    req.initial_pose = Pose()
    req.initial_pose.position.x = float(target_xyz[0])
    req.initial_pose.position.y = float(target_xyz[1])
    req.initial_pose.position.z = float(target_xyz[2])
    req.initial_pose.orientation.w = 1.0

    future = client.call_async(req)
    rclpy.spin_until_future_complete(ros2_node, future)
    try:
        result = future.result()
        if result.success:
            print(f"  Green target marker at [{target_xyz[0]:.2f}, "
                  f"{target_xyz[1]:.2f}, {target_xyz[2]:.2f}]")
        else:
            print(f"  Target marker spawn note: {result.status_message}")
    except Exception as e:
        print(f"  Target marker spawn note: {e}")
