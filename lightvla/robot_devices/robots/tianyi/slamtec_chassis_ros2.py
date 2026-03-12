"""Slamtec chassis ROS 2 driver.

Changelog:
    - 2025-09-25 (Baptiste Xiao): Initialize Slamtec chassis ROS 2 implementation.
"""

from __future__ import annotations

from geometry_msgs.msg import Pose, PoseStamped, Twist
from rclpy.node import Node

from xrocs.utils.logger.logger_loader import logger

# from slamware_ros_sdk.msg import MoveByDirectionRequest

class SlamtecChassisRos2:
    def __init__(self, node: Node) -> None:
        """Initialize the Slamtec chassis ROS 2 driver.

        Args:
            node: ROS 2 node.
        """
        self.node = node
        self._qos_profile = 10

        self._cmd_vel_puber = self.node.create_publisher(Twist, "/cmd_vel", self._qos_profile)
        self._move_base_simple_goal_puber = self.node.create_publisher(PoseStamped, "/move_base_simple/goal", self._qos_profile)
        self._set_pose_puber = self.node.create_publisher(Pose, "/set_pose", self._qos_profile)

        logger.info("Slamtec chassis ROS 2 driver initialized.")

    def set_velocity(self, linear_x: float = 0.0, linear_y: float = 0.0, angular_z: float = 0.0) -> None:
        """Publish velocity command to /cmd_vel topic.

        Args:
            linear_x: Linear velocity in x direction (m/s).
            linear_y: Linear velocity in y direction (m/s).
            angular_z: Angular velocity around z axis (rad/s).
        """
        twist_msg = Twist()
        twist_msg.linear.x = float(linear_x)
        twist_msg.linear.y = float(linear_y)
        twist_msg.linear.z = 0.0
        twist_msg.angular.x = 0.0
        twist_msg.angular.y = 0.0
        twist_msg.angular.z = float(angular_z)

        self._cmd_vel_puber.publish(twist_msg)
        # logger.info(f"Published velocity command: linear=({linear_x}, {linear_y}), angular={angular_z}.") #TODO

    def move_simple_goal(self, x: float, y: float, yaw: float) -> None:
        """Publish a move_base goal to /move_base_simple/goal topic. This will control the chassis
        to navigate to the specified location (with Yaw angle, point-to-point mode).

        Args:
            x: The X position (m).
            y: The Y position (m).
            yaw: The Yaw angle (rad).
        """
        goal_pose = PoseStamped()
        goal_pose.header.stamp = self.node.get_clock().now().to_msg()
        goal_pose.pose.position.x = x
        goal_pose.pose.position.y = y
        goal_pose.pose.orientation.w = yaw

        self._move_base_simple_goal_puber.publish(goal_pose)
        logger.info(f"Published move_base_simple goal: {goal_pose}.")

