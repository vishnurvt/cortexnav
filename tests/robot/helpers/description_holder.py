"""A ROS 2 node that holds a robot description in its ``robot_description`` parameter.

Used by the backend-identity test: a second HTTP adapter is pointed at this node, which
holds a description that names a hardware plugin other than the mock one. The node does
nothing else; it does not load hardware and connects to nothing.

Run with the ROS environment: ``python3 description_holder.py <urdf file> [node name]``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node


def main() -> int:
    urdf_xml = Path(sys.argv[1]).read_text(encoding="utf-8")
    name = sys.argv[2] if len(sys.argv) > 2 else "altered_description"
    rclpy.init()
    node = Node(name)
    node.declare_parameter("robot_description", urdf_xml)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
