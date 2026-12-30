"""Call the launch file's hardware check on a robot description and report the outcome.

Run with the ROS environment: ``python3 check_launch_guard.py <urdf file>``. Prints
``accepted`` when the launch would go on, or ``refused: <reason>`` when it would not.
Exit code 0 in both cases; anything else is an error of this helper.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from ament_index_python.packages import get_package_share_directory


def main() -> int:
    urdf_xml = Path(sys.argv[1]).read_text(encoding="utf-8")
    share = Path(get_package_share_directory("mri_robot_bringup"))
    launch_file = share / "launch" / "robot.launch.py"
    spec = importlib.util.spec_from_file_location("cortexnav_robot_launch", launch_file)
    if spec is None or spec.loader is None:
        print(f"cannot load {launch_file}", file=sys.stderr)
        return 1
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    try:
        module.assert_mock_hardware(urdf_xml)
    except RuntimeError as error:
        print(f"refused: {error}")
        return 0
    print("accepted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
