"""Start the service: ``python -m mri_robot_service``.

The configuration comes from the environment (see :mod:`mri_robot_service.config`).

Exit codes: 0 after a clean shutdown, 2 when the configuration cannot be used or another
service holds the home directory, 3 when the application could not start.
"""

from __future__ import annotations

import json
import os
import sys

from mri_robot_core.errors import CortexNavError
from mri_robot_service.app import create_app
from mri_robot_service.config import Settings
from mri_robot_service.logging_setup import configure_logging
from mri_robot_service.server import serve
from mri_robot_service.services import HomeLock

EXIT_CONFIGURATION: int = 2


def main() -> int:
    """Read the settings, start the service and return the process exit code."""
    try:
        settings = Settings.from_env(os.environ)
        # Fail early and plainly when the home is in use; the running service holds the lock.
        probe = HomeLock(settings.lock_path)
        probe.acquire()
        probe.release()
    except CortexNavError as error:
        print(json.dumps({"error": error.to_dict()}), file=sys.stderr)
        return EXIT_CONFIGURATION
    configure_logging(settings.log_level, settings.logs_dir)
    return serve(create_app(settings), settings)


if __name__ == "__main__":
    sys.exit(main())
