"""What the suites on real processes share.

* :mod:`.kinematics`: the robot description and where its joints put the pointer, computed
  here with NumPy alone.
* :mod:`.events`: a reader of the service's event stream.
* :mod:`.bench`: the service process and the robot stack of one suite, started, killed and
  stopped here.
* :mod:`.project`: one project driven over HTTP, from import to motion.
"""
