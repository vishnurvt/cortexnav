"""The fifteen failure scenarios, injected into the running system.

Each scenario is declared before anything runs: what is injected, and the exact outcome it
must lead to. :data:`SCENARIOS` holds the declarations in order. A scenario with several
ways to go wrong lists each as a variant.

* :mod:`.stage`: what a scenario works with, how it is declared, and how one is judged;
* :mod:`.imaging`: scenarios 1 to 8, about files, points and registrations;
* :mod:`.motion`: scenarios 9 to 12, about tracking, stale plans and planning;
* :mod:`.outage`: scenarios 13 to 15, about processes and files that go away.
"""

from benchmarks.failures.imaging import IMAGING
from benchmarks.failures.motion import MOTION
from benchmarks.failures.outage import OUTAGE

__all__ = ["SCENARIOS"]

SCENARIOS = (*IMAGING, *MOTION, *OUTAGE)
