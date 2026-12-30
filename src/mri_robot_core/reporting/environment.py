"""Collects ``environment_manifest.json``: the machine and software a run was made on.

Every fact is read from the system at the time of the call. A fact that cannot be
determined is stored as ``null`` and its dotted path is listed under ``unknown`` with the
reason, for example ``"gpu.name": "nvidia-smi is not installed"``. Nothing is guessed and
no default stands in for a missing fact.

The manifest holds no host name, user name or home directory.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any, Final

from mri_robot_core.clock import MONOTONIC_SOURCE, clock_discipline, utc_now_iso
from mri_robot_core.errors import CortexNavError, ErrorCode

__all__ = [
    "ENVIRONMENT_FILE",
    "ENVIRONMENT_SCHEMA",
    "PYTHON_PACKAGES",
    "ROS_PACKAGES",
    "collect_environment_manifest",
    "read_environment_manifest",
    "write_environment_manifest",
]

ENVIRONMENT_FILE: Final = "environment_manifest.json"
ENVIRONMENT_SCHEMA: Final = "cortexnav.environment_manifest"

PYTHON_PACKAGES: Final[tuple[str, ...]] = (
    "cortexnav",
    "numpy",
    "scipy",
    "SimpleITK",
    "opencv-contrib-python-headless",
    "nibabel",
    "pydicom",
    "pydantic",
    "matplotlib",
    "jinja2",
    "psutil",
    "fastapi",
    "uvicorn",
    "httpx",
    "pytest",
)
"""Distributions whose installed version is recorded."""

ROS_PACKAGES: Final[tuple[str, ...]] = (
    "ros-{distro}-ros-base",
    "ros-{distro}-moveit",
    "ros-{distro}-moveit-core",
    "ros-{distro}-moveit-ros-move-group",
    "ros-{distro}-ros2-control",
    "ros-{distro}-ros2-controllers",
    "ros-{distro}-ur-description",
    "ros-{distro}-ur-moveit-config",
    "ros-{distro}-ur-robot-driver",
    "ros-{distro}-rviz2",
)
"""Debian packages whose version is recorded when a ROS distribution is found."""

_COMMAND_TIMEOUT_S: Final = 20.0


class _Collector:
    """Holds the manifest under construction and the reasons for what is unknown."""

    def __init__(self) -> None:
        self.unknown: dict[str, str] = {}

    def value(self, path: str, value: Any, reason: str) -> Any:
        """Return ``value``; when it is ``None``, record ``reason`` under ``path``."""
        if value is None:
            self.unknown[path] = reason
        return value


def _run(command: Sequence[str], *, cwd: Path | None = None) -> tuple[str | None, str]:
    """Run a command; return its stripped output, or ``None`` and why it has none."""
    executable = shutil.which(command[0])
    if executable is None:
        return None, f"{command[0]} is not installed"
    try:
        done = subprocess.run(
            [executable, *command[1:]],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=_COMMAND_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return None, f"{command[0]} did not answer within {_COMMAND_TIMEOUT_S:g} s"
    except OSError as exc:
        return None, f"{command[0]} could not be run: {type(exc).__name__}"
    if done.returncode != 0:
        lines = (done.stderr or done.stdout).strip().splitlines()
        return None, f"{command[0]} exited with {done.returncode}: {lines[0] if lines else ''}"
    return done.stdout.strip(), ""


def _read_text(path: str) -> tuple[str | None, str]:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace"), ""
    except OSError as exc:
        return None, f"{path} cannot be read: {type(exc).__name__}"


def _os_release() -> tuple[dict[str, str] | None, str]:
    text, reason = _read_text("/etc/os-release")
    if text is None:
        return None, reason
    fields: dict[str, str] = {}
    for line in text.splitlines():
        key, separator, value = line.partition("=")
        if separator and key in ("NAME", "VERSION", "VERSION_ID", "ID"):
            fields[key.lower()] = value.strip().strip('"')
    return (fields, "") if fields else (None, "/etc/os-release names no distribution")


def _wsl() -> tuple[bool | None, str]:
    """Whether the kernel is a Windows Subsystem for Linux kernel, and the evidence."""
    if not sys.platform.startswith("linux"):
        return False, f"platform is {sys.platform}"
    text, reason = _read_text("/proc/version")
    if text is None:
        return None, reason
    return ("microsoft" in text.lower()), text.strip()


def _operating_system(collector: _Collector) -> dict[str, Any]:
    distribution, reason = _os_release()
    wsl, evidence = _wsl()
    return {
        "system": platform.system(),
        "kernel_release": platform.release(),
        "kernel_version": platform.version(),
        "machine": platform.machine(),
        "distribution": collector.value("os.distribution", distribution, reason),
        "wsl": collector.value("os.wsl", wsl, evidence),
        "wsl_evidence": evidence if wsl is not None else None,
    }


def _cpu(collector: _Collector) -> dict[str, Any]:
    model: str | None = None
    reason = "the platform has no /proc/cpuinfo"
    text, read_reason = _read_text("/proc/cpuinfo")
    if text is not None:
        match = re.search(r"^model name\s*:\s*(.+)$", text, flags=re.MULTILINE)
        model = match.group(1).strip() if match else None
        reason = "/proc/cpuinfo has no model name"
    elif sys.platform.startswith("linux"):
        reason = read_reason
    if model is None and platform.processor():
        model = platform.processor()
    physical: int | None = None
    physical_reason = "psutil is not installed"
    try:
        import psutil

        physical = psutil.cpu_count(logical=False)
        physical_reason = "psutil could not determine the physical core count"
    except ImportError:
        pass
    return {
        "model": collector.value("cpu.model", model, reason),
        "logical_threads": collector.value(
            "cpu.logical_threads", os.cpu_count(), "os.cpu_count() returned nothing"
        ),
        "physical_cores": collector.value("cpu.physical_cores", physical, physical_reason),
    }


def _memory(collector: _Collector) -> dict[str, Any]:
    total: int | None = None
    reason = "psutil is not installed"
    try:
        import psutil

        total = int(psutil.virtual_memory().total)
    except ImportError:
        pass
    except OSError as exc:
        reason = f"psutil could not read the memory size: {type(exc).__name__}"
    return {"total_bytes": collector.value("memory.total_bytes", total, reason)}


def _gpu(collector: _Collector) -> dict[str, Any]:
    output, reason = _run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]
    )
    name = driver = memory = None
    if output:
        parts = [part.strip() for part in output.splitlines()[0].split(",")]
        if len(parts) == 3:
            name, driver, memory = parts
        else:
            reason = "nvidia-smi gave an unexpected answer"
    elif output == "":
        reason = "nvidia-smi listed no GPU"
    return {
        "name": collector.value("gpu.name", name, reason),
        "driver_version": collector.value("gpu.driver_version", driver, reason),
        "memory_total": collector.value("gpu.memory_total", memory, reason),
        "used_by_benchmarks": False,
    }


def _packages(collector: _Collector, names: Sequence[str]) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = collector.value(
                f"python.packages.{name}", None, "the distribution is not installed"
            )
    return versions


def _python(collector: _Collector, packages: Sequence[str]) -> dict[str, Any]:
    return {
        "version": platform.python_version(),
        "implementation": platform.python_implementation(),
        "compiler": platform.python_compiler(),
        "virtual_environment": sys.prefix != sys.base_prefix,
        "packages": _packages(collector, packages),
    }


def _ros_distribution() -> tuple[str | None, str]:
    distro = os.environ.get("ROS_DISTRO")
    if distro:
        return distro, ""
    root = Path("/opt/ros")
    try:
        found = sorted(entry.name for entry in root.iterdir() if entry.is_dir())
    except OSError:
        return None, "ROS_DISTRO is not set and /opt/ros does not exist"
    if len(found) == 1:
        return found[0], ""
    if not found:
        return None, "ROS_DISTRO is not set and /opt/ros is empty"
    return None, "ROS_DISTRO is not set and /opt/ros holds several distributions: " + ", ".join(
        found
    )


def _dpkg_installed(names: Sequence[str]) -> tuple[dict[str, str] | None, str]:
    """Versions of the installed Debian packages among ``names``, or ``None`` and why."""
    executable = shutil.which("dpkg-query")
    if executable is None:
        return None, "dpkg-query is not installed"
    try:
        done = subprocess.run(
            [executable, "-W", "-f", "${Package} ${Version} ${db:Status-Abbrev}\n", *names],
            capture_output=True,
            text=True,
            timeout=_COMMAND_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return None, f"dpkg-query did not answer within {_COMMAND_TIMEOUT_S:g} s"
    except OSError as exc:
        return None, f"dpkg-query could not be run: {type(exc).__name__}"
    # A non-zero exit only says that one of the names is unknown; the others are listed.
    installed: dict[str, str] = {}
    for line in done.stdout.splitlines():
        fields = line.split()
        if len(fields) >= 3 and fields[2].startswith("ii"):
            installed[fields[0]] = fields[1]
    return installed, ""


def _ros(collector: _Collector) -> dict[str, Any]:
    distro, reason = _ros_distribution()
    result: dict[str, Any] = {
        "distribution": collector.value("ros.distribution", distro, reason),
        "sourced": bool(os.environ.get("ROS_DISTRO")),
        "packages": {},
    }
    if distro is None:
        return result
    names = [name.format(distro=distro) for name in ROS_PACKAGES]
    installed, failure = _dpkg_installed(names)
    for name in names:
        result["packages"][name] = collector.value(
            f"ros.packages.{name}",
            None if installed is None else installed.get(name),
            failure or "dpkg-query does not list it as installed",
        )
    return result


def _env_file_value(env_file: Path | None, key: str) -> str | None:
    if env_file is None:
        return None
    try:
        lines = env_file.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        name, separator, value = line.strip().partition("=")
        if separator and name.strip() == key and not line.lstrip().startswith("#"):
            return value.strip().strip('"').strip("'") or None
    return None


def _slicer(collector: _Collector, env_file: Path | None) -> dict[str, Any]:
    source = "SLICER_BIN"
    binary = os.environ.get("SLICER_BIN")
    if not binary:
        binary = _env_file_value(env_file, "SLICER_BIN")
        source = ".env.local"
    if not binary:
        reason = "SLICER_BIN is not set in the environment or in .env.local"
        return {
            "version": collector.value("slicer.version", None, reason),
            "version_source": None,
            "binary_configured_by": None,
        }
    path = Path(binary)
    if not path.is_file():
        reason = f"the Slicer binary named by {source} does not exist"
        return {
            "version": collector.value("slicer.version", None, reason),
            "version_source": None,
            "binary_configured_by": source,
        }
    output, reason = _run([str(path), "--version"])
    match = re.search(r"(\d+\.\d+\.\d+)", output or "")
    if match:
        return {
            "version": match.group(1),
            "version_source": "Slicer --version",
            "binary_configured_by": source,
        }
    named = re.search(r"Slicer-(\d+\.\d+\.\d+)", path.parent.name)
    if named:
        return {
            "version": named.group(1),
            "version_source": "name of the installation directory",
            "binary_configured_by": source,
        }
    return {
        "version": collector.value(
            "slicer.version", None, reason or "Slicer --version printed no version number"
        ),
        "version_source": None,
        "binary_configured_by": source,
    }


def _source(collector: _Collector, repository: Path | None) -> dict[str, Any]:
    if repository is None:
        reason = "no repository path was given"
        return {
            "commit": collector.value("source.commit", None, reason),
            "dirty": collector.value("source.dirty", None, reason),
            "changed_paths": None,
        }
    safe = ["git", "-c", f"safe.directory={repository}"]
    commit, commit_reason = _run([*safe, "rev-parse", "HEAD"], cwd=repository)
    status, status_reason = _run([*safe, "status", "--porcelain"], cwd=repository)
    return {
        "commit": collector.value("source.commit", commit, commit_reason),
        "dirty": collector.value(
            "source.dirty", None if status is None else bool(status), status_reason
        ),
        "changed_paths": None if status is None else len(status.splitlines()),
    }


def collect_environment_manifest(
    repository: str | Path | None = None,
    *,
    test_configuration: Mapping[str, Any] | None = None,
    env_file: str | Path | None = None,
    packages: Sequence[str] = PYTHON_PACKAGES,
) -> dict[str, Any]:
    """Collect the environment manifest as a JSON-safe dictionary.

    Parameters
    ----------
    repository:
        The source tree, for the Git commit and whether the tree has uncommitted changes.
        Without it both are recorded as unknown.
    test_configuration:
        What was run: mode, suites, fixture manifest identity, seeds, repetitions. It is
        stored as given.
    env_file:
        An optional ``KEY=value`` file from which ``SLICER_BIN`` is read when the
        environment does not set it. By default ``<repository>/.env.local``.
    packages:
        Python distributions whose versions are recorded from installed metadata.

    The clock section holds the name of the monotonic source and the kernel's rate
    adjustment from :func:`mri_robot_core.clock.clock_discipline`, so a reader can tell
    whether ordinary and raw monotonic time agreed when durations were measured.
    """
    root = None if repository is None else Path(repository)
    if env_file is not None:
        env_path: Path | None = Path(env_file)
    else:
        env_path = None if root is None else root / ".env.local"
    collector = _Collector()
    manifest: dict[str, Any] = {
        "schema": ENVIRONMENT_SCHEMA,
        "schema_version": 1,
        "collected_utc": utc_now_iso(),
        "os": _operating_system(collector),
        "cpu": _cpu(collector),
        "memory": _memory(collector),
        "gpu": _gpu(collector),
        "python": _python(collector, packages),
        "ros": _ros(collector),
        "slicer": _slicer(collector, env_path),
        "source": _source(collector, root),
        "clock": {"monotonic_source": MONOTONIC_SOURCE, "discipline": dict(clock_discipline())},
        "test_configuration": json.loads(json.dumps(dict(test_configuration or {}))),
    }
    discipline = manifest["clock"]["discipline"]
    for key, value in discipline.items():
        collector.value(
            f"clock.discipline.{key}", value, "adjtimex is not available on this platform"
        )
    manifest["unknown"] = dict(sorted(collector.unknown.items()))
    return manifest


def write_environment_manifest(path: str | Path, manifest: Mapping[str, Any]) -> Path:
    """Write the manifest to ``path`` as JSON, replacing the file in one step."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.name}.partial-{os.getpid()}")
    partial.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    partial.replace(target)
    return target


def read_environment_manifest(path: str | Path) -> dict[str, Any]:
    """Read an environment manifest.

    Raises ``CortexNavError(ARTIFACT_MISSING)`` or ``ARTIFACT_CORRUPTED``.
    """
    source = Path(path)
    try:
        document: Any = json.loads(source.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise CortexNavError(
            ErrorCode.ARTIFACT_MISSING,
            f"The environment manifest {source.name} does not exist.",
            f"file:{source.name}",
        ) from None
    except (OSError, ValueError) as exc:
        raise CortexNavError(
            ErrorCode.ARTIFACT_CORRUPTED,
            f"The environment manifest {source.name} cannot be read: {type(exc).__name__}.",
            f"file:{source.name}",
        ) from exc
    if not isinstance(document, dict) or document.get("schema") != ENVIRONMENT_SCHEMA:
        raise CortexNavError(
            ErrorCode.ARTIFACT_CORRUPTED,
            f"{source.name} is not a {ENVIRONMENT_SCHEMA} document.",
            f"file:{source.name}",
        )
    return document
