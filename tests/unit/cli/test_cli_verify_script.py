"""The status logic of ``scripts/verify.sh``, with real small commands.

The level definitions used here are written into ``tmp_path``; the script itself, its
prerequisite checks and its log are the real ones. Two tests use the repository's own level
definition: the listing, and the Slicer level pointed at a binary that does not exist,
which must be reported as blocked without anything being started.
"""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[3]
VERIFY = REPOSITORY / "scripts" / "verify.sh"

EXIT_PASSED = 0
EXIT_FAILED = 1
EXIT_USAGE = 64
EXIT_BLOCKED = 69

LEVELS = """\
level alpha "Two passing commands"
step true
step bash -c 'echo "hello from alpha"'

level beta "A failing command"
step bash -c 'echo "about to fail"; exit 7'
step bash -c 'echo "never reached"'

level gamma "A missing program"
requires program no-such-program-cortexnav-test
step bash -c 'echo "gamma must not run"'

level delta "A command that reports a missing prerequisite itself"
step bash -c 'echo "blocked: the licence dongle is not plugged in" >&2; exit 69'

level epsilon "A passing command with an argument that has a space"
step bash -c 'printf "%s\\n" "$1"' name 'two words'
"""


@dataclass(frozen=True)
class Run:
    """One run of the script: exit code, terminal output and the log it wrote."""

    code: int
    output: str
    evidence: Path

    @property
    def log(self) -> str:
        return (self.evidence / "verification.log").read_text(encoding="utf-8")

    def level_output(self, level: str) -> str:
        return (self.evidence / "verification" / f"{level}.log").read_text(encoding="utf-8")

    def summary(self) -> dict[str, str]:
        """Level to status, read from the summary table at the end of the log."""
        table = self.log.split("== summary\n")[1].splitlines()[1:]
        rows = [line.split() for line in table if not re.match(r"^[a-z_]+:", line)]
        return {row[0]: row[1] for row in rows if row}


def _verify(tmp_path: Path, *arguments: str, env: dict[str, str] | None = None) -> Run:
    evidence = tmp_path / "evidence"
    done = subprocess.run(
        ["bash", str(VERIFY), "--evidence", str(evidence), *arguments],
        cwd=tmp_path,
        env={**os.environ, **(env or {})},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    return Run(done.returncode, done.stdout + done.stderr, evidence)


@pytest.fixture
def levels(tmp_path: Path) -> Path:
    path = tmp_path / "levels.sh"
    path.write_text(LEVELS, encoding="utf-8", newline="\n")
    return path


def _only(levels: Path, *names: str) -> list[str]:
    arguments = ["--levels", str(levels)]
    for name in names:
        arguments += ["--only", name]
    return arguments


def test_all_passed_exits_with_zero(tmp_path: Path, levels: Path) -> None:
    run = _verify(tmp_path, *_only(levels, "alpha", "epsilon"))
    assert run.code == EXIT_PASSED, run.output
    assert run.summary() == {"alpha": "passed", "epsilon": "passed"}
    assert "passed: 2, failed: 0, blocked: 0" in run.log
    assert "exit_code: 0" in run.log.split("== summary")[1]
    assert run.level_output("alpha") == "hello from alpha\n"
    assert run.level_output("epsilon") == "two words\n"


def test_a_blocked_level_and_no_failure_exits_with_the_blocked_code(
    tmp_path: Path, levels: Path
) -> None:
    run = _verify(tmp_path, *_only(levels, "alpha", "gamma"))
    assert run.code == EXIT_BLOCKED, run.output
    assert run.summary() == {"alpha": "passed", "gamma": "blocked"}
    assert "reason: the program 'no-such-program-cortexnav-test' is not installed" in run.log
    assert "prerequisite: program no-such-program-cortexnav-test: missing" in run.log
    assert run.level_output("gamma") == "", "a blocked level runs none of its commands"
    assert "gamma must not run" not in run.output


def test_a_failure_wins_over_blocked_levels(tmp_path: Path, levels: Path) -> None:
    run = _verify(tmp_path, "--levels", str(levels))
    assert run.code == EXIT_FAILED, run.output
    assert run.summary() == {
        "alpha": "passed",
        "beta": "failed",
        "gamma": "blocked",
        "delta": "blocked",
        "epsilon": "passed",
    }
    assert "passed: 2, failed: 1, blocked: 2" in run.log
    assert "partial_run: no" in run.log
    # A failed command ends its level, and the levels after it still run.
    assert "never reached" not in run.output
    assert run.level_output("beta") == "about to fail\n"
    assert run.level_output("epsilon") == "two words\n"


def test_a_command_exiting_with_69_blocks_its_level_with_its_own_reason(
    tmp_path: Path, levels: Path
) -> None:
    run = _verify(tmp_path, *_only(levels, "delta"))
    assert run.code == EXIT_BLOCKED
    assert run.summary() == {"delta": "blocked"}
    assert "reason: the licence dongle is not plugged in" in run.log


def test_the_log_records_each_exact_command_with_times_exit_code_and_status(
    tmp_path: Path, levels: Path
) -> None:
    run = _verify(tmp_path, *_only(levels, "beta", "epsilon"))
    assert run.code == EXIT_FAILED
    log = run.log
    assert "partial_run: yes (--only beta epsilon)" in log
    beta = log.split("== level: beta")[1].split("== level: epsilon")[0]
    records = [block for block in beta.split("command: ")[1:]]
    assert len(records) == 1, "the second command of a failed level is not run"
    lines = records[0].splitlines()
    assert lines[0] == 'bash -c echo\\ \\"about\\ to\\ fail\\"\\;\\ exit\\ 7'
    fields = dict(line.split(": ", 1) for line in lines[1:] if ": " in line)
    stamp = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z"
    assert re.fullmatch(stamp, fields["start_utc"])
    assert re.fullmatch(stamp, fields["end_utc"])
    assert float(fields["duration_s"]) >= 0.0
    assert fields["exit_code"] == "7"
    assert fields["status"] == "failed"
    assert fields["level_status"] == "failed"
    assert fields["output"] == "verification/beta.log"
    epsilon = log.split("== level: epsilon")[1]
    assert 'command: bash -c printf\\ \\"%s\\\\n\\"\\ \\"\\$1\\" name two\\ words' in epsilon
    assert "exit_code: 0\nstatus: passed" in epsilon
    # The recorded command line is exact: pasted into a shell it does the same thing.
    again = subprocess.run(
        ["bash", "-c", epsilon.split("command: ")[1].splitlines()[0]],
        capture_output=True,
        text=True,
        check=False,
    )
    assert again.stdout == "two words\n"


def test_the_summary_table_is_printed(tmp_path: Path, levels: Path) -> None:
    run = _verify(tmp_path, *_only(levels, "alpha", "gamma"))
    summary = run.output.split("== summary\n")[1]
    assert summary.splitlines()[0].split() == ["level", "status", "seconds", "reason"]
    assert re.search(r"^alpha\s+passed\s+\d+\.\d\s*$", summary, re.MULTILINE)
    assert re.search(r"^gamma\s+blocked\s+\d+\.\d\s+the program ", summary, re.MULTILINE)
    assert f"log: {run.evidence / 'verification.log'}" in run.output


def test_the_evidence_names_neither_the_home_directory_nor_the_checkout_path(
    tmp_path: Path,
) -> None:
    levels = tmp_path / "levels.sh"
    levels.write_text(
        'level paths "Commands that print local paths"\n'
        "requires program no-such-program-cortexnav-test\n"
        'level printed "Commands that print local paths"\n'
        'step bash -c \'echo "home is $HOME/data"; echo "here is $PWD/src"\'\n'
        f"step bash -c 'echo {tmp_path}/file'\n",
        encoding="utf-8",
        newline="\n",
    )
    run = _verify(tmp_path, "--levels", str(levels))
    assert run.code == EXIT_BLOCKED, run.output
    assert run.level_output("printed").splitlines()[:2] == [
        "home is ~/data",
        "here is <repository>/src",
    ]
    written = run.log + run.level_output("printed")
    assert str(Path.home()) not in written
    assert str(REPOSITORY) not in written
    assert os.environ.get("USER", "no-user-name-set") not in written
    assert "/tmp/pytest-of-<user>/" in written or "/tmp/pytest-of-" not in str(tmp_path)


def test_only_keeps_the_order_of_the_definition(tmp_path: Path, levels: Path) -> None:
    run = _verify(tmp_path, *_only(levels, "epsilon", "alpha"))
    assert run.code == EXIT_PASSED
    assert "levels: alpha epsilon" in run.log
    assert list(run.summary()) == ["alpha", "epsilon"]


def test_an_unknown_level_is_a_usage_error_naming_the_levels(tmp_path: Path, levels: Path) -> None:
    run = _verify(tmp_path, *_only(levels, "omega"))
    assert run.code == EXIT_USAGE
    assert "unknown level 'omega'; the levels are: alpha beta gamma delta epsilon" in run.output
    assert not run.evidence.exists()


def test_the_listing_runs_nothing_and_writes_nothing(tmp_path: Path, levels: Path) -> None:
    run = _verify(tmp_path, "--levels", str(levels), "--list")
    assert run.code == 0
    assert not run.evidence.exists()
    assert "hello from alpha" not in run.output
    assert "alpha: Two passing commands" in run.output
    assert "    requires program no-such-program-cortexnav-test: missing (the program" in run.output
    assert run.output.count("    $ ") == 7


def test_the_repository_levels_are_listed_in_the_acceptance_order(tmp_path: Path) -> None:
    run = _verify(tmp_path, "--dry-run")
    assert run.code == 0, run.output
    order = re.findall(r"^([a-z]+): ", run.output, re.MULTILINE)
    assert order == [
        "lint",
        "types",
        "unit",
        "integration",
        "robot",
        "system",
        "slicer",
        "benchmark",
        "demo",
    ]
    for command in (
        "ruff check .",
        "ruff format --check .",
        "mypy",
        "python -m pytest tests/unit",
        "python -m pytest tests/integration",
        "python -m pytest tests/robot",
        "python -m pytest tests/system",
        "python -m pytest tests/slicer",
        "cortexnav benchmark --quick",
        "cortexnav demo",
    ):
        assert f"    $ bash scripts/verify/in_env.sh {command}\n" in run.output, command
    assert not run.evidence.exists()


def test_a_missing_slicer_binary_blocks_the_slicer_level_of_the_repository(
    tmp_path: Path,
) -> None:
    absent = tmp_path / "no-slicer-here" / "Slicer"
    run = _verify(tmp_path, "--only", "slicer", env={"SLICER_BIN": str(absent)})
    assert run.code == EXIT_BLOCKED, run.output
    assert run.summary() == {"slicer": "blocked"}
    assert "reason: Slicer not found: SLICER_BIN is '" in run.log
    assert "no-slicer-here/Slicer', which is not an executable file" in run.log
    assert "prerequisite: slicer: missing" in run.log
    assert "\ncommand: " not in run.log, "nothing of a blocked level is run"
    assert "passed: 0, failed: 0, blocked: 1" in run.log


def test_a_missing_ros_installation_blocks_the_robot_level(tmp_path: Path) -> None:
    run = _verify(
        tmp_path,
        "--only",
        "robot",
        "--only",
        "system",
        env={"CORTEXNAV_ROS_SETUP": str(tmp_path / "ros" / "setup.bash")},
    )
    assert run.code == EXIT_BLOCKED, run.output
    assert run.summary() == {"robot": "blocked", "system": "blocked"}
    assert "reason: ROS 2 Humble not found" in run.log
    assert "\ncommand: " not in run.log


def test_a_level_that_needs_a_command_this_build_lacks_is_blocked(tmp_path: Path) -> None:
    levels = tmp_path / "levels.sh"
    levels.write_text(
        'level later "A command of a later build"\n'
        "requires venv\n"
        "requires cortexnav-command no-such-command\n"
        "step bash scripts/verify/in_env.sh cortexnav no-such-command\n",
        encoding="utf-8",
        newline="\n",
    )
    run = _verify(tmp_path, "--levels", str(levels))
    assert run.code == EXIT_BLOCKED, run.output
    assert "prerequisite: venv: met" in run.log
    assert "reason: this build has no 'cortexnav no-such-command' command yet" in run.log
    assert "\ncommand: " not in run.log


def test_the_repository_demo_level_needs_the_demo_command(tmp_path: Path) -> None:
    run = _verify(tmp_path, "--only", "demo", "--list")
    assert run.code == 0
    assert "    requires cortexnav-command demo: " in run.output
    assert "    $ bash scripts/verify/in_env.sh cortexnav demo\n" in run.output
