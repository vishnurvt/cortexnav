#!/usr/bin/env bash
# The acceptance levels of `make verify`, in the order they run. Sourced by scripts/verify.sh.
#
#   level ID "Title"       starts a level
#   requires KIND [ARG]    a prerequisite; when it is missing the level is blocked, not run
#   step COMMAND [ARGS]    a command of the level, run from the repository root
#
# Prerequisite kinds: venv, ros, workspace, slicer, program NAME, cortexnav-command NAME.
# A step that exits with 69 reports a missing prerequisite itself and blocks the level too.

IN_ENV=(bash scripts/verify/in_env.sh)

level lint "Lint and format (ruff)"
requires venv
step "${IN_ENV[@]}" ruff check .
step "${IN_ENV[@]}" ruff format --check .

level types "Static types (mypy)"
requires venv
step "${IN_ENV[@]}" mypy

level unit "Unit tests (tests/unit)"
requires venv
step "${IN_ENV[@]}" python -m pytest tests/unit

level integration "Service integration tests (tests/integration)"
requires venv
step "${IN_ENV[@]}" python -m pytest tests/integration

level robot "Robot stack tests (tests/robot)"
requires venv
requires ros
requires workspace
step bash scripts/robot/unit_tests.sh
step "${IN_ENV[@]}" python -m pytest tests/robot

level system "System tests (tests/system)"
requires venv
requires ros
requires workspace
step "${IN_ENV[@]}" python -m pytest tests/system

level slicer "3D Slicer tests (tests/slicer)"
requires venv
requires slicer
requires program Xvfb
step "${IN_ENV[@]}" python -m pytest tests/slicer

level benchmark "Quick benchmark subset"
requires venv
step "${IN_ENV[@]}" cortexnav benchmark --quick

level demo "End-to-end demonstration"
requires venv
requires cortexnav-command demo
step "${IN_ENV[@]}" cortexnav demo
