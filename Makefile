# CortexNav developer commands. Run `make help` for the list.
#
# Every target runs from the repository root through scripts/verify/in_env.sh, which
# resolves the environment locations (CORTEXNAV_VENV, CORTEXNAV_ROS_PREFIX, CORTEXNAV_HOME:
# the environment, then .env.local, then defaults outside the repository tree) and puts the
# project's Python environment on PATH. Nothing here needs a shell wrapper or an activated
# environment, and all paths are relative, so the checkout may live in a path with spaces.

SHELL := /bin/bash
.DEFAULT_GOAL := help

IN_ENV := bash scripts/verify/in_env.sh

# Extra arguments, for example: make test PYTEST_ARGS="-k fixtures -x"
PYTEST_ARGS ?=
BOOTSTRAP_ARGS ?=
FIXTURES_ARGS ?=
ROBOT_ARGS ?=
SLICER_ARGS ?=
DEMO_ARGS ?=
# The demonstration opens Slicer and RViz when the session has a display. DEMO_ARGS comes
# after this, so DEMO_ARGS=--headless or DEMO_ARGS=--record chooses otherwise.
DEMO_FORM ?= $(if $(DISPLAY),--interactive,--headless)
BENCHMARK_ARGS ?=
VERIFY_ARGS ?=
# quick (a few minutes) or full (every declared case)
BENCHMARK_MODE ?= quick

.PHONY: help bootstrap fixtures lint typecheck test test-integration robot-up test-robot test-system \
	slicer-up test-slicer demo benchmark report verify down

help:
	@echo "CortexNav developer commands"
	@echo ""
	@echo "  make bootstrap         detect prerequisites, build the Python environment and the ROS workspace"
	@echo "  make fixtures          generate the phantom images and tracking sequences, or verify them"
	@echo "  make lint              ruff check and ruff format --check on the whole repository"
	@echo "  make typecheck         mypy on src/"
	@echo "  make test              unit tests (tests/unit)"
	@echo "  make test-integration  service integration tests in the real service process (tests/integration)"
	@echo "  make robot-up          start the robot stack: mock hardware, MoveIt 2, bridge (needs ROS 2 Humble)"
	@echo "  make test-robot        robot stack tests (tests/robot; need ROS 2 Humble)"
	@echo "  make test-system       service, robot stack and demo together (tests/system)"
	@echo "  make slicer-up         start 3D Slicer with the CortexNav module (needs a Slicer binary)"
	@echo "  make test-slicer       tests inside the real 3D Slicer (tests/slicer; need Slicer and Xvfb)"
	@echo "  make demo              the end-to-end demonstration, with Slicer and RViz when a display exists"
	@echo "  make benchmark         benchmark suites; BENCHMARK_MODE=quick (default) or full"
	@echo "  make report            render the reports again from the tables in artifacts/evidence"
	@echo "  make verify            every acceptance level in order: passed, failed or blocked"
	@echo "  make down              stop what this project started (robot stack, Slicer, service)"
	@echo ""
	@echo "Variables: PYTEST_ARGS, BOOTSTRAP_ARGS, FIXTURES_ARGS, ROBOT_ARGS, SLICER_ARGS, DEMO_ARGS,"
	@echo "BENCHMARK_ARGS, VERIFY_ARGS, BENCHMARK_MODE. Locations: CORTEXNAV_VENV, CORTEXNAV_ROS_PREFIX,"
	@echo "CORTEXNAV_HOME and SLICER_BIN, from the environment or .env.local (docs/developer-guide.md)."

bootstrap:
	bash scripts/bootstrap.sh $(BOOTSTRAP_ARGS)

fixtures:
	$(IN_ENV) cortexnav fixtures $(FIXTURES_ARGS)

lint:
	$(IN_ENV) ruff check .
	$(IN_ENV) ruff format --check .

typecheck:
	$(IN_ENV) mypy

test:
	$(IN_ENV) python -m pytest tests/unit $(PYTEST_ARGS)

test-integration:
	$(IN_ENV) python -m pytest tests/integration $(PYTEST_ARGS)

robot-up:
	$(IN_ENV) --no-venv bash scripts/robot_up.sh $(ROBOT_ARGS)

test-robot:
	$(IN_ENV) python -m pytest tests/robot $(PYTEST_ARGS)

test-system:
	$(IN_ENV) python -m pytest tests/system $(PYTEST_ARGS)

slicer-up:
	$(IN_ENV) --no-venv bash scripts/slicer_up.sh --module-path slicer/MRIRobotWorkbench --module MRIRobotWorkbench $(SLICER_ARGS)

test-slicer:
	$(IN_ENV) python -m pytest tests/slicer $(PYTEST_ARGS)

demo:
	$(IN_ENV) cortexnav demo $(DEMO_FORM) $(DEMO_ARGS)

benchmark:
	$(IN_ENV) cortexnav benchmark --$(BENCHMARK_MODE) $(BENCHMARK_ARGS)

report:
	$(IN_ENV) cortexnav report

verify:
	bash scripts/verify.sh $(VERIFY_ARGS)

down:
	bash scripts/down.sh
