#!/usr/bin/env bash
# Run a command with ROS 2 Humble and the built CortexNav workspace sourced.
#
# Usage: scripts/robot/with_ros_env.sh [--domain N] <command> [args...]
#
# ROS_LOCALHOST_ONLY is always 1. The domain defaults to ROS_DOMAIN_ID if set, else 77.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/robot/common.sh
. "$HERE/common.sh"

domain="${ROS_DOMAIN_ID:-77}"
if [ "${1:-}" = "--domain" ]; then
  domain="$2"
  shift 2
fi
if [ "$#" -eq 0 ]; then
  echo "usage: with_ros_env.sh [--domain N] <command> [args...]" >&2
  exit 2
fi

cx_source_ros_workspace
export ROS_DOMAIN_ID="$domain"
export PYTHONDONTWRITEBYTECODE=1
exec "$@"
