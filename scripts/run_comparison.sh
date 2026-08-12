#!/usr/bin/env bash
#
# Run only the 4-controller comparison (no Gazebo) and save metrics + CSVs.
# Split out from run_visualization.sh so the (slow, high-sample-count) MPPI
# comparison can be re-run without repeating the Gazebo capture.
#
#   scripts/run_comparison.sh [duration_seconds]
set -o pipefail

DURATION="${1:-20}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WS="${ROS_WS:-$HOME/ros_ws}"
RESULTS="$REPO/results/ros"
mkdir -p "$RESULTS"

source /opt/ros/noetic/setup.bash
source /usr/share/gazebo/setup.sh
source "$WS/devel/setup.bash"
export DISPLAY="${DISPLAY:-:0}"

cleanup() {
  pkill -f roslaunch >/dev/null 2>&1 || true
  pkill -f rosmaster >/dev/null 2>&1 || true
  sleep 2
}
trap cleanup EXIT
cleanup

rm -f "$RESULTS/comparison_metrics.json" "$RESULTS"/trajectory_*.csv

echo "=== 4-controller comparison (duration=${DURATION}s) ==="
roslaunch vtol_sim vtol_comparison.launch \
  duration:="$DURATION" rviz:=false results_dir:="$RESULTS" \
  >"$RESULTS/comparison_run.log" 2>&1 &
CMP_PID=$!

# MPPI at a high sample count dominates the runtime; poll rather than guess.
DEADLINE=$(( SECONDS + DURATION * 40 + 300 ))
while [ $SECONDS -lt $DEADLINE ]; do
  [ -s "$RESULTS/comparison_metrics.json" ] && break
  sleep 5
done
sleep 3
kill "$CMP_PID" >/dev/null 2>&1 || true
cleanup

if [ -f "$RESULTS/comparison_metrics.json" ]; then
  echo "--- metrics ---"
  cat "$RESULTS/comparison_metrics.json"
else
  echo "WARNING: no metrics produced - see $RESULTS/comparison_run.log" >&2
  tail -20 "$RESULTS/comparison_run.log" >&2
fi
