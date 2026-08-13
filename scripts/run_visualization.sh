#!/usr/bin/env bash
#
# Build and run the VTOL ROS/Gazebo visualization, saving all artifacts to
# results/ros/.
#
#   scripts/run_visualization.sh              # gazebo video (mppi) + comparison
#   scripts/run_visualization.sh pid          # choose the algorithm
#   scripts/run_visualization.sh mppi 20      # algorithm + duration seconds
#
# Environment requirements this script owns (all three are mandatory and were
# verified empirically; see the design spec):
#   1. source /usr/share/gazebo/setup.sh  -> without GAZEBO_PLUGIN_PATH the
#      camera plugin fails to load (libCameraPlugin.so not found).
#   2. DISPLAY must point at a real X display -> with no display gzserver
#      advertises /chase/image_raw but publishes ZERO frames.
#   3. source the catkin devel setup so roslaunch can find the package.
# NOTE: no `set -u` here on purpose. /usr/share/gazebo/setup.sh references
# GAZEBO_RESOURCE_PATH and friends without guarding for unset, so `set -u`
# makes sourcing it abort.
set -o pipefail

ALGORITHM="${1:-mppi}"
DURATION="${2:-25}"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WS="${ROS_WS:-$HOME/ros_ws}"
RESULTS="$REPO/results/ros"
mkdir -p "$RESULTS"

source /opt/ros/noetic/setup.bash
source /usr/share/gazebo/setup.sh
export DISPLAY="${DISPLAY:-:0}"
# The world's terrain uses file://media/... URIs, which Gazebo resolves
# against GAZEBO_RESOURCE_PATH. Without the package on that path the
# heightmap silently fails to load and the scenery is missing.
export GAZEBO_RESOURCE_PATH="$REPO/ros:${GAZEBO_RESOURCE_PATH:-}"

# --- Expose the package to catkin via symlink ----------------------------
mkdir -p "$WS/src"
# Always (re)point the link at THIS checkout. Using `[ ! -e ]` alone is a trap:
# -e follows symlinks, so a link left behind by a deleted checkout looks
# "missing" yet `ln -s` then fails with "File exists", and every ROS node dies
# with ModuleNotFoundError. Replace it whenever it is missing, dangling, or
# aimed somewhere else.
LINK="$WS/src/vtol_sim"
if [ ! -L "$LINK" ] || [ "$(readlink -f "$LINK")" != "$(readlink -f "$REPO/ros")" ]; then
  rm -rf "$LINK"
  ln -s "$REPO/ros" "$LINK"
  echo "linked $LINK -> $REPO/ros"
fi

echo "=== building catkin workspace ==="
( cd "$WS" && catkin_make --pkg vtol_sim >"$RESULTS/catkin.log" 2>&1 ) \
  || ( cd "$WS" && catkin_make >"$RESULTS/catkin.log" 2>&1 ) \
  || { echo "catkin build FAILED - see $RESULTS/catkin.log"; tail -25 "$RESULTS/catkin.log"; exit 1; }
source "$WS/devel/setup.bash"
chmod +x "$REPO"/ros/scripts/*.py
echo "build OK"

cleanup() {
  pkill -f gzserver   >/dev/null 2>&1 || true
  pkill -f gzclient   >/dev/null 2>&1 || true
  pkill -f rviz       >/dev/null 2>&1 || true
  pkill -f roslaunch  >/dev/null 2>&1 || true
  pkill -f rosmaster  >/dev/null 2>&1 || true
  sleep 3
}
trap cleanup EXIT
cleanup

# --- 1. Gazebo run with video recording ----------------------------------
VIDEO="$RESULTS/gazebo_${ALGORITHM}.mp4"
rm -f "$VIDEO"
echo "=== Gazebo run: algorithm=$ALGORITHM duration=${DURATION}s ==="
roslaunch vtol_sim vtol_full_sim.launch \
  algorithm:="$ALGORITHM" duration:="$DURATION" \
  record:=true video_path:="$VIDEO" \
  gui:=false rviz:=false \
  >"$RESULTS/gazebo_run.log" 2>&1 &
LAUNCH_PID=$!

# Wait for world load + camera start + the flight itself, then a grace period
# for the recorder to flush and release the writer.
sleep $(( DURATION + 45 ))
kill "$LAUNCH_PID" >/dev/null 2>&1 || true
sleep 5
cleanup

# A video file alone is NOT success: if the physics/control nodes died, the
# recorder still captures a perfectly valid video of a motionless vehicle
# sitting at its spawn point. Check for dead nodes explicitly.
DIED=$(grep -c "process has died" "$RESULTS/gazebo_run.log" 2>/dev/null || echo 0)
if [ "$DIED" -gt 0 ]; then
  echo "ERROR: $DIED node(s) died during the Gazebo run - the video does NOT show flight." >&2
  grep -A2 "process has died" "$RESULTS/gazebo_run.log" | head -12 >&2
  grep -iE "ModuleNotFoundError|ImportError|Traceback" "$RESULTS/gazebo_run.log" | head -5 >&2
  exit 1
fi

if [ -s "$VIDEO" ]; then
  echo "video OK: $VIDEO ($(du -h "$VIDEO" | cut -f1)), no node deaths"
else
  echo "WARNING: no video produced - see $RESULTS/gazebo_run.log" >&2
  grep -iE "error|fail|cannot" "$RESULTS/gazebo_run.log" | head -10 >&2 || true
fi

# --- 2. Controller comparison (metrics + CSV) ----------------------------
# Remove stale results first: the wait loop below polls for the metrics file,
# so leaving a previous run's file in place makes it exit instantly and report
# the OLD numbers as if they were fresh.
rm -f "$RESULTS/comparison_metrics.json" "$RESULTS"/trajectory_*.csv
echo "=== 4-controller comparison ==="
roslaunch vtol_sim vtol_comparison.launch \
  duration:="$DURATION" rviz:=false results_dir:="$RESULTS" \
  >"$RESULTS/comparison_run.log" 2>&1 &
CMP_PID=$!

# Poll for the metrics file rather than guessing how long the four
# simulations take (MPC's IPOPT solve dominates and varies with duration).
DEADLINE=$(( SECONDS + DURATION * 12 + 180 ))
while [ $SECONDS -lt $DEADLINE ]; do
  [ -s "$RESULTS/comparison_metrics.json" ] && break
  sleep 5
done
sleep 3
kill "$CMP_PID" >/dev/null 2>&1 || true
cleanup

echo
echo "=== artifacts in $RESULTS ==="
ls -la "$RESULTS"
if [ -f "$RESULTS/comparison_metrics.json" ]; then
  echo "--- metrics ---"
  cat "$RESULTS/comparison_metrics.json"
else
  echo "WARNING: no comparison metrics - see $RESULTS/comparison_run.log" >&2
fi
