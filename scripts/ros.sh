#!/usr/bin/env bash
# Work on the ROS 2 part inside Docker. Usage:
#   scripts/ros.sh image            build the image
#   scripts/ros.sh build            build the workspace
#   scripts/ros.sh test             run the C++ and node tests
#   scripts/ros.sh run <command>    any command, with the workspace sourced
#
# FORCERES_CONTAINER="podman <global options>" uses Podman without admin rights (the server).
set -euo pipefail
cd "$(dirname "$0")/.."
IMAGE=forceres-ros
read -ra ENGINE <<<"${FORCERES_CONTAINER:-docker}"
USER_ARGS=(--user "$(id -u):$(id -g)")
if [[ ${ENGINE[0]} == *podman ]]; then USER_ARGS=(--userns=keep-id); fi

in_ros() {
  "${ENGINE[@]}" run --rm "${USER_ARGS[@]}" -e HOME=/tmp -e PYTHONPATH=/repo/src \
    -v "$PWD:/repo" "$IMAGE" bash -c "
    source /opt/ros/jazzy/setup.bash
    if [ -f install/setup.bash ]; then source install/setup.bash; fi
    $*"
}

command=${1:-}
shift || true
case "$command" in
  image) "${ENGINE[@]}" build -t "$IMAGE" docker ;;
  build) in_ros "colcon build --parallel-workers 2 --event-handlers console_direct+ \
           --cmake-args -DCMAKE_BUILD_TYPE=RelWithDebInfo" ;;
  test) in_ros "colcon test --event-handlers console_direct+ --return-code-on-test-failure" ;;
  run) in_ros "$*" ;;
  *) sed -n '2,8p' "$0"; exit 1 ;;
esac
