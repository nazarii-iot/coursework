#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source /opt/ros/jazzy/setup.bash
source "$PWD/.work/iris-install/local_setup.bash"
for pkg in ardupilot_gz_gazebo ardupilot_gz_description ardupilot_gz_bringup; do
    prefix="$PWD/.work/iris-install/$pkg"
    if [[ -d "$prefix" && ":${AMENT_PREFIX_PATH:-}:" != *":$prefix:"* ]]; then
        export AMENT_PREFIX_PATH="$prefix${AMENT_PREFIX_PATH:+:$AMENT_PREFIX_PATH}"
    fi
done
export ROS_DOMAIN_ID=39 ROS_LOG_DIR="$PWD/.work/test-log" ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
mkdir -p .work
export COVERAGE_FILE="$PWD/.work/.coverage"
py="${COURSE_PYTHON:-$HOME/venv-ardupilot/bin/python3}"
"$py" -m coverage run --source=course38 -m unittest discover -v -s tests
"$py" -m coverage report -m | tee .work/coverage.txt
