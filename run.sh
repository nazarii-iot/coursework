#!/usr/bin/env bash
set -eo pipefail
package_dir="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$package_dir:${PYTHONPATH:-}"
source /opt/ros/jazzy/setup.bash
export IRIS_PLUGIN="${IRIS_PLUGIN:-$HOME/ardupilot_gazebo}"
export ARDUPILOT="${ARDUPILOT:-$HOME/ardupilot}"
export GZ_SIM_SYSTEM_PLUGIN_PATH="$IRIS_PLUGIN/build:${GZ_SIM_SYSTEM_PLUGIN_PATH:-}"
export GZ_SIM_RESOURCE_PATH="$IRIS_PLUGIN/models:${GZ_SIM_RESOURCE_PATH:-}"
if [[ ! -f "$PWD/.work/iris-install/local_setup.bash" ]]; then
    echo "У корені проєкту виконайте bash setup_iris.sh." >&2
    exit 1
fi
source "$PWD/.work/iris-install/local_setup.bash"
for pkg in ardupilot_gz_gazebo ardupilot_gz_description ardupilot_gz_bringup; do
    prefix="$PWD/.work/iris-install/$pkg"
    if [[ -d "$prefix" && ":${AMENT_PREFIX_PATH:-}:" != *":$prefix:"* ]]; then
        export AMENT_PREFIX_PATH="$prefix${AMENT_PREFIX_PATH:+:$AMENT_PREFIX_PATH}"
    fi
done
if [[ -d "$PWD/.work/ros-debs/opt/ros/jazzy" ]]; then
    export AMENT_PREFIX_PATH="$PWD/.work/ros-debs/opt/ros/jazzy:$AMENT_PREFIX_PATH"
fi
export GZ_SIM_RESOURCE_PATH="$PWD/.work/iris-install/ardupilot_gz_description/share/ardupilot_gz_description/models:$GZ_SIM_RESOURCE_PATH"
export ROS_DOMAIN_ID="${COURSE_DOMAIN:-38}" ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST GZ_PARTITION=course38
export ROS_LOG_DIR="$PWD/.work/ros-log" MPLCONFIGDIR="$PWD/.work/mpl"
exec "${COURSE_PYTHON:-$HOME/venv-ardupilot/bin/python3}" -m course38.run "$@"
