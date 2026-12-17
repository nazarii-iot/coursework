#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source /opt/ros/jazzy/setup.bash
source_dir=.work/ardupilot_gz
revision=8df4dc1726e37504e6fc8b952d02e554cfa3176f
mkdir -p .work
if [[ ! -d "$source_dir" ]]; then
    git clone https://github.com/ArduPilot/ardupilot_gz.git "$source_dir"
    git -C "$source_dir" checkout --detach "$revision"
fi
if [[ "$(git -C "$source_dir" rev-parse HEAD)" != "$revision" ]]; then
    echo "Очікувана ревізія ardupilot_gz у $source_dir: $revision" >&2
    exit 1
fi
export GZ_VERSION=harmonic
if [[ -d "$PWD/.work/colcon-tools" ]]; then
    export PYTHONPATH="$PWD/.work/colcon-tools:${PYTHONPATH:-}"
fi
colcon --log-base .work/iris-build-log build --base-paths "$source_dir" \
    --packages-select ardupilot_gz_gazebo ardupilot_gz_bringup ardupilot_gz_description \
    --build-base .work/iris-build --install-base .work/iris-install --cmake-args -DBUILD_TESTING=OFF
