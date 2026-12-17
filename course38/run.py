import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .world import prepare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "scenario", choices=["ready", "clear", "static", "dynamic", "combined"]
    )
    parser.add_argument(
        "--manual",
        action="store_true",
        help="Очікувати координат другого блока після P1",
    )
    parser.add_argument("--smoothing", choices=["off", "once", "stable"])
    parser.add_argument("--rviz", action="store_true")
    parser.add_argument("--gui", action="store_true")
    args = parser.parse_args()
    if args.manual and args.scenario != "combined":
        parser.error("--manual використовується з combined")
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "config/mission.json").read_text())
    mode = args.smoothing or config["smoothing"]
    folder = Path.cwd() / ".work" / time.strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True)
    lock = (folder.parent / "simulation.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    lock.seek(0)
    lock.truncate()
    lock.write(str(folder))
    lock.flush()
    print(folder, flush=True)
    (folder / "config.json").write_text(
        json.dumps({**config, "smoothing": mode, "manual": args.manual}, indent=2)
    )
    ap = Path(os.environ["ARDUPILOT"])
    params = ap / "Tools/autotest/default_params"
    processes = []

    def start(name, command):
        with (folder / (name + ".log")).open("w") as log:
            processes.append(
                subprocess.Popen(
                    command,
                    cwd=folder,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            )

    try:
        start(
            "gazebo",
            [
                "ros2",
                "launch",
                "ardupilot_gz_bringup",
                "iris_maze.launch.py",
                "spawn_robot:=false",
                "rviz:=false",
                f"use_gz_sim_gui:={str(args.gui).lower()}",
            ],
        )
        prepare(args.scenario, config)
        if args.gui:
            start(
                "camera",
                [
                    "gz",
                    "service",
                    "-s",
                    "/gui/move_to/pose",
                    "--reqtype",
                    "gz.msgs.GUICamera",
                    "--reptype",
                    "gz.msgs.Boolean",
                    "--timeout",
                    "15000",
                    "--req",
                    "pose: {position: {x:-3 y:-3 z:19} orientation: {x:-0.405 y:0.405 z:0.580 w:0.580}}",
                ],
            )
        if args.rviz:
            start("rviz", ["rviz2", "-d", str(root / "config/maze.rviz")])
        start(
            "sitl",
            [
                str(ap / "build/sitl/bin/arducopter"),
                "--model",
                "JSON",
                "--defaults",
                f"{params}/copter.parm,{params}/gazebo-iris.parm",
                "--serial0=tcp:5760:nowait",
                "--sim-address=127.0.0.1",
            ],
        )
        env = {
            **os.environ,
            "PYTHONPATH": str(root) + ":" + os.environ.get("PYTHONPATH", ""),
        }
        with (folder / "bridge.log").open("w") as log:
            processes.append(
                subprocess.Popen(
                    [sys.executable, "-m", "course38.bridge"],
                    cwd=folder,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            )
        from .mission import execute

        return execute(folder, args.scenario, mode, config, args.manual)
    finally:
        for process in reversed(processes):
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        for process in processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


if __name__ == "__main__":
    sys.exit(main())
