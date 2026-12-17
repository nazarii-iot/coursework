import functools
import json
import math
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from ament_index_python.packages import get_package_share_directory


@functools.lru_cache
def walls():
    source = (
        Path(get_package_share_directory("ardupilot_gz_gazebo")) / "worlds/maze.sdf"
    )
    rectangles = []
    for link in ET.parse(source).findall(".//model[@name='maze']/link"):
        x, y, _, _, _, angle = map(float, link.findtext("pose").split())
        if link.find("pose").get("degrees") == "true":
            angle = math.radians(angle)
        c, s = round(math.cos(angle)), round(math.sin(angle))
        u, v, *_ = map(float, link.findtext("collision/pose").split())
        w, h, _ = map(float, link.findtext("collision/geometry/box/size").split())
        rectangles.append(
            (
                x + c * u - s * v,
                y + s * u + c * v,
                abs(c) * w + abs(s) * h,
                abs(s) * w + abs(c) * h,
            )
        )
    return rectangles


def obstacle(x, y, name="barrier", width=0.6):
    color = "0.10 0.35 0.85 1" if name == "barrier" else "0.88 0.18 0.09 1"
    size = f"<geometry><box><size>{width} {width} 3</size></box></geometry>"
    return f"""<model name="{name}"><static>true</static><pose>{x} {y} 1.5 0 0 0</pose>
    <link name="body"><collision name="solid">{size}</collision><visual name="surface">{size}
    <material><diffuse>{color}</diffuse></material></visual></link></model>"""


def spawn(model):
    request = "sdf: " + json.dumps('<sdf version="1.9">' + model + "</sdf>")
    result = subprocess.run(
        [
            "gz",
            "service",
            "-s",
            "/world/maze/create/blocking",
            "--reqtype",
            "gz.msgs.EntityFactory",
            "--reptype",
            "gz.msgs.Boolean",
            "--timeout",
            "5000",
            "--req",
            request,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    if "true" not in result.stdout:
        raise RuntimeError(f"Gazebo не створив модель: {result.stdout} {result.stderr}")


def prepare(scenario, config):
    until = time.monotonic() + config["ready_timeout"]
    while (
        "/world/maze/create/blocking"
        not in subprocess.check_output(["gz", "service", "-l"], text=True).splitlines()
    ):
        if time.monotonic() > until:
            raise RuntimeError("Сервіс офіційного світу maze недоступний")
        time.sleep(0.4)
    x, y = config["start"]
    source = Path(get_package_share_directory("ardupilot_gz_description"))
    model = (
        ET.parse(source / "models/iris_with_lidar/model.sdf").getroot().find("model")
    )
    model.set("name", "iris")
    model.find("include[uri='model://lidar_3d']/uri").text = "model://lidar_2d"
    ET.SubElement(model, "pose").text = f"{x} {y} 0.2 0 0 0"
    if scenario in ("static", "combined"):
        spawn(obstacle(*config["obstacle"]))
    spawn(ET.tostring(model, encoding="unicode"))
