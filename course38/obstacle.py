import argparse
import fcntl
import json
import math
import os
from pathlib import Path
from itertools import pairwise

import numpy as np
from scipy.ndimage import label
from .grid import Grid, clear
from .world import walls, spawn, obstacle

DYNAMIC_WIDTH = 0.36


def connected(position, goals, blocks, cfg, observed=None):
    """Перевірка геометрії сценарію перед вставкою блока в Gazebo."""
    grid = Grid(cfg["resolution"])
    rows, cols = np.indices(grid.values.shape)
    x = grid.origin[0] + (cols + 0.5) * grid.resolution
    y = grid.origin[1] + (rows + 0.5) * grid.resolution
    solid = (abs(x) >= 10) | (abs(y) >= 10)
    rectangles = walls() + [(a, b, w, w) for a, b, w in blocks]
    for a, b, w, h in rectangles:
        solid |= (abs(x - a) <= w / 2 + grid.resolution / 2) & (
            abs(y - b) <= h / 2 + grid.resolution / 2
        )
    if observed is not None:
        solid |= observed.values == 100
    grid.values[:] = solid * 100
    areas, _ = label(~grid.blocked(cfg["margin"]))

    def region(p):
        i, j = grid.cell(p)
        return areas[j, i] if 0 <= j < areas.shape[0] and 0 <= i < areas.shape[1] else 0

    start = region(position)
    return start != 0 and all(region(g) == start for g in goals)


def allowed(center, path, goals, blocks, cfg, grid=None):
    x, y = center
    if math.dist(path[0], center) < 2.0 or not (abs(x) < 9.65 and abs(y) < 9.65):
        return False
    if grid is not None and not clear(
        grid.values != 0, grid.cell(path[0]), grid.cell(center)
    ):
        return False
    if any(
        math.hypot(
            max(abs(x - gx) - DYNAMIC_WIDTH / 2, 0),
            max(abs(y - gy) - DYNAMIC_WIDTH / 2, 0),
        )
        < cfg["margin"] + 0.06
        for gx, gy in goals
    ):
        return False
    if any(
        abs(x - a) < w / 2 + 0.35 and abs(y - b) < h / 2 + 0.35
        for a, b, w, h in walls()
    ):
        return False
    if any(
        abs(x - bx) < (w + DYNAMIC_WIDTH) / 2 + 0.05
        and abs(y - by) < (w + DYNAMIC_WIDTH) / 2 + 0.05
        for bx, by, w in blocks
    ):
        return False
    for a, b in pairwise(path):
        dx, dy = b[0] - a[0], b[1] - a[1]
        if dx or dy:
            t = max(
                0.0, min(1.0, ((x - a[0]) * dx + (y - a[1]) * dy) / (dx * dx + dy * dy))
            )
            if math.dist(center, (a[0] + t * dx, a[1] + t * dy)) < DYNAMIC_WIDTH / 2:
                # Залишаємо півтори клітини запасу біля нового блока на похибку карти.
                width = DYNAMIC_WIDTH + 3 * cfg["resolution"]
                return connected(path[0], goals, blocks + [(x, y, width)], cfg, grid)
    return False


def positions(path, goals, blocks, cfg, grid=None):
    choices = []
    remaining = 4.0
    for a, b in pairwise(path):
        distance = math.dist(a, b)
        if distance == 0:
            continue
        nx, ny = (a[1] - b[1]) / distance, (b[0] - a[0]) / distance
        if distance > remaining:
            b = tuple(v + (w - v) * remaining / distance for v, w in zip(a, b))
        steps = max(1, math.ceil(math.dist(a, b) / cfg["resolution"]))
        for i in range(1, steps + 1):
            x, y = (v + (w - v) * i / steps for v, w in zip(a, b))
            for shift in (-0.12, 0.0, 0.12):
                center = (round(x + shift * nx, 2), round(y + shift * ny, 2))
                if allowed(center, path, goals, blocks, cfg, grid):
                    choices.append(center)
        remaining -= distance
        if remaining <= 0:
            break
    return list(dict.fromkeys(choices))


def insert_obstacle(x, y, width=0.6):
    spawn(obstacle(x, y, "dynamic_barrier", width))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("x", type=float)
    parser.add_argument("y", type=float)
    args = parser.parse_args()
    if not (math.isfinite(args.x) and math.isfinite(args.y)):
        parser.error("Координати мають бути скінченними числами.")
    lock_path = Path(".work/simulation.lock")
    if not lock_path.is_file():
        parser.exit(1, "Немає активного польоту.\n")
    with lock_path.open("r") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            folder = Path(lock.read().strip())
        else:
            parser.exit(1, "Немає активного польоту.\n")
    config = folder / "config.json"
    if not config.is_file() or not json.loads(config.read_text()).get("manual"):
        parser.exit(1, "Ручний вибір доступний лише в combined --manual.\n")
    temporary = folder / f"request-{os.getpid()}.tmp"
    temporary.write_text(json.dumps([args.x, args.y]))
    temporary.replace(folder / "request.json")
    print("Запит передано. Результат перевірки буде в терміналі місії.")
