from heapq import heappop, heappush
from itertools import pairwise
from math import atan2, dist, remainder, sqrt, tau
from .grid import clear

DIAGONAL = sqrt(2)
STEPS = [(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1) if x or y]


def heuristic(a, b, heuristic_type="diagonal"):
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    if heuristic_type == "manhattan":
        return dx + dy
    if heuristic_type != "diagonal":
        raise ValueError("Невідомий тип евристики")
    return max(dx, dy) + (DIAGONAL - 1) * min(dx, dy)


def astar(
    mask,
    start,
    goal,
    unknown=None,
    *,
    neighbors=8,
    heuristic_type="diagonal",
    weight=1.0,
    unknown_penalty=1.0
):
    if neighbors not in (4, 8) or weight < 0 or unknown_penalty < 0:
        raise ValueError("Некоректні параметри A*")
    steps = (
        STEPS
        if neighbors == 8
        else [(dx, dy) for dx, dy in STEPS if dx == 0 or dy == 0]
    )
    if not clear(mask, start, start) or not clear(mask, goal, goal):
        return [], 0
    queue = [(weight * heuristic(start, goal, heuristic_type), 0, start)]
    parent, cost = {}, {start: 0}
    expanded = 0
    while queue:
        _, g, cell = heappop(queue)
        if g != cost[cell]:
            continue
        expanded += 1
        if cell == goal:
            path = [cell]
            while path[-1] != start:
                path.append(parent[path[-1]])
            return path[::-1], expanded
        for dx, dy in steps:
            other = (cell[0] + dx, cell[1] + dy)
            new = g + (DIAGONAL if dx and dy else 1)
            if (
                unknown is not None
                and 0 <= other[0] < mask.shape[1]
                and 0 <= other[1] < mask.shape[0]
            ):
                new += unknown_penalty * int(unknown[other[1], other[0]])
            if new < cost.get(other, float("inf")) and clear(mask, cell, other):
                cost[other], parent[other] = new, cell
                heappush(
                    queue,
                    (new + weight * heuristic(other, goal, heuristic_type), new, other),
                )
    return [], expanded


def smooth(mask, path, mode):
    while mode != "off" and len(path) > 2:
        result = [path[0]]
        i = 0
        while i < len(path) - 1:
            if i + 2 < len(path) and clear(mask, path[i], path[i + 2]):
                i += 2
            else:
                i += 1
            result.append(path[i])
        if mode == "once" or result == path:
            return result
        path = result
    return path


def length(points):
    return sum(dist(a, b) for a, b in pairwise(points))


def count_turns(points):
    directions = (
        atan2(b[1] - a[1], b[0] - a[0])
        for a, b in pairwise(points)
        if dist(a, b) > 1e-9
    )
    return sum(abs(remainder(b - a, tau)) > 1e-6 for a, b in pairwise(directions))
