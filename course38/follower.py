from math import dist


def velocity(position, target, limit):
    distance = dist(position, target)
    scale = min(1.4, limit / distance) if distance else 0
    return tuple((b - a) * scale for a, b in zip(position, target))


def reached(position, target, tolerance):
    return dist(position, target) <= tolerance
