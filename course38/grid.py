from math import floor
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, find_objects, label


class Grid:
    def __init__(self, resolution, origin=(-11, -11), shape=None):
        self.resolution = resolution
        self.origin = origin
        self.values = np.full(
            shape or (round(22 / resolution), round(22 / resolution)), -1, dtype=np.int8
        )
        self.previous_hits = np.zeros(self.values.shape, dtype=bool)
        self.free_count = np.zeros(self.values.shape, dtype=np.uint8)

    def cell(self, point):
        return tuple(
            floor((p - o) / self.resolution) for p, o in zip(point, self.origin)
        )

    def point(self, cell):
        return tuple(o + (c + 0.5) * self.resolution for c, o in zip(cell, self.origin))

    def match_scan(self, position, yaw, angles, ranges, low, high):
        # Одометрія задає початкову позу. Шукаємо лише малу поправку XY.
        valid = np.isfinite(ranges) & (ranges >= low) & (ranges < high)
        angles = yaw + angles[valid]
        col = np.floor(
            (position[0] + ranges[valid] * np.cos(angles) - self.origin[0])
            / self.resolution
        ).astype(int)
        row = np.floor(
            (position[1] + ranges[valid] * np.sin(angles) - self.origin[1])
            / self.resolution
        ).astype(int)
        inside = (
            (col >= 1)
            & (row >= 1)
            & (col < self.values.shape[1] - 1)
            & (row < self.values.shape[0] - 1)
        )
        row, col = row[inside], col[inside]
        base = np.count_nonzero(self.values[row, col] == 100)
        best = base
        delta = (0, 0)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                score = np.count_nonzero(self.values[row + dy, col + dx] == 100)
                if score > best:
                    best, delta = score, (dx, dy)
        if best - base < max(8, len(row) * 0.2):
            return (0.0, 0.0)
        return tuple(offset * self.resolution for offset in delta)

    def scan(self, position, yaw, angles, ranges, low, high):
        valid = (ranges >= low) & ~np.isnan(ranges)
        angles = angles[valid] + yaw
        ranges = ranges[valid]
        distance = np.minimum(ranges, high)
        dx, dy = np.cos(angles), np.sin(angles)

        def indices(x, y):
            col = np.floor((x - self.origin[0]) / self.resolution).astype(int)
            row = np.floor((y - self.origin[1]) / self.resolution).astype(int)
            inside = (
                (row >= 0)
                & (row < self.values.shape[0])
                & (col >= 0)
                & (col < self.values.shape[1])
            )
            return row[inside], col[inside]

        steps = np.arange(0, high, self.resolution * 0.8)[:, None]
        free = steps < distance - self.resolution
        passed = np.zeros_like(self.previous_hits)
        passed[
            indices((position[0] + steps * dx)[free], (position[1] + steps * dy)[free])
        ] = True
        hit = ranges < high
        hits = np.zeros_like(self.previous_hits)
        hits[
            indices(
                position[0] + distance[hit] * dx[hit],
                position[1] + distance[hit] * dy[hit],
            )
        ] = True
        # Один промінь на межі стіни не повинен стирати підтверджену перешкоду.
        passed &= ~hits
        self.free_count[~passed] = 0
        self.free_count[passed & (self.values == 100)] += 1
        self.values[passed & ((self.values != 100) | (self.free_count >= 3))] = 0
        self.values[hits & self.previous_hits] = 100
        self.previous_hits = hits

    def planning_obstacles(self, position, margin):
        solid = self.values >= 50
        # Об'єднуємо грані з пропусками у відбиттях LiDAR.
        groups, _ = label(binary_dilation(solid, iterations=2))
        x, y = self.cell(position)
        for rows, cols in find_objects(np.where(solid, groups, 0)):
            side = max(rows.stop - rows.start, cols.stop - cols.start)
            if side * self.resolution > margin:
                continue
            # Оцінюємо глибину за видимою гранню і залишаємо клітину на похибку.
            def bounds(span, observer):
                if observer < span.start:
                    return slice(max(0, span.start - 1), span.start + side + 1)
                return slice(max(0, span.stop - side - 1), span.stop + 1)

            solid[bounds(rows, y), bounds(cols, x)] = True
        return solid

    def blocked(self, margin, solid=None):
        if solid is None:
            solid = self.values >= 50
        if not solid.any():
            return solid
        distance = distance_transform_edt(~solid) * self.resolution
        return distance <= margin + self.resolution / 2


def clear(mask, start, end):
    # Обхід усіх клітин, яких торкається відрізок між центрами.
    x, y = start
    dx, dy = end[0] - x, end[1] - y
    sx, sy = int(np.sign(dx)), int(np.sign(dy))
    nx, ny = abs(dx), abs(dy)
    ix = iy = 0

    def free(i, j):
        return 0 <= j < mask.shape[0] and 0 <= i < mask.shape[1] and not mask[j, i]

    if not free(x, y):
        return False
    while ix < nx or iy < ny:
        side = (1 + 2 * ix) * ny - (1 + 2 * iy) * nx
        if side == 0 and not (free(x + sx, y) and free(x, y + sy)):
            return False
        if side <= 0:
            x += sx
            ix += 1
        if side >= 0:
            y += sy
            iy += 1
        if not free(x, y):
            return False
    return True
