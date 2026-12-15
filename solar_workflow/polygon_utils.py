"""Polygon utilities shared by validation and submission inference."""
from __future__ import annotations

import math
from shapely.geometry import MultiPolygon, Polygon


def simplify_polygon(points, max_vertices: int = 100) -> list[list[float]]:
    """Simplify a polygon to the official vertex limit with minimal topology-preserving error."""
    if max_vertices < 3:
        raise ValueError("max_vertices must be at least 3")
    coords = [(float(point[0]), float(point[1])) for point in points]
    if any(not math.isfinite(x) or not math.isfinite(y) for x, y in coords):
        raise ValueError("polygon coordinates must be finite")
    if len(coords) > 1 and coords[0] == coords[-1]:
        coords.pop()
    if len(set(coords)) < 3:
        raise ValueError("polygon has fewer than three distinct vertices")
    if len(coords) <= max_vertices:
        return [[x, y] for x, y in coords]

    geometry = Polygon(coords)
    if not geometry.is_valid:
        geometry = geometry.buffer(0)
    if isinstance(geometry, MultiPolygon):
        geometry = max(geometry.geoms, key=lambda item: item.area)
    if not isinstance(geometry, Polygon) or geometry.is_empty or geometry.area <= 0:
        raise ValueError("polygon is invalid or has zero area")

    def candidate_at(tolerance):
        candidate = geometry.simplify(tolerance, preserve_topology=True)
        if isinstance(candidate, MultiPolygon):
            candidate = max(candidate.geoms, key=lambda item: item.area)
        if not isinstance(candidate, Polygon) or candidate.is_empty or candidate.area <= 0:
            return None
        ring = list(candidate.exterior.coords)[:-1]
        return ring if 3 <= len(ring) <= max_vertices else None

    min_x, min_y, max_x, max_y = geometry.bounds
    high = max(1.0, max(max_x - min_x, max_y - min_y) / 1024.0)
    low = 0.0
    best = None
    for _ in range(40):
        best = candidate_at(high)
        if best is not None:
            break
        high *= 2.0
    if best is None:
        geometry = geometry.convex_hull
        low = 0.0
        high = max(1.0, max(geometry.bounds[2] - geometry.bounds[0], geometry.bounds[3] - geometry.bounds[1]))
        for _ in range(40):
            best = candidate_at(high)
            if best is not None:
                break
            high *= 2.0
        if best is None:
            raise ValueError("could not simplify polygon to the requested vertex limit")

    for _ in range(36):
        middle = (low + high) / 2.0
        candidate = candidate_at(middle)
        if candidate is None:
            low = middle
        else:
            best = candidate
            high = middle
    return [[float(x), float(y)] for x, y in best]