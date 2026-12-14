"""Water polygons use original video pixel coordinates; their edges are included."""
import json
from math import isfinite, isclose


def validate_polygon(points):
    if not isinstance(points, (list, tuple)) or len(points) < 3:
        raise ValueError("water_polygon requires at least three vertices")
    for point in points:
        if (not isinstance(point, (list, tuple)) or len(point) != 2 or
                not all(type(value) in (int, float) and isfinite(value) for value in point)):
            raise ValueError("water_polygon vertices must be finite x,y pairs")
    if len(set(map(tuple, points))) < 3:
        raise ValueError("water_polygon needs three distinct vertices")
    area2 = sum(points[i-1][0]*y - x*points[i-1][1] for i, (x, y) in enumerate(points))
    if area2 == 0:
        raise ValueError("water_polygon must enclose an area")


def load_polygon(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    points = data.get("polygon") if isinstance(data, dict) else data
    validate_polygon(points)
    return points


def point_in_polygon(point, polygon):
    x, y = point
    inside = False
    ax, ay = polygon[-1]
    for bx, by in polygon:
        cross_x = (x-ax)*(by-ay)
        cross_y = (y-ay)*(bx-ax)
        if (min(ax, bx) <= x <= max(ax, bx) and min(ay, by) <= y <= max(ay, by)
                and isclose(cross_x, cross_y, rel_tol=1e-12, abs_tol=1e-12)):
            return True
        if (ay > y) != (by > y) and x < ax + (y-ay)*(bx-ax)/(by-ay):
            inside = not inside
        ax, ay = bx, by
    return inside
