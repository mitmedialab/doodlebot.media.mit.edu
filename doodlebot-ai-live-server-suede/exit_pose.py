"""Where a robot should park after drawing: a pose clear of the fresh ink, inside
its region, facing a marker it can see."""

from __future__ import annotations

import math

import numpy as np
import shapely

from .canvas import Marker, Region
from .commands import Pose


def compute_exit_pose(
    strokes,
    markers: list[Marker],
    allowed_region: Region,
    robot_radius: float = 80,
    min_marker_distance: float = 300,
    max_marker_distance: float = 700,
    distance_step: float = 5,
    boundary: float = 80,
    marker_weight: float = 1.0,
    center_weight: float = 1.0,
    drawing_weight: float = 2.0,
    debug_plot: bool = False,
) -> Pose:
    """Where the robot should drive once it has finished drawing ``strokes``.

    Candidates lie along each marker's inward-facing direction, every
    ``distance_step`` mm from ``min_marker_distance`` to ``max_marker_distance``
    out from it. A candidate is kept if it lies inside ``allowed_region`` at least
    ``boundary`` mm from its edges, and at least ``robot_radius`` mm from the ink.
    The kept candidate with the lowest weighted score — distance to its marker,
    to the region's centre, and (doubly weighted) to the ink — wins, facing back
    toward its marker. Ties go to the earlier candidate (markers in order, nearer
    distances first). If nothing survives, the region's centre, facing the nearest
    marker.

    Every candidate is scored at once: one vectorized shapely distance query, then
    numpy. "Not within ``robot_radius`` of the ink" is that same distance compared
    with the radius. The previous version tested ``ink.buffer(robot_radius)
    .contains`` instead: building that polygon dominated the cost, and because a
    buffer rounds its caps and joins with chords it let through points up to
    ~0.08mm too close, which this exact test does not.

    ``debug_plot`` is accepted for compatibility and ignored.
    """
    # The ink, for distances. No union needed: distance to a MultiLineString is
    # the distance to its nearest member.
    ink = shapely.MultiLineString([stroke for stroke in strokes if len(stroke) >= 2])

    if allowed_region is not None:
        region_center = np.array(
            [
                allowed_region.x + allowed_region.width / 2,
                allowed_region.y + allowed_region.height / 2,
            ]
        )
    else:
        region_center = None

    usable = [m for m in markers if m.yaw is not None]
    if usable:
        # Every candidate, marker-major: row k * len(steps) + j is marker k at
        # steps[j] — the order ties are broken in.
        steps = np.arange(
            min_marker_distance, max_marker_distance + distance_step, distance_step
        )
        marker_pos = np.array([[m.x, m.y] for m in usable])
        normals = np.array([[math.cos(m.yaw), math.sin(m.yaw)] for m in usable])
        candidates = (
            marker_pos[:, None, :] + steps[None, :, None] * normals[:, None, :]
        ).reshape(-1, 2)
        owner = np.repeat(np.arange(len(usable)), len(steps))

        keep = np.ones(len(candidates), dtype=bool)
        if allowed_region is not None:
            x0, y0 = allowed_region.x, allowed_region.y
            x1, y1 = x0 + allowed_region.width, y0 + allowed_region.height
            cx, cy = candidates[:, 0], candidates[:, 1]
            to_edge = np.minimum.reduce([cx - x0, x1 - cx, cy - y0, y1 - cy])
            keep = (
                (cx >= x0)
                & (cx <= x1)
                & (cy >= y0)
                & (cy <= y1)
                & (to_edge >= boundary)
            )

        candidates, owner = candidates[keep], owner[keep]
        ink_distance = shapely.distance(ink, shapely.points(candidates))
        clear = ink_distance >= robot_radius  # outside the ink's keep-out disc
        candidates, owner, ink_distance = (
            candidates[clear],
            owner[clear],
            ink_distance[clear],
        )

        if len(candidates):
            # Summed in this order on purpose: scores tie exactly whenever two
            # candidates sit on rays through the region's centre at the same ink
            # distance, and the order of the additions decides how those round.
            center_distance = (
                np.linalg.norm(candidates - region_center, axis=1)
                if region_center is not None
                else 0.0
            )
            score = (
                marker_weight * np.linalg.norm(candidates - marker_pos[owner], axis=1)
                + center_weight * center_distance
                + drawing_weight * ink_distance
            )
            best = int(np.argmin(score))  # first minimum, as ties go to the earlier
            marker = usable[owner[best]]
            x, y = float(candidates[best, 0]), float(candidates[best, 1])
            return Pose(
                x=x,
                y=y,
                headingDegrees=math.degrees(math.atan2(marker.y - y, marker.x - x)),
            )

    where = (
        f"region: {allowed_region.id}, robot: {allowed_region.robot}"
        if allowed_region is not None
        else "no region"
    )
    print(f"Unable to compute best pose for {where}. Computing default.")
    robot = np.array(strokes[-1][-1])

    # ------------------------------------------------------------------
    # Fallback: no candidate survived the region / collision / scoring
    # filters (e.g. the drawing fills the region, or no marker had a
    # usable yaw). Default to the center of the allowed region, facing
    # the nearest marker — mirroring the primary loop's heading, which
    # always points from the pose back toward a marker.
    # ------------------------------------------------------------------
    fallback_center = region_center if region_center is not None else robot

    heading_degrees = 0.0
    if markers:
        nearest = min(
            markers,
            key=lambda m: (
                (m.x - fallback_center[0]) ** 2 + (m.y - fallback_center[1]) ** 2
            ),
        )
        heading_degrees = math.degrees(
            math.atan2(
                nearest.y - fallback_center[1],
                nearest.x - fallback_center[0],
            )
        )

    return Pose(
        x=float(fallback_center[0]),
        y=float(fallback_center[1]),
        headingDegrees=heading_degrees,
    )
