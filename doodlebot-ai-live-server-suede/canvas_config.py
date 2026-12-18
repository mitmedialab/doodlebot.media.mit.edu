"""Canvas setup: the built-in default layout, and the conversions between the wire
``CanvasConfig`` / ``PlacementSettings`` models and the engine's ``Canvas`` /
``PlacementConfig``."""

from __future__ import annotations

from . import canvas as canvas_engine
from .canvas import Canvas, Marker, PlacementConfig, Region
from .commands import Point
from .robot_models import ArucoMarker, CanvasConfig, PlacementSettings, RegionConfig

# Default canvas layout. In a real deployment this is measured per-venue; defined
# here (and overridable via `POST /api/robots/canvases`) so the system boots with
# something. One 1m × 1m canvas, four corner markers, split into two regions.
DEFAULT_CANVASES: list[CanvasConfig] = [
    CanvasConfig(
        id="main",
        width=1000.0,
        height=1000.0,
        markers=[
            ArucoMarker(id=0, position=Point(x=0.0, y=0.0), sizeMm=100.0),
            ArucoMarker(id=1, position=Point(x=1000.0, y=0.0), sizeMm=100.0),
            ArucoMarker(id=2, position=Point(x=1000.0, y=1000.0), sizeMm=100.0),
            ArucoMarker(id=3, position=Point(x=0.0, y=1000.0), sizeMm=100.0),
        ],
        regions=[
            RegionConfig(id="left", x=0.0, y=0.0, width=500.0, height=1000.0),
            RegionConfig(id="right", x=500.0, y=0.0, width=500.0, height=1000.0),
        ],
        drawings=[],
        general_buffer=30,
    )
]


def build_canvas(cfg: CanvasConfig) -> Canvas:
    step = max(1.0, cfg.placement.angleStepDeg)
    angles = tuple(i * step for i in range(int(360.0 / step)))
    placement = PlacementConfig(
        cell_mm=cfg.placement.cellMm,
        pen_mm=cfg.placement.penMm,
        clearance_mm=cfg.placement.clearanceMm,
        search_step_cells=cfg.placement.searchStepCells,
        angles_deg=angles,
        strategy=cfg.placement.strategy,
        target_footprint_mm=cfg.placement.targetFootprintMm,
        min_footprint_scale=cfg.placement.minFootprintScale,
    )
    return Canvas(
        id=cfg.id,
        width=cfg.width,
        height=cfg.height,
        markers=[
            Marker(
                id=m.id,
                x=m.position.x,
                y=m.position.y,
                size_mm=m.sizeMm,
                yaw=canvas_engine.edge_yaw(
                    m.position.x, m.position.y, cfg.width, cfg.height
                ),
            )
            for m in cfg.markers
        ],
        regions=[
            Region(
                id=r.id,
                x=r.x,
                y=r.y,
                width=r.width,
                height=r.height,
                robot=r.robot,
                color=r.color,
                config=placement,
            )
            for r in cfg.regions
        ],
        general_buffer=cfg.general_buffer,
    )


def placement_settings(pc: PlacementConfig) -> PlacementSettings:
    """Recover the wire ``PlacementSettings`` from a region's engine ``PlacementConfig``.

    The inverse of the transform in ``build_canvas``: that expands ``angleStepDeg``
    into the explicit ``angles_deg`` tuple (0, step, 2·step, …), so the step is just
    the spacing between its first two entries; every other field maps one-to-one.
    """
    angles = pc.angles_deg
    if len(angles) >= 2:
        angle_step = angles[1] - angles[0]
    elif angles:
        angle_step = 360.0
    else:
        angle_step = PlacementSettings().angleStepDeg
    return PlacementSettings(
        cellMm=pc.cell_mm,
        penMm=pc.pen_mm,
        clearanceMm=pc.clearance_mm,
        searchStepCells=pc.search_step_cells,
        angleStepDeg=angle_step,
        strategy=pc.strategy,
        targetFootprintMm=pc.target_footprint_mm,
        minFootprintScale=pc.min_footprint_scale,
    )
