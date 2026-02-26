from dataclasses import dataclass
from typing import Tuple, Dict
from ..core.domain.creep_registry import CREEP_REGISTRY


@dataclass(frozen=True)
class Config:
    """Immutable defaults only - runtime uses RuntimeConfig"""

    MINIMAP_SIZE: int = 340
    MODEL_PATH: str = "runs/detect/mlbb_minimap/weights/best.pt"
    COREML_MODEL_PATH: str = "runs/detect/mlbb_minimap/weights/best.mlpackage"

    # Capture
    CAPTURE_TOP: int = 40
    CAPTURE_LEFT: int = 0
    CAPTURE_WIDTH: int = 340
    CAPTURE_HEIGHT: int = 340

    # Zones
    BASE_RADIUS: int = 110
    MID_LANE_CENTER: int = 330
    LANE_HALF_WIDTH: int = 37

    # Prediction base - VELOCITY FIX
    PREDICTION_SECONDS: float = 1.0
    DESTINATION_HORIZON: float = 4.0
    PREDICTION_JITTER_THRESHOLD: float = 0.8  # ← lowered from 2.2 (critical fix)

    # Colors & Thresholds
    ALLY_BOX_COLOR: Tuple[int, int, int] = (0, 255, 0)
    ENEMY_BOX_COLOR: Tuple[int, int, int] = (0, 0, 255)
    ARROW_COLOR: Tuple[int, int, int] = (0, 255, 0)
    PREDICTED_DOT_COLOR: Tuple[int, int, int] = (0, 255, 255)
    PREDICTED_ZONE_COLOR: Tuple[int, int, int] = (255, 165, 0)
    MISSING_COLOR: Tuple[int, int, int] = (255, 100, 100)
    GRAPH_COLOR: Tuple[int, int, int] = (100, 100, 100)
    HEAT_COLOR: Tuple[int, int, int] = (255, 215, 0)

    CONFIDENCE_THRESHOLD: int = 22

    @property
    def ZONE_CENTERS(self) -> Dict[str, Tuple[int, int]]:
        centers = {
            "HOME_BASE": (60, 280),
            "ENEMY_BASE": (280, 60),
            "TOP_LANE": (85, 85),
            "MID_LANE": (170, 170),
            "BOT_LANE": (255, 255),
        }
        for definition in CREEP_REGISTRY.values():
            centers[definition.zone.name] = definition.positions[0]
        return centers

    @property
    def ZONE_RADII(self) -> Dict[str, int]:
        return {
            definition.zone.name: definition.zone_radius
            for definition in CREEP_REGISTRY.values()
        }
