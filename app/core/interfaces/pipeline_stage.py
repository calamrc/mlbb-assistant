from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Any
import time
import numpy as np

from ..domain.models import TrackedObject


@dataclass
class FrameContext:
    raw_frame: np.ndarray
    annotated_frame: np.ndarray
    yolo_results: Any = None
    objects: Dict[int, TrackedObject] = field(default_factory=dict)
    creep_status: Dict[str, Any] = field(default_factory=dict)
    zone_enemy_count: Dict[str, int] = field(default_factory=dict)
    zone_last_ally: Dict[str, float] = field(default_factory=dict)
    current_ts: float = field(default_factory=time.time)


class PipelineStage(ABC):
    @abstractmethod
    def process(self, ctx: FrameContext) -> FrameContext:
        pass
