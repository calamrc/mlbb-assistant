import numpy as np
from threading import Lock
from typing import Dict, Any
from .core.domain.models import TrackedObject


class SharedState:
    def __init__(self):
        # === PHASE 1 DOUBLE BUFFERING ===
        self.minimap_buffers = [
            np.zeros((340, 340, 3), dtype=np.uint8) for _ in range(2)
        ]
        self.buffer_idx = 0
        self.frame_result: Dict[str, Any] = {
            "objects": {},
            "creep_status": {},
            "zone_last_ally": {},
            "last_yolo_ts": 0.0,
        }
        self.result_lock = Lock()  # short critical section only

        # legacy fields kept for minimal breakage
        self.raw_minimap = np.zeros((340, 340, 3), dtype=np.uint8)
        self.processed_minimap = np.zeros((340, 340, 3), dtype=np.uint8)
        self.objects: Dict[int, TrackedObject] = {}
        self.creep_status: Dict[str, Any] = {}
        self.zone_enemy_count: Dict[str, int] = {}
        self.zone_last_ally: Dict[str, float] = {}
        self.last_yolo_ts = 0.0

        self.running = True
        self.frame_count = 0
        self.start_time = 0.0
        self.fps = 0.0
