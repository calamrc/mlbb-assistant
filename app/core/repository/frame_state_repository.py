import numpy as np
from threading import Lock
from typing import Dict, Any
import time

from ..interfaces.pipeline_stage import FrameContext


class FrameStateRepository:
    def __init__(self):
        # Double-buffering for thread safety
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
        self.result_lock = Lock()

        # For OCR merge (zero behavior change)
        self.raw_minimap = np.zeros((340, 340, 3), dtype=np.uint8)

    def update(self, ctx: FrameContext):
        """Atomic update with double-buffer swap"""
        back = 1 - self.buffer_idx
        np.copyto(self.minimap_buffers[back], ctx.annotated_frame)

        snapshot = {
            "objects": dict(ctx.objects),
            "creep_status": ctx.creep_status.copy(),
            "zone_last_ally": ctx.zone_last_ally.copy(),
            "last_yolo_ts": time.time(),
        }

        with self.result_lock:
            self.buffer_idx = back
            self.frame_result = snapshot
            self.raw_minimap = ctx.raw_frame.copy()

    def get_latest(self) -> Dict[str, Any]:
        """Thread-safe access to latest frame state for GUI"""
        with self.result_lock:
            return self.frame_result.copy()

    def get_minimap_buffer(self) -> np.ndarray:
        """Get current front buffer for drawing"""
        with self.result_lock:
            return self.minimap_buffers[self.buffer_idx]
