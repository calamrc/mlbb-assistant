import numpy as np
from typing import Optional
from mss import mss
from .core.interfaces.capture_adapter import CaptureAdapter
from .config import Config


class MssCapture(CaptureAdapter):
    def __init__(self, config: Config):
        self.config = config
        self.mss_instance = None
        self.monitor = {
            "top": config.CAPTURE_TOP,
            "left": config.CAPTURE_LEFT,
            "width": config.CAPTURE_WIDTH,
            "height": config.CAPTURE_HEIGHT,
        }

    def start(self) -> None:
        self.mss_instance = mss()

    def capture_frame(self) -> Optional[np.ndarray]:
        if self.mss_instance is None:
            return None
        try:
            screenshot = self.mss_instance.grab(self.monitor)
            frame = np.ascontiguousarray(np.array(screenshot)[:, :, :3])
            return frame
        except Exception:
            return None

    def stop(self) -> None:
        if self.mss_instance:
            self.mss_instance.close()
