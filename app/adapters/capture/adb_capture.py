import subprocess
import numpy as np
import cv2
from typing import Optional
from .core.interfaces.capture_adapter import CaptureAdapter
from .config import Config


class AdbCapture(CaptureAdapter):
    def __init__(self, config: Config):
        self.config = config
        self.crop_x = 0  # Assuming top-left crop for minimap
        self.crop_y = 120
        self.crop_w = config.MINIMAP_SIZE
        self.crop_h = config.MINIMAP_SIZE

    def start(self) -> None:
        # No special start needed for ADB
        pass

    def capture_frame(self) -> Optional[np.ndarray]:
        try:
            # ADB screencap to stdout
            result = subprocess.run(
                ["adb", "exec-out", "screencap", "-p"],
                capture_output=True,
                check=True,
                timeout=2.0,
            )
            # Decode PNG from stdout
            nparr = np.frombuffer(result.stdout, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is None:
                return None
            # Crop to minimap area (assuming device resolution matches config)
            cropped = img[
                self.crop_y : self.crop_y + self.crop_h,
                self.crop_x : self.crop_x + self.crop_w,
            ]
            return cropped
        except (subprocess.SubprocessError, cv2.error):
            return None

    def stop(self) -> None:
        # No cleanup needed
        pass
