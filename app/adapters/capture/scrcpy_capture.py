import subprocess
import time
import numpy as np
from typing import Optional
from mss import mss
from ...core.interfaces.capture_adapter import CaptureAdapter
from ...config import Config


class ScrcpyCapture(CaptureAdapter):
    def __init__(self, config: Config):
        self.config = config
        self.scrcpy_proc = None
        self.mss_instance = None
        self.monitor = {
            "top": config.CAPTURE_TOP,
            "left": config.CAPTURE_LEFT,
            "width": config.CAPTURE_WIDTH,
            "height": config.CAPTURE_HEIGHT,
        }

    def start(self) -> None:
        print("ScrcpyCapture start")
        # Kill any old scrcpy
        subprocess.run(["pkill", "-9", "scrcpy"], stderr=subprocess.DEVNULL)

        scrcpy_cmd = [
            "scrcpy",
            f"--crop={self.config.MINIMAP_SIZE}:{self.config.MINIMAP_SIZE}:0:120",
            f"--max-size={self.config.MINIMAP_SIZE}",
            "--max-fps=30",
            "--video-bit-rate=8000000",
            "--no-control",
            "--no-audio",
            "--window-borderless",
            "--always-on-top",
            "--window-x=0",
            "--window-y=0",
            "--window-title=MLBB-Minimap",
        ]
        print("About to Popen scrcpy")
        self.scrcpy_proc = subprocess.Popen(
            scrcpy_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        print("Popen done, sleeping")
        time.sleep(4)  # Allow scrcpy to start
        print("sleep done, creating mss")
        self.mss_instance = mss()
        print("mss done")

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
        if self.scrcpy_proc and self.scrcpy_proc.poll() is None:
            try:
                self.scrcpy_proc.terminate()
                self.scrcpy_proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self.scrcpy_proc.kill()
        if self.mss_instance:
            self.mss_instance.close()
