from abc import ABC, abstractmethod
import numpy as np
from typing import Optional


class CaptureAdapter(ABC):
    """Abstract base class for capture adapters (scrcpy, mss, adb, etc.)"""

    @abstractmethod
    def start(self) -> None:
        """Start the capture process (e.g., launch scrcpy, prepare mss)"""
        pass

    @abstractmethod
    def capture_frame(self) -> Optional[np.ndarray]:
        """Capture a single frame, return BGR np.ndarray or None if failed"""
        pass

    @abstractmethod
    def stop(self) -> None:
        """Stop the capture process and cleanup"""
        pass
