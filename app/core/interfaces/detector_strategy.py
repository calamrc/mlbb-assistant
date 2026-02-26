from abc import ABC, abstractmethod
from typing import Dict, Any


class DetectorStrategy(ABC):
    """Abstract base class for detector strategies (e.g., creep detection strategies)"""

    @abstractmethod
    def analyze(self, frame: Any) -> Dict[str, Any]:
        """Analyze the frame and return detection results"""
        pass
