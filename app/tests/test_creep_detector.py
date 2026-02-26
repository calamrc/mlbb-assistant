import numpy as np
from ..core.domain.creep_detectors import BaseCreepDetector, CreepConfig
from ..config import RuntimeConfig


def test_creep_detector_analyze_fast():
    config = CreepConfig(
        name="test_creep",
        display_name="Test Creep",
        positions=[(50, 50)],
        detect_radius=10,
        zone_radius=20,
        display_color=(255, 0, 0),
    )
    runtime = RuntimeConfig()
    detector = BaseCreepDetector(config, None, runtime)

    # Mock frame with white dot at position
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    frame[50, 50] = [255, 255, 255]

    result = detector.analyze_fast(frame)
    assert isinstance(result, dict)
    assert "test_creep_present" in result
