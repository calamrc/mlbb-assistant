from ..core.domain.zone_detector import ZoneDetector
from ..config import Config


def test_zone_detection():
    config = Config()
    creep_zone_data = {
        "ALLY_MOLTEN_FIEND": ((50, 50), 20),
        "ENEMY_MOLTEN_FIEND": ((170, 170), 20),
    }
    detector = ZoneDetector(config, creep_zone_data)

    # Test zone classification
    zone = detector.get_zone(100, 100)
    assert zone is not None

    # For creeps
    zone = detector.get_zone(50, 50)
    assert zone.name == "ALLY_MOLTEN_FIEND"
