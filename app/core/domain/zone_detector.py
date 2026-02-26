from ...config import Config
from .models import Zone


class ZoneDetector:
    def __init__(self, config: Config, creep_zone_data: dict):
        self.config = config
        self.creep_zone_data = creep_zone_data  # name -> (center, zone_radius)

    def get_zone(self, cx: int, cy: int) -> Zone:
        # Bases
        if cx**2 + (cy - self.config.MINIMAP_SIZE) ** 2 <= self.config.BASE_RADIUS**2:
            return Zone.HOME_BASE
        if (cx - self.config.MINIMAP_SIZE) ** 2 + cy**2 <= self.config.BASE_RADIUS**2:
            return Zone.ENEMY_BASE

        # Creeps - use the larger zone_radius
        for name, (center, r) in self.creep_zone_data.items():
            px, py = center
            if (cx - px) ** 2 + (cy - py) ** 2 <= r * r:
                return getattr(Zone, name, Zone.UNKNOWN)

        # Lanes (unchanged)
        if 0 <= cx <= 170 and 0 <= cy <= 170 and cx + cy <= 170:
            return Zone.TOP_LANE
        if 170 <= cx <= 340 and 170 <= cy <= 340 and cx + cy >= 510:
            return Zone.BOT_LANE
        if (cx < 37 and cy < 240) or (cy < 37 and cx < 240):
            return Zone.TOP_LANE
        if (cx > 303 and cy > 100) or (cy > 303 and cx > 100):
            return Zone.BOT_LANE
        if abs(cx + cy - self.config.MID_LANE_CENTER) < self.config.LANE_HALF_WIDTH:
            return Zone.MID_LANE

        return Zone.UNKNOWN
