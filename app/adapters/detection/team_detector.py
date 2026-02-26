import cv2
import numpy as np
from ...config import Config, RuntimeConfig
from ...core.domain.models import Team


class TeamDetector:
    def __init__(self, config: Config, runtime: RuntimeConfig):
        self.config = config
        self.runtime = runtime
        self.team_memory: dict[int, Team] = {}

    def _sample_glow_ring(
        self, minimap: np.ndarray, cx: int, cy: int, all_centers: list[tuple[int, int]]
    ) -> tuple[np.ndarray | None, int]:
        inner_r, outer_r = 17, 20
        y, x = np.ogrid[0 : self.config.MINIMAP_SIZE, 0 : self.config.MINIMAP_SIZE]
        dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        mask = (dist >= inner_r) & (dist <= outer_r)

        if all_centers:
            exclusion = np.zeros_like(mask, dtype=bool)
            for ox, oy in all_centers:
                if abs(ox - cx) < 8 and abs(oy - cy) < 8:  # self
                    continue
                other_dist = np.sqrt((x - ox) ** 2 + (y - oy) ** 2)
                exclusion |= other_dist <= 22
            mask &= ~exclusion

        pixels = minimap[mask].copy()
        return (pixels if len(pixels) > 15 else None), len(pixels)

    def _color_score(self, pixels: np.ndarray | None) -> tuple[Team, float]:
        if pixels is None or len(pixels) < 15:
            return Team.ENEMY, 0.0

        hsv = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)

        user_mask = (
            (hsv[:, 0] >= 55)
            & (hsv[:, 0] <= 80)
            & (hsv[:, 1] >= 75)
            & (hsv[:, 2] >= 165)
        )
        ally_mask = (
            (hsv[:, 0] >= 85)
            & (hsv[:, 0] <= 115)
            & (hsv[:, 1] >= 75)
            & (hsv[:, 2] >= 165)
        )
        enemy_mask = (
            (hsv[:, 0] >= 165)
            & (hsv[:, 0] <= 179)
            & (hsv[:, 1] >= 115)
            & (hsv[:, 2] >= 165)
        )

        user_count = np.sum(user_mask)
        ally_count = np.sum(ally_mask)
        enemy_count = np.sum(enemy_mask)

        total = user_count + ally_count + enemy_count
        if total == 0:
            return Team.ENEMY, 0.0

        if user_count > ally_count and user_count > enemy_count:
            winner = Team.USER
        elif ally_count >= enemy_count:
            winner = Team.ALLY
        else:
            winner = Team.ENEMY

        confidence = max(user_count, ally_count, enemy_count) / total * 100
        return winner, confidence

    def get_team(
        self,
        minimap: np.ndarray,
        cx: int,
        cy: int,
        track_id: int,
        all_centers: list[tuple[int, int]],
    ) -> Team:
        pixels, num_pixels = self._sample_glow_ring(minimap, cx, cy, all_centers)
        current, conf = self._color_score(pixels)

        if num_pixels >= 18:
            self.team_memory[track_id] = current

        return self.team_memory.get(track_id, current)
