from ...config import Config, RuntimeConfig
from .models import TrackedObject
from .minimap_graph import MinimapGraph
from typing import Dict


class MissingEnemyPredictor:
    def __init__(self, config: Config, graph: MinimapGraph, runtime: RuntimeConfig):
        self.config = config
        self.graph = graph
        self.runtime = runtime

    def predict(
        self,
        enemy: TrackedObject,
        current_ts: float,
        creep_status: dict,
        zone_enemy_count: Dict[str, int],
        zone_last_ally_ts: Dict[str, float],
    ) -> list:
        if not enemy.missing_since or current_ts - enemy.missing_since > 35:
            return []

        starts = []
        for ts, zone in list(enemy.last_zones)[-3:]:
            decay = self.runtime.GRAPH_MISSING_DECAY_PER_SEC ** (current_ts - ts)
            starts.append((zone.name, decay))

        paths = self.graph.get_scored_paths(
            starts=starts,
            creep_status=creep_status,
            zone_enemy_count=zone_enemy_count,
            zone_last_ally_ts=zone_last_ally_ts,
            current_ts=current_ts,
            role=enemy.estimated_role,
            is_enemy=True,
            velocity=(0.0, 0.0),
        )

        if not paths:
            return []

        total = sum(s for _, s, _ in paths) or 1.0
        top = [
            (
                name,
                round(s / total * 100),
                self._intent(name, creep_status.get(f"{name}_cd_text", "")),
            )
            for name, s, _ in paths[:3]
        ]
        return top

    def _intent(self, zone: str, cd: str) -> str:
        if cd and cd.isdigit():
            return f"-> contest ({cd}s)"
        if any(
            x in zone for x in ("FIEND", "GOLEM", "LIZARD", "CRAB", "LITHOWANDERER")
        ):
            return "-> farming"
        if "TURTLE" in zone or "LORD" in zone:
            return "-> objective"
        return "-> gank"
