import heapq
from typing import Dict, List, Tuple
from ...config import Config, RuntimeConfig
from .creep_registry import CREEP_REGISTRY
from .models import CreepType, Zone


class MinimapGraph:
    def __init__(self, config: Config, runtime: RuntimeConfig):
        self.config = config
        self.runtime = runtime
        self.centers = config.ZONE_CENTERS
        self.nodes = list(self.centers.keys())
        self.static_adj = self._build_static_adj()
        self.static_cost = self._precompute_static_costs()

        self.strategic_value: Dict[str, float] = {
            "HOME_BASE": 1.0,
            "ENEMY_BASE": 1.0,
            "TOP_LANE": 2.5,
            "MID_LANE": 2.5,
            "BOT_LANE": 2.5,
        }
        for definition in CREEP_REGISTRY.values():
            self.strategic_value[definition.zone.name] = definition.strategic_value

        # === PHASE 1: Dynamic base-score cache (13 Hz) ===
        self._dynamic_base_scores: Dict[str, float] = {n: 1.0 for n in self.nodes}
        self._dynamic_obj_role_mod: Dict[str, float] = {n: 1.0 for n in self.nodes}
        self._last_dynamic_ts = 0.0

    def update_dynamic_scores(
        self,
        creep_status: dict,
        zone_enemy_count: Dict[str, int],
        zone_last_ally_ts: Dict[str, float],
        current_ts: float,
    ):
        """Precompute everything except role_mod/vel_mod/start_weight."""
        if current_ts - self._last_dynamic_ts < 0.075:
            return
        self._last_dynamic_ts = current_ts

        objective_urgency = (
            4.0
            if any(
                creep_status.get(f"{z}_cd_text", "").isdigit()
                and int(creep_status[f"{z}_cd_text"]) < 30
                for z in ("TURTLE", "LORD")
            )
            else 1.0
        )

        for zone_name in self.nodes:
            base_value, obj_role_mod = self._get_objective_state(
                zone_name, creep_status
            )

            cd_text = creep_status.get(f"{zone_name}_cd_text", "")
            present = creep_status.get(f"{zone_name}_present", False)
            creep_mod = (
                1.0 / self.runtime.GRAPH_ENEMY_PRESENT_PENALTY
                if present
                else self.runtime.GRAPH_CD_LOW_MULTIPLIER
                if cd_text.isdigit() and int(cd_text) < 25
                else self.runtime.GRAPH_CD_MED_MULTIPLIER
                if cd_text.isdigit()
                else 0.8
            )

            occupancy_mod = max(
                0.15,
                1.0
                - zone_enemy_count.get(zone_name, 0)
                * self.runtime.GRAPH_ENEMY_ZONE_PENALTY,
            )
            foggy = (
                current_ts - zone_last_ally_ts.get(zone_name, 0.0)
            ) > self.runtime.GRAPH_FOG_TIMEOUT
            fog_mod = self.runtime.GRAPH_FOG_BOOST if foggy else 1.0

            self._dynamic_base_scores[zone_name] = (
                base_value * creep_mod * occupancy_mod * fog_mod * objective_urgency
            )
            self._dynamic_obj_role_mod[zone_name] = obj_role_mod

    def _build_static_adj(self) -> Dict[str, Dict[str, float]]:
        adj: Dict[str, Dict[str, float]] = {n: {} for n in self.nodes}
        for a in self.nodes:
            for b in self.nodes:
                if a == b:
                    continue
                ax, ay = self.centers[a]
                bx, by = self.centers[b]
                dist = ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
                if dist < 145:
                    weight = max(0.8, dist / 45.0)
                    adj[a][b] = adj[b][a] = weight

        boosts = [
            ("HOME_BASE", "ALLY_FIRE_BEETLE", 0.6),
            ("HOME_BASE", "ALLY_LAVA_GOLEM", 0.7),
            ("HOME_BASE", "TOP_LANE", 0.5),
            ("HOME_BASE", "MID_LANE", 0.5),
            ("ENEMY_BASE", "ENEMY_FIRE_BEETLE", 0.6),
            ("ENEMY_BASE", "ENEMY_LAVA_GOLEM", 0.7),
            ("ENEMY_BASE", "TOP_LANE", 0.5),
            ("ENEMY_BASE", "MID_LANE", 0.5),
            ("MID_LANE", "TURTLE", 0.8),
            ("MID_LANE", "LORD", 0.8),
            ("BOT_LANE", "TURTLE", 0.7),
            ("TOP_LANE", "LORD", 0.7),
            ("ALLY_MOLTEN_FIEND", "MID_LANE", 0.6),
            ("ENEMY_MOLTEN_FIEND", "MID_LANE", 0.6),
        ]
        for a, b, f in boosts:
            if a in adj and b in adj[a]:
                adj[a][b] *= f
                adj[b][a] *= f
        return adj

    def _precompute_static_costs(self) -> Dict[str, Dict[str, float]]:
        return {start: self._dijkstra_static(start) for start in self.nodes}

    def _dijkstra_static(self, start: str) -> Dict[str, float]:
        dist = {n: float("inf") for n in self.nodes}
        dist[start] = 0.0
        pq = [(0.0, start)]
        while pq:
            cost, u = heapq.heappop(pq)
            if cost > dist[u]:
                continue
            for v, w in self.static_adj.get(u, {}).items():
                alt = cost + w
                if alt < dist[v]:
                    dist[v] = alt
                    heapq.heappush(pq, (alt, v))
        return dist

    def _get_objective_state(
        self, zone_name: str, creep_status: dict
    ) -> tuple[float, float]:
        if zone_name not in ("TURTLE", "LORD"):
            return self.strategic_value.get(zone_name, 1.0), 1.0

        cd_text = creep_status.get(f"{zone_name}_cd_text", "")
        present = creep_status.get(f"{zone_name}_present", False)

        if present or (cd_text.isdigit() and int(cd_text) < 25):
            return 12.0, 2.0
        elif cd_text.isdigit() and int(cd_text) <= 60:
            return 4.0, 1.4
        else:
            return 2.5, 1.0

    def get_scored_paths(
        self,
        starts: List[Tuple[str, float]],
        creep_status: dict,
        zone_enemy_count: Dict[str, int],
        zone_last_ally_ts: Dict[str, float],
        current_ts: float,
        role: str = "unknown",
        is_enemy: bool = True,
        velocity: Tuple[float, float] = (0.0, 0.0),
    ) -> List[Tuple[str, float, float]]:
        scored = []

        for start_zone, start_weight in starts:
            if start_zone not in self.static_cost:
                continue
            static_costs = self.static_cost[start_zone]

            for zone_name, path_cost in static_costs.items():
                if path_cost == 0 or path_cost > self.runtime.GRAPH_MAX_PATH_COST:
                    continue

                # PHASE 1 cache hit
                dynamic_mult = self._dynamic_base_scores.get(zone_name, 1.0)
                base_score = dynamic_mult / (path_cost + 0.1)

                # Exact original role_mod logic restored
                if role == "jungler" and zone_name in CREEP_REGISTRY:
                    try:
                        creep_def = CREEP_REGISTRY[Zone[zone_name]]
                        role_mod = (
                            2.8
                            if creep_def.creep_type
                            in (CreepType.BUFF, CreepType.JUNGLE_CAMP)
                            else 1.0
                        )
                    except:
                        role_mod = 1.0
                elif role == "laner":
                    role_mod = self._dynamic_obj_role_mod.get(zone_name, 1.0)
                else:
                    role_mod = 1.0

                vel_mod = 1.0
                if velocity != (0.0, 0.0) and zone_name in self.centers:
                    vx, vy = velocity
                    dx = self.centers[zone_name][0] - self.centers[start_zone][0]
                    dy = self.centers[zone_name][1] - self.centers[start_zone][1]
                    if dx * vx + dy * vy > 0:
                        cos_sim = max(
                            0,
                            (dx * vx + dy * vy)
                            / ((dx**2 + dy**2) ** 0.5 * (vx**2 + vy**2) ** 0.5 + 1e-6),
                        )
                        vel_mod = (
                            1.0
                            + (self.runtime.GRAPH_VELOCITY_ALIGNMENT_MAX_BONUS - 1.0)
                            * cos_sim
                        )

                final_score = base_score * role_mod * vel_mod * start_weight
                scored.append((zone_name, final_score, path_cost))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:5]
