import numpy as np
from ...config import Config, RuntimeConfig
from .models import TrackedObject, Position, Team
from .minimap_graph import MinimapGraph
from typing import Dict, List, Optional


class PredictionEngine:
    def __init__(
        self,
        config: Config,
        graph: MinimapGraph,
        runtime: RuntimeConfig,
    ):
        self.config = config
        self.graph = graph
        self.runtime = runtime
        self._velocity_memory: dict[int, tuple[float, float]] = {}
        self._speed_memory: dict[int, float] = {}
        self._hero_bias_memory: dict[int, tuple[float, float]] = {}

    def predict(
        self,
        obj: TrackedObject,
        fps: float,
        creep_status: dict,
        zone_enemy_count: Dict[str, int],
        zone_last_ally_ts: Dict[str, float],
        current_ts: float,
        role: str = "unknown",
        visible_heroes: Optional[List] = None,
        extrapolate_time: Optional[float] = None,
        use_frozen_velocity: bool = False,
    ) -> tuple[Position, float]:
        if visible_heroes is None:
            visible_heroes = []

        if len(obj.real_history) < self.runtime.VELOCITY_MIN_SAMPLES:
            pos = obj.real_history[-1][1] if obj.real_history else Position(0, 0)
            return pos, 0.0

        tid = obj.track_id

        # === VELOCITY ===
        if use_frozen_velocity:
            smooth_vx, smooth_vy = self._velocity_memory.get(tid, (0.0, 0.0))
        else:
            window = self.runtime.VELOCITY_WINDOW_SEC
            ts_list = np.array(
                [ts for ts, _ in obj.real_history if current_ts - ts <= window]
            )
            x_list = np.array(
                [p.x for ts, p in obj.real_history if current_ts - ts <= window]
            )
            y_list = np.array(
                [p.y for ts, p in obj.real_history if current_ts - ts <= window]
            )

            if len(ts_list) < self.runtime.VELOCITY_MIN_SAMPLES:
                return obj.real_history[-1][1], 0.0

            dt = ts_list[-1] - ts_list[0]
            if dt < 0.03:
                return obj.real_history[-1][1], 0.0

            vx = (x_list[-1] - x_list[0]) / dt
            vy = (y_list[-1] - y_list[0]) / dt

            if tid in self._velocity_memory:
                prev_vx, prev_vy = self._velocity_memory[tid]
                dot = vx * prev_vx + vy * prev_vy
                alpha = self.runtime.VELOCITY_EMA_ALPHA if dot >= 0 else 0.6
                smooth_vx = alpha * vx + (1 - alpha) * prev_vx
                smooth_vy = alpha * vy + (1 - alpha) * prev_vy
            else:
                smooth_vx = vx
                smooth_vy = vy
            self._velocity_memory[tid] = (smooth_vx, smooth_vy)

        velocity_mag = (smooth_vx**2 + smooth_vy**2) ** 0.5
        if tid not in self._speed_memory:
            self._speed_memory[tid] = velocity_mag
        else:
            self._speed_memory[tid] = (
                0.78 * velocity_mag + 0.22 * self._speed_memory[tid]
            )

        pure_speed = min(
            self._speed_memory[tid], self.runtime.MAX_HERO_SPEED_PX_PER_SEC
        )

        if self.runtime.CONSOLE_VERBOSE:
            print(
                f"[VELOCITY] tid={tid} speed={pure_speed:.1f} frozen={use_frozen_velocity}"
            )

        if pure_speed < self.runtime.PREDICTION_JITTER_THRESHOLD:
            return obj.real_history[-1][1], 0.0

        use_time = (
            extrapolate_time
            if extrapolate_time is not None
            else self.config.PREDICTION_SECONDS
        )

        base_pos = obj.real_history[-1][1]
        pred_x = base_pos.x + smooth_vx * use_time
        pred_y = base_pos.y + smooth_vy * use_time

        if not use_frozen_velocity:
            # === GRAPH BIAS v1.5 – ALIGNMENT-GATED (no blind bottom pull) ===
            if (
                obj.team == Team.ENEMY
                and self.runtime.PRED_GRAPH_BIAS
                and pure_speed > self.runtime.MIN_SPEED_FOR_GRAPH_BIAS
            ):
                starts = []
                for ts, zone in list(obj.last_zones)[-3:]:
                    decay = self.runtime.GRAPH_MISSING_DECAY_PER_SEC ** (
                        current_ts - ts
                    )
                    starts.append((zone.name, decay))

                paths = self.graph.get_scored_paths(
                    starts=starts,
                    creep_status=creep_status,
                    zone_enemy_count=zone_enemy_count,
                    zone_last_ally_ts=zone_last_ally_ts,
                    current_ts=current_ts,
                    role=role,
                    is_enemy=True,
                    velocity=(smooth_vx, smooth_vy),
                )

                if paths:
                    top_zone, top_score, _ = paths[0]
                    if top_zone in self.config.ZONE_CENTERS:
                        tx, ty = self.config.ZONE_CENTERS[top_zone]

                        # alignment gate (cosine similarity)
                        dx_zone = tx - base_pos.x
                        dy_zone = ty - base_pos.y
                        zone_dist = (dx_zone**2 + dy_zone**2) ** 0.5 + 1e-6
                        alignment = (smooth_vx * dx_zone + smooth_vy * dy_zone) / (
                            pure_speed * zone_dist
                        )

                        if alignment > self.runtime.GRAPH_BIAS_ALIGNMENT_GATE:
                            bias_strength = self.runtime.GRAPH_BIAS_VISIBLE_STRENGTH
                            new_x = pred_x * (1 - bias_strength) + tx * bias_strength
                            new_y = pred_y * (1 - bias_strength) + ty * bias_strength

                            dx = new_x - pred_x
                            dy = new_y - pred_y
                            pull_dist = (dx**2 + dy**2) ** 0.5
                            if (
                                pull_dist < self.runtime.GRAPH_BIAS_MIN_PULL_PX
                                and pull_dist > 3
                            ):
                                scale = self.runtime.GRAPH_BIAS_MIN_PULL_PX / pull_dist
                                new_x = pred_x + dx * scale
                                new_y = pred_y + dy * scale

                            pred_x, pred_y = new_x, new_y

                            if self.runtime.CONSOLE_VERBOSE:
                                print(
                                    f"[GRAPH BIAS] tid={tid} → {top_zone} align={alignment:.2f} pull={pull_dist:.1f}px"
                                )

            # HERO INFLUENCE v1.4 (unchanged – subtle repel)
            if (
                not use_frozen_velocity
                and self.runtime.PRED_HERO_INFLUENCE
                and pure_speed > self.runtime.MIN_SPEED_FOR_HERO_INFLUENCE
                and visible_heroes
            ):
                hero_bias_x = hero_bias_y = total_weight = 0.0
                cx, cy = base_pos.x, base_pos.y
                for hx, hy, h_team, h_role in visible_heroes:
                    if abs(hx - cx) < 12 and abs(hy - cy) < 12:
                        continue
                    dx = hx - cx
                    dy = hy - cy
                    dist = (dx**2 + dy**2) ** 0.5
                    if dist > 130 or dist < 15:
                        continue
                    alignment = (smooth_vx * dx + smooth_vy * dy) / (
                        pure_speed * dist + 1e-6
                    )
                    if alignment < self.runtime.HERO_INFLUENCE_ALIGNMENT_GATE:
                        continue

                    strength = (
                        alignment
                        * (1.0 - (dist / 130.0) ** 2)
                        * self.runtime.HERO_INFLUENCE_STRENGTH
                    )

                    if h_team == obj.team:
                        bias_x = hx
                        bias_y = hy
                        mul = 1.4
                    else:
                        bias_x = 2 * cx - hx
                        bias_y = 2 * cy - hy
                        mul = 1.2

                    hero_bias_x += bias_x * strength * mul
                    hero_bias_y += bias_y * strength * mul
                    total_weight += strength * mul

                if total_weight > 0:
                    total_weight = min(
                        total_weight, self.runtime.HERO_INFLUENCE_TOTAL_CAP
                    )
                    if tid not in self._hero_bias_memory:
                        self._hero_bias_memory[tid] = (hero_bias_x, hero_bias_y)
                    else:
                        px, py = self._hero_bias_memory[tid]
                        hero_bias_x = (
                            self.runtime.HERO_BIAS_EMA_ALPHA * hero_bias_x
                            + (1 - self.runtime.HERO_BIAS_EMA_ALPHA) * px
                        )
                        hero_bias_y = (
                            self.runtime.HERO_BIAS_EMA_ALPHA * hero_bias_y
                            + (1 - self.runtime.HERO_BIAS_EMA_ALPHA) * py
                        )
                        self._hero_bias_memory[tid] = (hero_bias_x, hero_bias_y)

                    pred_x = (
                        pred_x * (1 - total_weight)
                        + (hero_bias_x / total_weight) * total_weight
                    )
                    pred_y = (
                        pred_y * (1 - total_weight)
                        + (hero_bias_y / total_weight) * total_weight
                    )

        final_x = round(max(0, min(self.config.MINIMAP_SIZE - 1, pred_x)))
        final_y = round(max(0, min(self.config.MINIMAP_SIZE - 1, pred_y)))
        return Position(final_x, final_y), pure_speed
