import json
import os
from dataclasses import dataclass, field


@dataclass
class RuntimeConfig:
    """Mutable runtime config - saved/loaded automatically"""

    PERF_TIER: str = "Low"
    FRAME_SKIP: int = 5
    MAX_OBJECTS: int = 12

    # TIME-BASED VELOCITY - PURE & STABLE
    VELOCITY_WINDOW_SEC: float = 2.0
    VELOCITY_MIN_SAMPLES: int = 2
    VELOCITY_EMA_ALPHA: float = 0.45
    MAX_HERO_SPEED_PX_PER_SEC: float = 56.0
    MIN_SPEED_FOR_GRAPH_BIAS: float = 3.0

    # GRAPH BIAS v1.5 – ALIGNMENT-GATED (no more blind bottom pull)
    GRAPH_BIAS_VISIBLE_STRENGTH: float = 0.68
    GRAPH_BIAS_MIN_PULL_PX: float = field(default=18.0)
    GRAPH_BIAS_ALIGNMENT_GATE: float = 0.55  # cos(theta) > 0.55 ≈ ±55° cone

    # HERO INFLUENCE v1.4 (stable)
    HERO_INFLUENCE_STRENGTH: float = 0.11
    HERO_INFLUENCE_ALIGNMENT_GATE: float = 0.58
    HERO_INFLUENCE_TOTAL_CAP: float = 0.28
    HERO_BIAS_EMA_ALPHA: float = 0.89
    MIN_SPEED_FOR_HERO_INFLUENCE: float = 7.5

    # ENEMY PREDICTION
    GRAPH_ENEMY_ZONE_PENALTY: float = 0.22
    GRAPH_FOG_BOOST: float = 1.55
    GRAPH_MISSING_DECAY_PER_SEC: float = 0.93
    GRAPH_FOG_TIMEOUT: float = 18.0

    # GRAPH
    GRAPH_MAX_PATH_COST: float = 7.5
    GRAPH_ENEMY_PRESENT_PENALTY: float = 5.0
    GRAPH_CD_LOW_MULTIPLIER: float = 5.0
    GRAPH_CD_MED_MULTIPLIER: float = 3.0
    GRAPH_OBJECTIVE_URGENCY_MULTIPLIER: float = 4.0
    GRAPH_VELOCITY_ALIGNMENT_MAX_BONUS: float = 1.8
    GRAPH_BIAS_BLEND_WEIGHTS: list[float] = field(
        default_factory=lambda: [0.55, 0.30, 0.15]
    )

    # PREDICTION - PURE VELOCITY
    PREDICTION_JITTER_THRESHOLD: float = 1.0
    MIN_WALK_SPEED_PX_PER_SEC: float = 10.0

    # OBJECT MANAGEMENT
    STALE_OBJECT_TIMEOUT: float = 1.0

    # VISUALIZATION TOGGLES
    VIZ_BOXES: bool = False
    VIZ_PREDICTIONS: bool = True
    VIZ_GHOSTS: bool = True
    VIZ_CREEPS: bool = False
    VIZ_INFO_PANELS: bool = True
    VIZ_GRAPH: bool = False
    VIZ_PROB_DOTS: bool = False

    # FEATURE TOGGLES
    CREEP_BW: bool = True
    CREEP_OCR: bool = True
    PRED_VELOCITY: bool = True
    PRED_GRAPH_BIAS: bool = True
    PRED_HERO_INFLUENCE: bool = False
    CONSOLE_VERBOSE: bool = False
    SAVE_DEBUG_IMAGES: bool = False

    _filename: str = "user_config.json"

    def save(self):
        data = {k: v for k, v in self.__dict__.items() if not k.startswith("_")}
        with open(self._filename, "w") as f:
            json.dump(data, f, indent=2)

    def load(self):
        if not os.path.exists(self._filename):
            return
        try:
            with open(self._filename) as f:
                data = json.load(f)
            for k, v in data.items():
                if hasattr(self, k):
                    setattr(self, k, v)
        except Exception as e:
            print(f"⚠️ Failed to load user_config.json: {e}")

    def reset_to_default(self):
        default = RuntimeConfig()
        for k in list(self.__dict__):
            if not k.startswith("_"):
                setattr(self, k, getattr(default, k))
        print("✅ Reset all parameters to defaults")
        self.save()
