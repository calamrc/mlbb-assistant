from enum import Enum, auto
from dataclasses import dataclass, field
from collections import deque
from typing import Optional, List, Tuple


class Team(Enum):
    ALLY = auto()
    USER = auto()
    ENEMY = auto()


class Zone(Enum):
    HOME_BASE = auto()
    ENEMY_BASE = auto()
    ALLY_MOLTEN_FIEND = auto()
    ENEMY_MOLTEN_FIEND = auto()
    ALLY_THUNDER_FENRIR = auto()
    ENEMY_THUNDER_FENRIR = auto()
    ALLY_LITHOWANDERER = auto()
    ENEMY_LITHOWANDERER = auto()
    TURTLE = auto()
    LORD = auto()
    TOP_LANE = auto()
    MID_LANE = auto()
    BOT_LANE = auto()
    ALLY_FIRE_BEETLE = auto()
    ENEMY_FIRE_BEETLE = auto()
    ALLY_LAVA_GOLEM = auto()
    ENEMY_LAVA_GOLEM = auto()
    ALLY_HORNED_LIZARD = auto()
    ENEMY_HORNED_LIZARD = auto()
    ALLY_CRAB = auto()
    ENEMY_CRAB = auto()
    UNKNOWN = auto()


class CreepType(Enum):
    BUFF = auto()
    JUNGLE_CAMP = auto()
    OBJECTIVE = auto()
    LANE = auto()


@dataclass(frozen=True)
class CreepDefinition:
    zone: Zone
    display_name: str
    positions: List[Tuple[int, int]]
    detect_radius: int
    zone_radius: int
    display_color: Tuple[int, int, int]
    respawn_base: int = 90
    creep_type: CreepType = CreepType.JUNGLE_CAMP
    strategic_value: float = 1.0


@dataclass(frozen=True)
class Position:
    x: int
    y: int


@dataclass
class TrackedObject:
    track_id: int
    team: Team
    real_history: deque[tuple[float, Position]] = field(
        default_factory=lambda: deque(maxlen=25)
    )
    history: deque[Position] = field(default_factory=lambda: deque(maxlen=15))
    last_zones: deque = field(default_factory=lambda: deque(maxlen=5))
    last_zone: Zone = Zone.UNKNOWN
    last_seen_ts: float = 0.0
    missing_since: Optional[float] = None
    estimated_role: str = "unknown"
    activity_log: deque = field(default_factory=lambda: deque(maxlen=20))
    last_known_velocity: tuple[float, float] = (0.0, 0.0)
    pred_x: Optional[float] = None
    pred_y: Optional[float] = None
    speed_px_per_sec: float = 0.0
    prob_preds: List[Tuple[float, float]] = field(default_factory=list)
    bbox: Optional[Tuple[int, int, int, int]] = None  # x1, y1, x2, y2
