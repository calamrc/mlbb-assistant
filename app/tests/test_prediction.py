from ..core.domain.prediction import PredictionEngine
from ..core.domain.models import TrackedObject, Position, Team
from ..config import Config, RuntimeConfig


def test_velocity_ema_stable():
    config = Config()
    runtime = RuntimeConfig()
    graph = None  # mock or create
    # For simplicity, create a mock graph or use the real one
    from ..core.domain.minimap_graph import MinimapGraph

    graph = MinimapGraph(config, runtime)

    engine = PredictionEngine(config, graph, runtime)

    # Create synthetic TrackedObject with history
    obj = TrackedObject(track_id=1, team=Team.ENEMY)
    # Add some positions
    obj.history.append(Position(100, 100))
    obj.history.append(Position(105, 105))
    obj.history.append(Position(110, 110))
    obj.real_history.append((0.0, Position(100, 100)))
    obj.real_history.append((1.0, Position(105, 105)))
    obj.real_history.append((2.0, Position(110, 110)))

    fps = 30.0
    creep_status = {}
    zone_enemy_count = {}
    zone_last_ally = {}
    current_ts = 2.0

    pred, speed = engine.predict(
        obj,
        fps,
        creep_status,
        zone_enemy_count,
        zone_last_ally,
        current_ts,
        obj.estimated_role,
        [],
    )

    assert speed < runtime.MAX_HERO_SPEED_PX_PER_SEC
    assert 0 <= pred.x <= 340
    assert 0 <= pred.y <= 340


def test_velocity_for_ally():
    config = Config()
    runtime = RuntimeConfig()
    from ..core.domain.minimap_graph import MinimapGraph

    graph = MinimapGraph(config, runtime)

    engine = PredictionEngine(config, graph, runtime)

    # Create synthetic TrackedObject for ALLY
    obj = TrackedObject(track_id=2, team=Team.ALLY)
    # Add some positions
    obj.history.append(Position(100, 100))
    obj.history.append(Position(105, 105))
    obj.history.append(Position(110, 110))
    obj.real_history.append((0.0, Position(100, 100)))
    obj.real_history.append((1.0, Position(105, 105)))
    obj.real_history.append((2.0, Position(110, 110)))

    fps = 30.0
    creep_status = {}
    zone_enemy_count = {}
    zone_last_ally = {}
    current_ts = 2.0

    pred, speed = engine.predict(
        obj,
        fps,
        creep_status,
        zone_enemy_count,
        zone_last_ally,
        current_ts,
        obj.estimated_role,
        [],
    )

    # Should compute speed for ally
    assert speed > 0  # Since moving
    assert speed < runtime.MAX_HERO_SPEED_PX_PER_SEC
    assert 0 <= pred.x <= 340
    assert 0 <= pred.y <= 340


def test_velocity_ramp_up():
    config = Config()
    runtime = RuntimeConfig()
    from ..core.domain.minimap_graph import MinimapGraph

    graph = MinimapGraph(config, runtime)

    engine = PredictionEngine(config, graph, runtime)

    # Create TrackedObject with accelerating positions (ramp-up)
    obj = TrackedObject(track_id=3, team=Team.ENEMY)
    # Positions: slow start, then faster
    obj.real_history.append((0.0, Position(100, 100)))
    obj.real_history.append((1.0, Position(102, 102)))  # slow
    obj.real_history.append((2.0, Position(106, 104)))  # faster
    obj.real_history.append((3.0, Position(112, 106)))  # even faster

    fps = 30.0
    creep_status = {}
    zone_enemy_count = {}
    zone_last_ally = {}
    current_ts = 3.0

    pred, speed = engine.predict(
        obj,
        fps,
        creep_status,
        zone_enemy_count,
        zone_last_ally,
        current_ts,
        obj.estimated_role,
        [],
    )

    # Speed should be computed and >0
    assert speed > 0
    assert speed < runtime.MAX_HERO_SPEED_PX_PER_SEC
    assert 0 <= pred.x <= 340


def test_missing_enemy_frozen_velocity():
    config = Config()
    runtime = RuntimeConfig()
    from ..core.domain.minimap_graph import MinimapGraph

    graph = MinimapGraph(config, runtime)
    engine = PredictionEngine(config, graph, runtime)

    obj = TrackedObject(track_id=1, team=Team.ENEMY)
    obj.real_history.append((0.0, Position(100, 100)))
    obj.real_history.append((1.0, Position(110, 110)))
    obj.history.append(Position(100, 100))
    obj.history.append(Position(110, 110))

    # Populate velocity memory
    pred, _ = engine.predict(obj, 30.0, {}, {}, {}, 1.0, "unknown")
    vx, vy = engine._velocity_memory[1]
    assert abs(vx - 10.0) < 0.1
    assert abs(vy - 10.0) < 0.1

    # Now missing, predict with frozen velocity
    obj.missing_since = 1.0
    pred2, speed2 = engine.predict(
        obj,
        30.0,
        {},
        {},
        {},
        3.0,
        "unknown",
        use_frozen_velocity=True,
        extrapolate_time=2.0,
    )
    expected_x = 110 + 10 * 2.0  # 130
    expected_y = 110 + 10 * 2.0  # 130
    assert abs(pred2.x - expected_x) < 1
    assert abs(pred2.y - expected_y) < 1
    assert 0 <= pred.y <= 340
