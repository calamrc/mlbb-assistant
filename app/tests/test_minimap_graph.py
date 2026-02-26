from ..core.domain.minimap_graph import MinimapGraph
from ..config import Config, RuntimeConfig


def test_minimap_graph_scoring():
    config = Config()
    runtime = RuntimeConfig()
    graph = MinimapGraph(config, runtime)

    # Mock inputs
    starts = [(0, 0)]
    velocity_vector = (1.0, 1.0)
    creep_status = {"top_creep": {"state": "present"}}
    zone_enemy_count = {"top": 1}
    role = "carry"

    paths = graph.get_scored_paths(
        starts, velocity_vector, creep_status, zone_enemy_count, role
    )
    assert isinstance(paths, list)
    if paths:
        assert len(paths[0]) == 2  # score and path
