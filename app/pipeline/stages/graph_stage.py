from ...core.interfaces.pipeline_stage import PipelineStage, FrameContext
from ...core.domain.minimap_graph import MinimapGraph


class GraphStage(PipelineStage):
    def __init__(self, graph: MinimapGraph):
        self.graph = graph

    def process(self, ctx: FrameContext) -> FrameContext:
        self.graph.update_dynamic_scores(
            ctx.creep_status, ctx.zone_enemy_count, ctx.zone_last_ally, ctx.current_ts
        )
        return ctx
