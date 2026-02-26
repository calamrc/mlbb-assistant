from ...core.interfaces.pipeline_stage import PipelineStage, FrameContext
from ...adapters.visualization.visualizer import Visualizer
from ...core.domain.models import Team, Zone
from ...config import Config, RuntimeConfig


class VisualizerStage(PipelineStage):
    def __init__(
        self,
        config: Config,
        runtime_config: RuntimeConfig,
        visualizer: Visualizer,
        graph,
    ):
        self.config = config
        self.runtime_config = runtime_config
        self.visualizer = visualizer
        self.graph = graph

    def process(self, ctx: FrameContext) -> FrameContext:
        # Draw boxes
        if self.runtime_config.VIZ_BOXES:
            if self.runtime_config.CONSOLE_VERBOSE:
                print(
                    f"Drawing {len([obj for obj in ctx.objects.values() if obj.real_history])} boxes"
                )
            for obj in ctx.objects.values():
                if not obj.real_history:
                    continue
                if obj.bbox is None:
                    continue

                pos = obj.real_history[-1][1]
                if obj.bbox:
                    x1, y1, x2, y2 = obj.bbox
                else:
                    x1, y1, x2, y2 = (
                        pos.x - 10,
                        pos.y - 10,
                        pos.x + 10,
                        pos.y + 10,
                    )  # approximate box
                color = (
                    (147, 225, 136)
                    if obj.team == Team.USER
                    else (236, 195, 128)
                    if obj.team == Team.ALLY
                    else (131, 83, 220)
                )
                self.visualizer.draw_box(ctx.annotated_frame, x1, y1, x2, y2, color)

        # Draw predictions
        if self.runtime_config.VIZ_PREDICTIONS:
            for obj in ctx.objects.values():
                if obj.pred_x is not None:
                    pos = obj.real_history[-1][1]
                    color = (
                        (128, 128, 255) if obj.missing_since else None
                    )  # ghost color
                    self.visualizer.draw_prediction(
                        ctx.annotated_frame,
                        pos.x,
                        pos.y,
                        obj.pred_x,
                        obj.pred_y,
                        color=color,
                    )

        # Draw probability dots
        if self.runtime_config.VIZ_PROB_DOTS:
            for obj in ctx.objects.values():
                if obj.team == Team.ENEMY and obj.prob_preds:
                    self.visualizer.draw_probability_dots(
                        ctx.annotated_frame, obj.prob_preds, ctx.creep_status
                    )

        # Draw creeps
        if self.runtime_config.VIZ_CREEPS:
            self.visualizer.draw_creeps(ctx.annotated_frame, ctx.creep_status)

        # Draw graph
        if self.runtime_config.VIZ_GRAPH:
            self.visualizer.draw_graph(ctx.annotated_frame, self.graph)

        # Draw probability dots
        if self.runtime_config.VIZ_PROB_DOTS:
            for obj in ctx.objects.values():
                if obj.team == Team.ENEMY and obj.prob_preds:
                    self.visualizer.draw_probability_dots(
                        ctx.annotated_frame, obj.prob_preds, ctx.creep_status
                    )

        # Draw info panels
        if self.runtime_config.VIZ_INFO_PANELS:
            if self.runtime_config.CONSOLE_VERBOSE:
                print(
                    f"Drawing {len([obj for obj in ctx.objects.values() if obj.real_history])} info panels"
                )
            for obj in ctx.objects.values():
                if not obj.real_history:
                    continue
                if obj.bbox is None:
                    continue

                pos = obj.real_history[-1][1]
                if obj.bbox:
                    x1, y1, x2, y2 = obj.bbox
                else:
                    x1, y1, x2, y2 = pos.x - 10, pos.y - 10, pos.x + 10, pos.y + 10
                zone_str = (
                    obj.last_zone.name.replace("_", " ")
                    if obj.last_zone != Zone.UNKNOWN
                    else "UNKNOWN"
                )
                coords_str = f"({pos.x}, {pos.y})"
                spd_str = f"SPD:{obj.speed_px_per_sec:.1f}"
                dest_str = None  # calculate if needed
                track_id = obj.track_id
                self.visualizer.draw_hero_info(
                    ctx.annotated_frame,
                    x1,
                    y1,
                    x2,
                    y2,
                    zone_str,
                    coords_str,
                    spd_str,
                    dest_str,
                    track_id,
                )

        return ctx
