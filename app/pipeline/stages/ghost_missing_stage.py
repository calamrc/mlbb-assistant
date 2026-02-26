from ...core.interfaces.pipeline_stage import PipelineStage, FrameContext
from ...core.domain.prediction import PredictionEngine
from ...core.domain.missing_predictor import MissingEnemyPredictor
from ...core.domain.models import Team


class GhostMissingStage(PipelineStage):
    def __init__(
        self,
        prediction_engine: PredictionEngine,
        missing_predictor: MissingEnemyPredictor,
    ):
        self.prediction_engine = prediction_engine
        self.missing_predictor = missing_predictor

    def process(self, ctx: FrameContext) -> FrameContext:
        # Calculate actual FPS from recent object histories
        actual_fps = 30.0  # fallback
        if ctx.objects:
            all_timestamps = []
            for obj in ctx.objects.values():
                if len(obj.real_history) >= 2:
                    # Get timestamps from recent history (last 2 seconds)
                    recent_ts = [
                        ts for ts, _ in obj.real_history if ctx.current_ts - ts <= 2.0
                    ]
                    if len(recent_ts) >= 2:
                        all_timestamps.extend(recent_ts)

            if len(all_timestamps) >= 4:  # Need several samples
                all_timestamps.sort()
                # Calculate average frame interval
                intervals = [
                    all_timestamps[i + 1] - all_timestamps[i]
                    for i in range(len(all_timestamps) - 1)
                ]
                avg_interval = sum(intervals) / len(intervals)
                if avg_interval > 0:
                    actual_fps = 1.0 / avg_interval
                    actual_fps = min(
                        max(actual_fps, 10.0), 60.0
                    )  # clamp to reasonable range

        for obj in list(ctx.objects.values()):
            if obj.team != Team.ENEMY:
                continue

            if obj.missing_since is None:
                if obj.last_seen_ts < ctx.current_ts - 0.12 and obj.real_history:
                    obj.missing_since = obj.last_seen_ts
                    obj.ghost_start_pos = obj.real_history[-1][1]
                else:
                    continue

            time_missing = ctx.current_ts - obj.missing_since
            if time_missing > 2.5:
                continue

            # Compute ghost prediction
            ghost_pred, _ = self.prediction_engine.predict(
                obj,
                actual_fps,
                ctx.creep_status,
                ctx.zone_enemy_count,
                ctx.zone_last_ally,
                ctx.current_ts,
                obj.estimated_role,
                [],  # no visible heroes for ghost
                extrapolate_time=time_missing,
                is_ghost=True,
            )
            obj.ghost_pred_x = ghost_pred.x
            obj.ghost_pred_y = ghost_pred.y

            # Compute probability dots
            obj.prob_preds = self.missing_predictor.predict(
                obj,
                ctx.current_ts,
                ctx.creep_status,
                ctx.zone_enemy_count,
                ctx.zone_last_ally,
            )

        return ctx
