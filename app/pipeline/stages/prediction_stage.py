from ...core.interfaces.pipeline_stage import PipelineStage, FrameContext
from ...core.domain.prediction import PredictionEngine
from ...core.domain.missing_predictor import MissingEnemyPredictor
from ...core.domain.models import Team
from ...config import Config


class PredictionStage(PipelineStage):
    def __init__(
        self,
        config: Config,
        prediction_engine: PredictionEngine,
        missing_predictor: MissingEnemyPredictor,
    ):
        self.config = config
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

        # Set missing_since for enemies
        for obj in list(ctx.objects.values()):
            if (
                obj.team == Team.ENEMY
                and obj.missing_since is None
                and obj.last_seen_ts < ctx.current_ts - 0.12
                and obj.real_history
            ):
                obj.missing_since = obj.last_seen_ts

        visible_heroes = [
            (
                o.real_history[-1][1].x,
                o.real_history[-1][1].y,
                o.team,
                o.estimated_role,
            )
            for o in ctx.objects.values()
            if o.real_history and o.last_seen_ts > ctx.current_ts - 0.1
        ]

        for obj in ctx.objects.values():
            if obj.team == Team.ENEMY and obj.missing_since is not None:
                time_missing = ctx.current_ts - obj.missing_since
                if time_missing < self.prediction_engine.runtime.GHOST_TIMEOUT:
                    extrapolate_time = min(
                        3.0, self.config.PREDICTION_SECONDS + time_missing
                    )
                    pred, speed_px_per_sec = self.prediction_engine.predict(
                        obj,
                        actual_fps,
                        ctx.creep_status,
                        ctx.zone_enemy_count,
                        ctx.zone_last_ally,
                        ctx.current_ts,
                        obj.estimated_role,
                        [],  # no visible heroes for missing
                        extrapolate_time,
                        use_frozen_velocity=True,
                    )
                    obj.prob_preds = self.missing_predictor.predict(
                        obj,
                        ctx.current_ts,
                        ctx.creep_status,
                        ctx.zone_enemy_count,
                        ctx.zone_last_ally,
                    )
                else:
                    continue  # no prediction for long missing
            else:
                pred, speed_px_per_sec = self.prediction_engine.predict(
                    obj,
                    actual_fps,
                    ctx.creep_status,
                    ctx.zone_enemy_count,
                    ctx.zone_last_ally,
                    ctx.current_ts,
                    obj.estimated_role,
                    visible_heroes,
                )

            obj.pred_x = pred.x
            obj.pred_y = pred.y
            obj.speed_px_per_sec = speed_px_per_sec

            # Update activity_log for role (only for ENEMY for now)
            if obj.team == Team.ENEMY and len(obj.history) >= 2:
                prev = obj.history[-2]
                pos = obj.history[-1]
                speed = ((pos.x - prev.x) ** 2 + (pos.y - prev.y) ** 2) ** 0.5
                obj.activity_log.append((ctx.current_ts, obj.last_zone.name, speed))

            if obj.team == Team.ENEMY and len(obj.activity_log) > 6:
                jungle_frac = sum(
                    1
                    for _, z, _ in obj.activity_log
                    if any(k in z for k in ("BUFF", "LITHOWANDERER", "TURTLE", "LORD"))
                ) / len(obj.activity_log)
                obj.estimated_role = "jungler" if jungle_frac > 0.35 else "laner"

        return ctx
