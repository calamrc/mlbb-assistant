from ...core.interfaces.pipeline_stage import PipelineStage, FrameContext
from ...core.domain.zone_detector import ZoneDetector
from ...core.domain.models import Team
from ...config import Config


class ZoneStage(PipelineStage):
    def __init__(self, config: Config, creep_zone_data: dict):
        self.zone_detector = ZoneDetector(config, creep_zone_data)

    def process(self, ctx: FrameContext) -> FrameContext:
        for obj in ctx.objects.values():
            if not obj.real_history:
                continue
            pos = obj.real_history[-1][1]
            zone = self.zone_detector.get_zone(pos.x, pos.y)
            obj.last_zone = zone
            obj.last_zones.append((ctx.current_ts, zone))

            if obj.team in (Team.ALLY, Team.USER):
                ctx.zone_last_ally[zone.name] = ctx.current_ts
            if obj.team == Team.ENEMY:
                ctx.zone_enemy_count[zone.name] += 1

        return ctx
