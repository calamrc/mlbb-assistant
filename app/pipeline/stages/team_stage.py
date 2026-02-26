
from ...core.interfaces.pipeline_stage import PipelineStage, FrameContext
from ...adapters.detection.team_detector import TeamDetector


class TeamStage(PipelineStage):
    def __init__(self, team_detector: TeamDetector):
        self.team_detector = team_detector

    def process(self, ctx: FrameContext) -> FrameContext:
        all_centers = [
            (obj.real_history[-1][1].x, obj.real_history[-1][1].y)
            for obj in ctx.objects.values()
            if obj.real_history
        ]

        for obj in ctx.objects.values():
            if not obj.real_history:
                continue
            pos = obj.real_history[-1][1]
            obj.team = self.team_detector.get_team(
                ctx.raw_frame, pos.x, pos.y, obj.track_id, all_centers
            )

        return ctx
