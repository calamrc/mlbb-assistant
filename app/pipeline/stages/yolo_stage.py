from typing import Any, Optional

from ...core.interfaces.pipeline_stage import PipelineStage, FrameContext
from ...core.domain.models import TrackedObject, Team, Position
from ...config import RuntimeConfig


class YoloStage(PipelineStage):
    def __init__(self, model: Any, runtime_config: Optional[RuntimeConfig] = None):
        self.model = model
        self.runtime_config = runtime_config
        self.track_counter = 0

    def process(self, ctx: FrameContext) -> FrameContext:
        results = self.model.track(ctx.raw_frame, persist=True)
        ctx.yolo_results = results

        if self.runtime_config and self.runtime_config.CONSOLE_VERBOSE:
            print(
                f"Detections in frame: {sum(len(result.boxes) for result in results)}"
            )

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                if box.id is not None:
                    track_id = int(box.id)
                else:
                    track_id = self.track_counter
                    self.track_counter += 1

                if track_id not in ctx.objects:
                    ctx.objects[track_id] = TrackedObject(
                        track_id=track_id, team=Team.ENEMY
                    )

                obj = ctx.objects[track_id]
                obj.last_seen_ts = ctx.current_ts
                obj.missing_since = None
                obj.bbox = (x1, y1, x2, y2)

                pos = Position(cx, cy)
                obj.history.append(pos)
                obj.real_history.append((ctx.current_ts, pos))

        return ctx
