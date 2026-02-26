from typing import List
import numpy as np
import time

from ..core.interfaces.pipeline_stage import FrameContext, PipelineStage
from ..core.repository.frame_state_repository import FrameStateRepository
from ..core.domain.models import Zone


class ProcessingPipeline:
    def __init__(self, stages: List[PipelineStage], repo: FrameStateRepository):
        self.stages = stages
        self.repo = repo

    def process(self, raw_frame: np.ndarray) -> FrameContext:
        # Initialize context
        ctx = FrameContext(
            raw_frame=raw_frame,
            annotated_frame=raw_frame.copy(),
            zone_enemy_count={z.name: 0 for z in Zone},
            zone_last_ally={z.name: 0.0 for z in Zone},
            current_ts=time.time(),
        )

        # Execute stages sequentially
        for stage in self.stages:
            ctx = stage.process(ctx)

        # Update repository atomically
        self.repo.update(ctx)

        return ctx
