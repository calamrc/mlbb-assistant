from typing import List

from ...core.interfaces.pipeline_stage import PipelineStage, FrameContext
from ...core.domain.creep_detectors import (
    BaseCreepDetector,
)  # Assuming copied and stripped


class CreepStage(PipelineStage):
    def __init__(self, detectors: List[BaseCreepDetector]):
        self.detectors = detectors

    def process(self, ctx: FrameContext) -> FrameContext:
        # Only BW presence - OCR handled separately
        for det in self.detectors:
            ctx.creep_status.update(det.analyze_fast(ctx.raw_frame))
        return ctx
