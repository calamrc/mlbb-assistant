import numpy as np
from ..core.repository.frame_state_repository import FrameStateRepository
from ..core.interfaces.pipeline_stage import FrameContext


def test_frame_state_repository():
    repo = FrameStateRepository()

    # Mock FrameContext
    ctx = FrameContext(
        raw_frame=np.zeros((340, 340, 3), dtype=np.uint8),
        annotated_frame=np.zeros((340, 340, 3), dtype=np.uint8),
    )

    repo.update(ctx)
    latest = repo.get_latest()
    assert isinstance(latest, dict)

    buffer = repo.get_minimap_buffer()
    assert buffer.shape == (340, 340, 3)
