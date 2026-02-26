from ultralytics import YOLO
import os
import numpy as np

from .config import Config, RuntimeConfig
from .core.domain.creep_detectors import create_creep_detectors
from .core.domain.minimap_graph import MinimapGraph
from .core.domain.prediction import PredictionEngine
from .core.domain.missing_predictor import MissingEnemyPredictor
from .core.domain.zone_detector import ZoneDetector
from .adapters.detection.team_detector import TeamDetector
from .adapters.visualization.visualizer import Visualizer
from .pipeline.pipeline import ProcessingPipeline
from .pipeline.stages.yolo_stage import YoloStage
from .pipeline.stages.team_stage import TeamStage
from .pipeline.stages.zone_stage import ZoneStage
from .pipeline.stages.creep_stage import CreepStage
from .pipeline.stages.graph_stage import GraphStage
from .pipeline.stages.prediction_stage import PredictionStage

from .pipeline.stages.visualizer_stage import VisualizerStage
from .core.interfaces.pipeline_stage import FrameContext
from .core.repository.frame_state_repository import FrameStateRepository
from .di.registry import Registry
from .shared_state import SharedState
from typing import Optional


class MinimapTracker:
    def __init__(
        self,
        config: Config,
        ocr_reader=None,
        runtime_config: Optional[RuntimeConfig] = None,
    ):
        self.config = config
        self.runtime = runtime_config or RuntimeConfig()
        self.ocr_reader = ocr_reader
        self.shared: Optional[SharedState] = None
        self.reader = ocr_reader

        # Load model
        coreml_path = config.COREML_MODEL_PATH
        if os.path.exists(coreml_path):
            self.model = YOLO(coreml_path)
        else:
            self.model = YOLO(config.MODEL_PATH)

        # Create components
        self.team_detector = TeamDetector(config, self.runtime)
        self.graph = MinimapGraph(config, self.runtime)
        self.prediction_engine = PredictionEngine(config, self.graph, self.runtime)
        self.missing_predictor = MissingEnemyPredictor(config, self.graph, self.runtime)
        self.visualizer = Visualizer(config, self.runtime)

        # Creep detectors
        self.creep_detectors = list(
            create_creep_detectors(self.runtime, ocr_reader).values()
        )
        self.creep_zone_data = {
            det.creep_config.name: (
                det.creep_config.positions[0],
                det.creep_config.zone_radius,
            )
            for det in self.creep_detectors
        }
        self.zone_detector = ZoneDetector(config, self.creep_zone_data)

        self.visualizer = Visualizer(config, self.runtime)

        # Repository
        self.repo = FrameStateRepository()

        # Registry for DI
        self.registry = Registry()
        self.registry.register("config", config)
        self.registry.register("runtime", self.runtime)
        self.registry.register("repo", self.repo)

        # Create stages
        stages = [
            YoloStage(self.model, self.runtime),
            TeamStage(self.team_detector),
            ZoneStage(config, self.creep_zone_data),
            CreepStage(self.creep_detectors),
            GraphStage(self.graph),
            PredictionStage(config, self.prediction_engine, self.missing_predictor),
            VisualizerStage(config, self.runtime, self.visualizer, self.graph),
        ]

        self.pipeline = ProcessingPipeline(stages, self.repo)

    def process_frame(self, raw_frame: np.ndarray) -> FrameContext:
        return self.pipeline.process(raw_frame)

    # For compatibility, perhaps add process_yolo_only that calls pipeline and then draws or something, but for now, the pipeline handles it.

    def draw(self, canvas: np.ndarray):
        front = self.repo.get_minimap_buffer()
        np.copyto(canvas[0:340, 0:340], front)
