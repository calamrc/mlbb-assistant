import cv2
import numpy as np
import os
import time
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any, Optional
from ...config import RuntimeConfig
from .models import CreepDefinition, Zone
from .creep_registry import CREEP_REGISTRY
from ..interfaces.detector_strategy import DetectorStrategy

from enum import Enum, auto


class CreepState(Enum):
    ABSENT = auto()
    PRESENT = auto()
    COUNTDOWN = auto()


@dataclass
class CreepConfig:
    name: str
    display_name: str
    positions: List[Tuple[int, int]]
    detect_radius: int
    zone_radius: int
    display_color: Tuple[int, int, int]
    respawn_base: int = 90

    @staticmethod
    def from_definition(definition: CreepDefinition) -> "CreepConfig":
        return CreepConfig(
            name=definition.zone.name,
            display_name=definition.display_name,
            positions=definition.positions,
            detect_radius=definition.detect_radius,
            zone_radius=definition.zone_radius,
            display_color=definition.display_color,
            respawn_base=definition.respawn_base,
        )


class BaseCreepDetector(DetectorStrategy):
    def __init__(
        self,
        creep_config: CreepConfig,
        ocr_reader=None,
        runtime_config: Optional[RuntimeConfig] = None,
    ):
        self.creep_config = creep_config
        self.reader = ocr_reader
        self.ocr_enabled = ocr_reader is not None
        self.ocr_warning_shown = False
        self.runtime_config = runtime_config

        self.state = CreepState.ABSENT
        self.last_valid = None
        self.last_valid_ts = 0.0
        self.local_cd_start_ts = 0.0
        self.local_cd_start_value = 0
        self.cd_history = []

        self.last_ocr_ts = 0.0
        self.last_cd_text = ""
        self.last_cd_ts = 0.0
        self.last_cd_remaining = 0

        self.debug_dir = f"debug_{creep_config.name.lower()}"
        os.makedirs(self.debug_dir, exist_ok=True)
        self.frame_counter = 0

    def _get_crop(
        self, minimap: np.ndarray, pos: Tuple[int, int], use_zone: bool = False
    ) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        cx, cy = pos
        r = (
            self.creep_config.zone_radius
            if use_zone
            else self.creep_config.detect_radius
        )
        x1 = max(0, cx - r)
        y1 = max(0, cy - r)
        x2 = min(340, cx + r)
        y2 = min(340, cy + r)
        crop = minimap[y1:y2, x1:x2]
        bbox = (x1, y1, x2 - x1, y2 - y1)
        return crop, bbox

    def _has_creep_bw(self, crop: np.ndarray) -> int:
        if crop.size == 0:
            return 0
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY)
        return cv2.countNonZero(thresh)

    def _parse_countdown_text(self, text: str) -> int:
        digits = "".join(c for c in text if c.isdigit())
        if not digits:
            return 0
        try:
            secs = int(digits)
            return secs if 6 <= secs <= 300 else 0
        except:
            return 0

    def _format_time(self, seconds: int) -> str:
        return str(seconds) if seconds > 0 else "0"

    def _extract_number_from_crop(self, img: np.ndarray) -> str:
        if img.size == 0:
            return "NO_NUMBER"
        h, w = img.shape[:2]
        img = cv2.resize(
            img, (int(w * 1.8), int(h * 1.8)), interpolation=cv2.INTER_LINEAR
        )
        results = self.reader.readtext(
            img,
            allowlist="0123456789",
            detail=1,
            paragraph=False,
            decoder="greedy",
            mag_ratio=1.0,
            width_ths=0.72,
            height_ths=0.72,
            text_threshold=0.37,
            low_text=0.30,
            min_size=10,
            rotation_info=[0],
            add_margin=0.07,
        )
        if not results:
            return "NO_NUMBER"
        candidates = []
        for _, text, conf in results:
            clean = "".join(filter(str.isdigit, text))
            if clean and 1 <= len(clean) <= 4:
                score = len(clean) * 110 + conf * 22
                candidates.append((clean, score))
        if not candidates:
            return "NO_NUMBER"
        return max(candidates, key=lambda x: x[1])[0]

    def _extract_countdown_text(self, crop: np.ndarray) -> str:
        if not self.ocr_enabled or crop.size == 0:
            return ""
        try:
            timestamp = int(time.time())
            cv2.imwrite(f"{self.debug_dir}/ocr_crop_{timestamp}.png", crop)
            number = self._extract_number_from_crop(crop)
            return number if number != "NO_NUMBER" else ""
        except Exception as e:
            if not self.ocr_warning_shown:
                if self.runtime_config and self.runtime_config.CONSOLE_VERBOSE:
                    print(f"⚠️ OCR failed for {self.creep_config.name}: {str(e)}")
                self.ocr_warning_shown = True
            self.ocr_enabled = False
            return ""

    def _update_valid(self, secs: int, current_ts: float):
        accept = False
        if self.last_valid is None:
            accept = True
        else:
            elapsed = current_ts - self.last_valid_ts
            expected = self.last_valid - int(elapsed)
            if expected - 7 <= secs <= expected + 4:
                accept = True
        if accept:
            self.last_valid = secs
            self.last_valid_ts = current_ts

    def _get_display_value(self, current_ts: float) -> Tuple[bool, str]:
        if self.last_valid is None:
            return False, ""
        elapsed = current_ts - self.last_valid_ts
        displayed = max(0, self.last_valid - int(elapsed))
        if displayed <= 0 or elapsed > self.last_valid + 12:
            self.last_valid = None
            self.last_valid_ts = 0.0
            return False, ""
        return False, self._format_time(displayed)

    def analyze_fast(self, minimap: np.ndarray) -> Dict[str, Any]:
        """ALWAYS receives raw un-annotated minimap"""
        name = self.creep_config.name
        current_ts = time.time()

        status = {
            f"{name}_up": False,
            f"{name}_cd_text": "",
            f"{name}_present": False,
            f"{name}_bbox": None,
        }

        if current_ts - self.last_cd_ts < 0.8 and self.last_cd_text:
            status[f"{name}_cd_text"] = self.last_cd_text
            status[f"{name}_present"] = True
            self.state = CreepState.COUNTDOWN
            return status

        present_this_frame = False
        if self.state != CreepState.COUNTDOWN and (
            not self.runtime_config or self.runtime_config.CREEP_BW
        ):
            for pos in self.creep_config.positions:
                crop, bbox = self._get_crop(minimap, pos, use_zone=False)
                if crop.size > 0 and self._has_creep_bw(crop) > 12:
                    present_this_frame = True
                    status[f"{name}_bbox"] = bbox
                    self.state = CreepState.PRESENT
                    break

        if not present_this_frame and not status[f"{name}_cd_text"]:
            self.state = CreepState.ABSENT

        status[f"{name}_present"] = present_this_frame
        status[f"{name}_up"], _ = self._get_display_value(current_ts)
        return status

        present_this_frame = False
        if self.state != CreepState.COUNTDOWN and (
            self.runtime_config is None or self.runtime_config.CREEP_BW
        ):
            for pos in self.creep_config.positions:
                crop, bbox = self._get_crop(minimap, pos, use_zone=False)
                if crop.size > 0 and self._has_creep_bw(crop) > 12:
                    present_this_frame = True
                    status[f"{name}_bbox"] = bbox
                    self.state = CreepState.PRESENT
                    break

        if not present_this_frame and not status[f"{name}_cd_text"]:
            self.state = CreepState.ABSENT

        status[f"{name}_present"] = present_this_frame
        status[f"{name}_up"], _ = self._get_display_value(current_ts)
        return status

    def analyze(self, minimap: np.ndarray, frame_id: int = 0) -> Dict[str, Any]:
        """ALWAYS receives raw un-annotated minimap"""
        current_ts = time.time()
        name = self.creep_config.name
        status = {
            f"{name}_up": False,
            f"{name}_cd_text": "",
            f"{name}_present": False,
            f"{name}_bbox": None,
        }

        cd_text = ""
        present_this_frame = False

        run_ocr_this_frame = (
            self.ocr_enabled
            and current_ts - self.last_ocr_ts > 0.25
            and (not self.runtime_config or self.runtime_config.CREEP_OCR)
        )

        if run_ocr_this_frame:
            self.last_ocr_ts = current_ts
            for pos in self.creep_config.positions:
                crop, _ = self._get_crop(minimap, pos, use_zone=True)
                if crop.size > 0:
                    text = self._extract_countdown_text(crop)
                    secs = self._parse_countdown_text(text)
                    if secs > 5:
                        self.cd_history.append((current_ts, secs))
                        if len(self.cd_history) > 3:
                            self.cd_history.pop(0)
                        if len(self.cd_history) >= 2:
                            t1, s1 = self.cd_history[-2]
                            t2, s2 = self.cd_history[-1]
                            if s2 < s1:
                                self.local_cd_start_ts = current_ts
                                self.local_cd_start_value = s2
                                self.last_valid = s2
                                self.last_valid_ts = current_ts
                                self.state = CreepState.COUNTDOWN
                                break

        if self.state == CreepState.COUNTDOWN and self.local_cd_start_value > 0:
            elapsed = current_ts - self.local_cd_start_ts
            remaining = max(0, int(self.local_cd_start_value - elapsed))
            if remaining > 0:
                cd_text = self._format_time(remaining)
                present_this_frame = True
                status[f"{name}_bbox"] = self.creep_config.positions[0]
            else:
                self.state = CreepState.PRESENT
                self.local_cd_start_value = 0

        if self.state != CreepState.COUNTDOWN and (
            self.runtime_config is None or self.runtime_config.CREEP_BW
        ):
            for pos in self.creep_config.positions:
                crop, bbox = self._get_crop(minimap, pos, use_zone=False)
                if crop.size > 0 and self._has_creep_bw(crop) > 12:
                    present_this_frame = True
                    status[f"{name}_bbox"] = bbox
                    self.state = CreepState.PRESENT
                    break

        if not present_this_frame and not cd_text:
            self.state = CreepState.ABSENT

        if cd_text:
            self.last_cd_text = cd_text
            self.last_cd_ts = current_ts

        status[f"{name}_present"] = present_this_frame
        status[f"{name}_cd_text"] = cd_text
        status[f"{name}_up"], _ = self._get_display_value(current_ts)

        self.frame_counter += 1
        return status


def create_creep_detectors(
    runtime_config: Optional[RuntimeConfig] = None, ocr_reader=None
) -> Dict[Zone, BaseCreepDetector]:
    detectors = {}
    for definition in CREEP_REGISTRY.values():
        legacy_cfg = CreepConfig.from_definition(definition)
        detectors[definition.zone] = BaseCreepDetector(
            legacy_cfg, ocr_reader, runtime_config
        )
    return detectors
