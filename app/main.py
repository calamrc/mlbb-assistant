import subprocess
import time
import logging
from contextlib import contextmanager
from pathlib import Path
import shutil
import easyocr
from threading import Thread
from queue import Queue, Empty
from .config import Config
from .tracker import MinimapTracker
from .config import RuntimeConfig
from .shared_state import SharedState
from .dearpygui_panel import DearPyGuiPanel
from .adapters.capture.scrcpy_capture import ScrcpyCapture

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(threadName)s | %(message)s",
    force=True,
)
logger = logging.getLogger(__name__)

# Suppress ultralytics verbose logs
logging.getLogger("ultralytics").setLevel(logging.WARNING)


class ManagedSubprocess:
    def __init__(self, cmd, **kwargs):
        self.cmd = cmd
        self.kwargs = kwargs
        self.process = None

    def __enter__(self):
        self.process = subprocess.Popen(self.cmd, **self.kwargs)
        return self.process

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.process and self.process.poll() is None:
            try:
                self.process.terminate()
                self.process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self.process.kill()
            except Exception:
                pass  # Suppress cleanup errors


@contextmanager
def managed_brightness():
    original_brightness = None
    try:
        original_brightness = (
            subprocess.check_output(
                ["adb", "shell", "settings", "get", "system", "screen_brightness"],
                timeout=5,
            )
            .decode()
            .strip()
        )
        subprocess.run(
            [
                "adb",
                "shell",
                "settings",
                "put",
                "system",
                "screen_brightness_mode",
                "0",
            ],
            check=True,
            timeout=5,
        )
        subprocess.run(
            ["adb", "shell", "settings", "put", "system", "screen_brightness", "4096"],
            check=True,
            timeout=5,
        )
        logger.info("Brightness forced to 4096 (half)")
        yield original_brightness
    except subprocess.TimeoutExpired:
        logger.error("ADB brightness command timed out")
        yield None
    except Exception as e:
        logger.warning(f"Brightness management failed: {e}")
        yield None
    finally:
        if original_brightness and original_brightness.isdigit():
            try:
                subprocess.run(
                    [
                        "adb",
                        "shell",
                        "settings",
                        "put",
                        "system",
                        "screen_brightness",
                        original_brightness,
                    ],
                    check=True,
                    timeout=5,
                )
                logger.info("Brightness restored")
            except Exception as e:
                logger.warning(f"Failed to restore brightness: {e}")


if __name__ == "__main__":
    # Early dependency validation
    if not shutil.which("scrcpy"):
        logger.error("scrcpy not found in PATH. Please install it.")
        exit(1)
    if not shutil.which("adb"):
        logger.error("adb not found in PATH. Please install Android platform-tools.")
        exit(1)

    # Check for connected devices
    try:
        result = subprocess.run(
            ["adb", "devices"], capture_output=True, text=True, timeout=5
        )
        devices = [
            line
            for line in result.stdout.strip().split("\n")[1:]
            if line.strip() and not line.startswith("*")
        ]
        if not devices:
            logger.error(
                "No Android devices connected. Please connect a device and enable USB debugging."
            )
            exit(1)
    except subprocess.TimeoutExpired:
        logger.error("adb devices command timed out.")
        exit(1)
    except Exception as e:
        logger.error(f"Failed to check adb devices: {e}")
        exit(1)

    config = Config()
    runtime_config = RuntimeConfig()
    runtime_config.load()
    runtime_config.PERF_TIER = "Low"
    runtime_config.FRAME_SKIP = 6
    runtime_config.save()

    # Optional OCR
    reader = None
    try:
        import easyocr

        reader = easyocr.Reader(["en"], gpu=True)
    except Exception:
        try:
            reader = easyocr.Reader(["en"], gpu=False)
        except Exception as e:
            logger.warning(f"easyocr failed to load (optional): {e}")

    shared = SharedState()

    tracker = MinimapTracker(config, reader, runtime_config)
    tracker.shared = shared

    # CoreML export (idempotent)
    coreml_path = Path(config.COREML_MODEL_PATH)
    if not coreml_path.exists():
        logger.info("Exporting CoreML model...")
        from ultralytics import YOLO

        YOLO(config.MODEL_PATH).export(format="coreml", imgsz=340, nms=True, half=False)
        logger.info("CoreML model ready")

    # Optional OCR
    reader = None
    try:
        import easyocr

        reader = easyocr.Reader(["en"], gpu=True)
    except Exception:
        try:
            reader = easyocr.Reader(["en"], gpu=False)
        except Exception as e:
            logger.warning(f"easyocr failed to load (optional): {e}")

    tracker.reader = reader  # pass to tracker if needed

    capture_adapter = ScrcpyCapture(config)

    logger.info("Starting compact 680×380 MLBB Minimap Tracker")

    try:
        with managed_brightness():
            capture_adapter.start()

            frame_queue = Queue(maxsize=2)

            def capture_thread():
                try:
                    while shared.running:
                        frame = capture_adapter.capture_frame()
                        if frame is not None:
                            try:
                                frame_queue.put_nowait(frame)
                            except:
                                pass
                        time.sleep(0.006)
                except Exception as e:
                    logger.error(f"Capture thread crashed: {e}", exc_info=True)

            def yolo_worker():
                while shared.running:
                    try:
                        frame = frame_queue.get(timeout=0.05)
                    except Empty:
                        continue
                    try:
                        raw_minimap = frame.copy()
                        tracker.process_frame(raw_minimap)
                        # Update shared state for GUI
                        with shared.result_lock:
                            tracker.draw(shared.minimap_buffers[shared.buffer_idx])
                            shared.buffer_idx = 1 - shared.buffer_idx
                            shared.frame_result.update(tracker.repo.frame_result)
                            # Calculate fps
                            current_time = time.time()
                            if shared.start_time == 0.0:
                                shared.start_time = current_time
                            shared.fps = (
                                shared.frame_count / (current_time - shared.start_time)
                                if current_time > shared.start_time
                                else 0.0
                            )
                            shared.frame_count += 1
                    except Exception as e:
                        logger.error(f"YOLO worker error: {e}", exc_info=True)

            def ocr_worker():
                while shared.running:
                    time.sleep(0.25)
                    if not tracker.runtime.CREEP_OCR:
                        continue
                    try:
                        with tracker.repo.result_lock:
                            raw_frame = tracker.repo.raw_minimap.copy()
                        for detector in tracker.creep_detectors:
                            status = detector.analyze(raw_frame)
                            with tracker.repo.result_lock:
                                tracker.repo.frame_result["creep_status"].update(status)
                    except Exception as e:
                        logger.error(f"OCR worker error: {e}", exc_info=True)

            # Start threads
            Thread(target=capture_thread, name="Capture", daemon=True).start()
            Thread(target=yolo_worker, name="YOLO", daemon=True).start()
            Thread(target=ocr_worker, name="OCR", daemon=True).start()

            dear_panel = DearPyGuiPanel(runtime_config, shared)
            dear_panel.run()
    except Exception as e:
        logger.critical(f"Fatal error in main: {e}", exc_info=True)
    finally:
        shared.running = False
        logger.info("Shutting down...")
        capture_adapter.stop()
        # Give threads a moment to exit
        time.sleep(0.5)
        runtime_config.save()
        logger.info("Tracker shut down cleanly")
