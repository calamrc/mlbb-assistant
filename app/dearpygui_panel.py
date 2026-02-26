import dearpygui.dearpygui as dpg
import time
import numpy as np
import cv2
from .config import RuntimeConfig
from .shared_state import SharedState


class DearPyGuiPanel:
    def __init__(self, runtime: RuntimeConfig, shared: SharedState):
        print("DPGPanel __init__ start")
        self.runtime = runtime
        self.shared = shared

        # Define parameter groups with ranges and step sizes
        self.param_groups = {
            "visualization": {
                "title": "Visualization",
                "booleans": [
                    ("VIZ_BOXES", "Show bounding boxes"),
                    ("VIZ_PREDICTIONS", "Show movement predictions"),
                    ("VIZ_CREEPS", "Show creep camps"),
                    ("VIZ_INFO_PANELS", "Show hero info panels"),
                    ("VIZ_GRAPH", "Show navigation graph"),
                    ("VIZ_PROB_DOTS", "Show probability dots"),
                ],
            },
            "detection": {
                "title": "Detection",
                "booleans": [
                    ("CREEP_BW", "Use black/white creep detection"),
                    ("CREEP_OCR", "Use OCR for creep timers"),
                    ("PRED_VELOCITY", "Enable velocity prediction"),
                    ("PRED_GRAPH_BIAS", "Enable graph-based bias"),
                    ("PRED_HERO_INFLUENCE", "Enable hero influence"),
                ],
            },
            "performance": {
                "title": "Performance",
                "numerics": [
                    ("FRAME_SKIP", "Frame skip rate", 1, 10, 1, int),
                    ("MAX_OBJECTS", "Max tracked objects", 5, 20, 1, int),
                ],
                "booleans": [
                    ("CONSOLE_VERBOSE", "Verbose console output"),
                    ("SAVE_DEBUG_IMAGES", "Save debug images"),
                ],
            },
            "tuning": {
                "title": "Tuning",
                "sections": {
                    "Velocity": [
                        (
                            "VELOCITY_WINDOW_SEC",
                            "Velocity window (sec)",
                            0.5,
                            5.0,
                            0.1,
                            float,
                        ),
                        ("VELOCITY_MIN_SAMPLES", "Min velocity samples", 3, 15, 1, int),
                        (
                            "VELOCITY_EMA_ALPHA",
                            "Velocity EMA alpha",
                            0.1,
                            1.0,
                            0.01,
                            float,
                        ),
                        (
                            "MAX_HERO_SPEED_PX_PER_SEC",
                            "Max hero speed (px/sec)",
                            30,
                            100,
                            1,
                            float,
                        ),
                        (
                            "MIN_SPEED_FOR_GRAPH_BIAS",
                            "Min speed for graph bias",
                            0,
                            20,
                            0.5,
                            float,
                        ),
                        (
                            "MIN_SPEED_FOR_HERO_INFLUENCE",
                            "Min speed for hero influence",
                            0,
                            20,
                            0.5,
                            float,
                        ),
                    ],
                    "Prediction": [
                        (
                            "PREDICTION_JITTER_THRESHOLD",
                            "Prediction jitter threshold",
                            0,
                            20,
                            0.1,
                            float,
                        ),
                        (
                            "MIN_WALK_SPEED_PX_PER_SEC",
                            "Min walk speed (px/sec)",
                            0,
                            30,
                            1,
                            float,
                        ),
                        (
                            "GHOST_TIMEOUT",
                            "Ghost timeout (sec)",
                            1,
                            10,
                            0.5,
                            float,
                        ),
                    ],
                    "Graph & Navigation": [
                        (
                            "GRAPH_ENEMY_ZONE_PENALTY",
                            "Enemy zone penalty",
                            0,
                            2,
                            0.01,
                            float,
                        ),
                        ("GRAPH_FOG_BOOST", "Fog boost", 0.5, 3, 0.01, float),
                        (
                            "GRAPH_MISSING_DECAY_PER_SEC",
                            "Missing decay per sec",
                            0.1,
                            2,
                            0.01,
                            float,
                        ),
                        ("GRAPH_FOG_TIMEOUT", "Fog timeout (sec)", 5, 60, 1, float),
                        ("GRAPH_MAX_PATH_COST", "Max path cost", 1, 15, 0.1, float),
                        (
                            "GRAPH_ENEMY_PRESENT_PENALTY",
                            "Enemy present penalty",
                            1,
                            20,
                            0.1,
                            float,
                        ),
                        (
                            "GRAPH_CD_LOW_MULTIPLIER",
                            "CD low multiplier",
                            1,
                            20,
                            0.1,
                            float,
                        ),
                        (
                            "GRAPH_CD_MED_MULTIPLIER",
                            "CD med multiplier",
                            1,
                            20,
                            0.1,
                            float,
                        ),
                        (
                            "GRAPH_OBJECTIVE_URGENCY_MULTIPLIER",
                            "Objective urgency",
                            1,
                            10,
                            0.1,
                            float,
                        ),
                        (
                            "GRAPH_VELOCITY_ALIGNMENT_MAX_BONUS",
                            "Velocity alignment bonus",
                            0.5,
                            5,
                            0.01,
                            float,
                        ),
                    ],
                    "Hero Influence": [
                        (
                            "HERO_INFLUENCE_STRENGTH",
                            "Hero influence strength",
                            0,
                            0.5,
                            0.01,
                            float,
                        ),
                        (
                            "HERO_INFLUENCE_ALIGNMENT_GATE",
                            "Hero influence gate",
                            0,
                            1,
                            0.01,
                            float,
                        ),
                        (
                            "HERO_INFLUENCE_TOTAL_CAP",
                            "Hero influence cap",
                            0,
                            1,
                            0.01,
                            float,
                        ),
                        (
                            "HERO_BIAS_EMA_ALPHA",
                            "Hero bias EMA alpha",
                            0.5,
                            1,
                            0.01,
                            float,
                        ),
                    ],
                },
            },
        }
        self.running = True
        self.minimap_texture_tag = "minimap_texture"

    def run(self):
        dpg.create_context()

        with dpg.texture_registry(show=False):
            dpg.add_raw_texture(
                340,
                340,
                np.zeros((340, 340, 4), dtype=np.float32).flatten(),
                format=dpg.mvFormat_Float_rgba,
                tag=self.minimap_texture_tag,
            )

        with dpg.window(
            tag="main_window",
            label="MLBB Minimap Tracker",
            width=680,
            height=380,
            no_close=True,
        ):
            with dpg.group(horizontal=True):
                # LEFT: LIVE ANNOTATED MINIMAP
                with dpg.child_window(width=340, height=340, border=False):
                    dpg.add_image(self.minimap_texture_tag)

                # RIGHT PANEL - Debug Controls
                with dpg.child_window(width=340, height=340, border=False):
                    dpg.add_text("FPS: 0.0", tag="fps_text", color=(0, 255, 100))
                    dpg.add_text("MLBB Minimap Tracker", color=(255, 255, 255))

                    # Tab bar for different control categories
                    with dpg.tab_bar():
                        # Visualization tab
                        with dpg.tab(label="Visualization"):
                            with dpg.child_window(height=-1, border=False):
                                for param_name, label in self.param_groups[
                                    "visualization"
                                ]["booleans"]:
                                    current_value = getattr(
                                        self.runtime, param_name, True
                                    )
                                    dpg.add_checkbox(
                                        label=label,
                                        default_value=current_value,
                                        callback=self._toggle_boolean,
                                        user_data=param_name,
                                    )

                        # Detection tab
                        with dpg.tab(label="Detection"):
                            with dpg.child_window(height=-1, border=False):
                                for param_name, label in self.param_groups["detection"][
                                    "booleans"
                                ]:
                                    current_value = getattr(
                                        self.runtime, param_name, True
                                    )
                                    dpg.add_checkbox(
                                        label=label,
                                        default_value=current_value,
                                        callback=self._toggle_boolean,
                                        user_data=param_name,
                                    )

                        # Performance tab
                        with dpg.tab(label="Performance"):
                            with dpg.child_window(height=-1, border=False):
                                # Numeric parameters
                                for (
                                    param_name,
                                    label,
                                    min_val,
                                    max_val,
                                    step,
                                    param_type,
                                ) in self.param_groups["performance"]["numerics"]:
                                    current_value = getattr(
                                        self.runtime, param_name, min_val
                                    )
                                    dpg.add_text(label, color=(180, 220, 255))
                                    if param_type == int:
                                        dpg.add_slider_int(
                                            label="",
                                            default_value=current_value,
                                            min_value=min_val,
                                            max_value=max_val,
                                            callback=self._slider_changed,
                                            user_data=param_name,
                                        )
                                    else:
                                        dpg.add_slider_float(
                                            label="",
                                            default_value=current_value,
                                            min_value=min_val,
                                            max_value=max_val,
                                            callback=self._slider_changed,
                                            user_data=param_name,
                                        )
                                    dpg.add_separator()

                                # Boolean parameters
                                for param_name, label in self.param_groups[
                                    "performance"
                                ]["booleans"]:
                                    current_value = getattr(
                                        self.runtime, param_name, False
                                    )
                                    dpg.add_checkbox(
                                        label=label,
                                        default_value=current_value,
                                        callback=self._toggle_boolean,
                                        user_data=param_name,
                                    )

                        # Tuning tab with sub-sections
                        with dpg.tab(label="Tuning"):
                            with dpg.child_window(height=-1, border=False):
                                for section_name, params in self.param_groups["tuning"][
                                    "sections"
                                ].items():
                                    with dpg.collapsing_header(
                                        label=section_name, default_open=False
                                    ):
                                        for (
                                            param_name,
                                            label,
                                            min_val,
                                            max_val,
                                            step,
                                            param_type,
                                        ) in params:
                                            current_value = getattr(
                                                self.runtime, param_name, min_val
                                            )
                                            dpg.add_text(label, color=(180, 220, 255))
                                            if param_type == int:
                                                dpg.add_slider_int(
                                                    label="",
                                                    default_value=current_value,
                                                    min_value=min_val,
                                                    max_value=max_val,
                                                    callback=self._slider_changed,
                                                    user_data=param_name,
                                                )
                                            else:
                                                dpg.add_slider_float(
                                                    label="",
                                                    default_value=current_value,
                                                    min_value=min_val,
                                                    max_value=max_val,
                                                    callback=self._slider_changed,
                                                    user_data=param_name,
                                                )

                    # Bottom buttons
                    dpg.add_separator()
                    with dpg.group(horizontal=True):
                        dpg.add_button(
                            label="SAVE CONFIG",
                            width=154,
                            callback=lambda: self.runtime.save(),
                        )
                        dpg.add_button(
                            label="RESET CONFIG",
                            width=154,
                            callback=lambda: self.runtime.reset_to_default(),
                        )

        dpg.create_viewport(title="MLBB Minimap Tracker", width=680, height=380)
        dpg.set_primary_window("main_window", True)
        dpg.setup_dearpygui()
        dpg.show_viewport()

        while self.running and dpg.is_dearpygui_running():
            with self.shared.result_lock:
                if hasattr(self.shared, "minimap_buffers"):
                    canvas = self.shared.minimap_buffers[self.shared.buffer_idx].copy()
                    rgba = (
                        cv2.cvtColor(canvas, cv2.COLOR_BGR2RGBA).astype(np.float32)
                        / 255.0
                    )
                    dpg.set_value(self.minimap_texture_tag, rgba.flatten())

            dpg.set_value("fps_text", f"FPS: {getattr(self.shared, 'fps', 0):.1f}")
            dpg.render_dearpygui_frame()
            time.sleep(0.008)

        dpg.destroy_context()

    def _toggle_boolean(self, sender, app_data, user_data):
        """Callback for boolean toggle checkboxes"""
        if hasattr(self.runtime, user_data):
            setattr(self.runtime, user_data, app_data)
            print(f"🔧 {user_data} → {app_data}")

    def _slider_changed(self, sender, app_data, user_data):
        """Callback for numeric parameter sliders"""
        if hasattr(self.runtime, user_data):
            # Get the parameter type and step from our groups
            param_type = float  # default
            step = 0.01  # default

            # Search through all parameter groups
            for group in self.param_groups.values():
                # Check direct numeric parameters
                if "numerics" in group:
                    for param in group["numerics"]:
                        if param[0] == user_data:
                            param_type = param[5] if len(param) > 5 else float
                            step = param[4] if len(param) > 4 else 0.01
                            break

                # Check sections in tuning tab
                if "sections" in group:
                    for section_params in group["sections"].values():
                        for param in section_params:
                            if param[0] == user_data:
                                param_type = param[5] if len(param) > 5 else float
                                step = param[4] if len(param) > 4 else 0.01
                                break
                        else:
                            continue
                        break
                    else:
                        continue
                    break

            if param_type == int:
                new_value = int(round(app_data))
            else:
                # Round to appropriate decimal places based on step
                step_val = step if step is not None else 0.01
                if step_val >= 0.1:
                    new_value = round(app_data, 1)
                elif step_val >= 0.01:
                    new_value = round(app_data, 2)
                else:
                    new_value = round(app_data, 3)

            setattr(self.runtime, user_data, new_value)
            print(f"🔧 {user_data} → {new_value}")

    def stop(self):
        self.running = False
