import cv2
from ...config import Config, RuntimeConfig
from ...core.domain.minimap_graph import MinimapGraph
from ...core.domain.creep_registry import CREEP_REGISTRY
from ...core.domain.models import Team


class Visualizer:
    def __init__(self, config: Config, runtime_config: RuntimeConfig):
        self.config = config
        self.runtime_config = runtime_config

    def draw_box(self, minimap, x1, y1, x2, y2, color):
        cv2.rectangle(minimap, (x1, y1), (x2, y2), color, 2)

    def draw_prediction(self, minimap, cx, cy, pred_x, pred_y, color=None):
        color = color if color is not None else self.config.ARROW_COLOR
        cv2.arrowedLine(
            minimap,
            (cx, cy),
            (pred_x, pred_y),
            color,
            2,
            tipLength=0.35,
        )
        cv2.circle(minimap, (pred_x, pred_y), 7, self.config.PREDICTED_DOT_COLOR, -1)

    def draw_ghost(self, minimap, x: int, y: int, team: Team):
        overlay = minimap.copy()
        if team == Team.USER:
            color = (100, 255, 255)
        elif team == Team.ALLY:
            color = (100, 200, 100)
        else:
            color = (180, 80, 180)
        cv2.circle(overlay, (x, y), 11, color, 2)
        cv2.circle(overlay, (x, y), 8, color, 1)
        cv2.addWeighted(overlay, 0.40, minimap, 0.60, 0, minimap)

    def draw_text(self, minimap, text, x, y, color, scale=0.45, thickness=1):
        cv2.putText(
            minimap,
            text,
            (x + 1, y + 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (0, 0, 0),
            thickness + 1,
        )
        cv2.putText(
            minimap, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness
        )

    def draw_hero_info(
        self,
        minimap,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        zone_name: str,
        coords: str,
        spd_text: str,
        dest_text: str | None,
        track_id: int = 0,
    ):
        if not self.runtime_config.VIZ_INFO_PANELS:
            return

        box_w = x2 - x1
        box_h = y2 - y1
        line_height = max(11, int(box_h / 4.0))
        scale = max(0.34, min(0.46, line_height / 28.0))

        lines = [
            (zone_name, (0, 255, 255)),
            (coords, (255, 255, 255)),
            (spd_text, None),
        ]
        if dest_text:
            lines.append((dest_text, (255, 165, 0)))

        stagger = (track_id % 3) * 3 - 3
        panel_h = len(lines) * line_height + 6

        candidates = [
            ("right", x2 + 2, y1 + stagger),
            ("left", x1 - 110 - 2, y1 + stagger),
            ("above", x1 + (box_w - 110) // 2, y1 - panel_h - 2),
            ("below", x1 + (box_w - 110) // 2, y2 + 2),
        ]

        side, best_x, best_y = candidates[0]
        for s, px, py in candidates:
            if (
                8 <= px <= self.config.MINIMAP_SIZE - 110 - 8
                and 8 <= py <= self.config.MINIMAP_SIZE - panel_h - 8
            ):
                side, best_x, best_y = s, px, py
                break

        is_left_side = side == "left"
        panel_right_edge = best_x + 110 if is_left_side else None

        cy = best_y + 4

        for text, color in lines:
            if text == spd_text:
                try:
                    spd_val = float(text.split(":")[1])
                    color = (
                        (180, 180, 180)
                        if spd_val < 8
                        else (0, 255, 255)
                        if spd_val < 20
                        else (255, 80, 80)
                    )

                except:
                    color = (255, 255, 255)
            elif color is None:
                color = (255, 255, 255)

            if is_left_side:
                (text_w, _), _ = cv2.getTextSize(
                    text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1
                )
                text_x = panel_right_edge - text_w - 4
                self.draw_text(minimap, text, text_x, cy, color, scale, 1)
            else:
                self.draw_text(minimap, text, best_x + 2, cy, color, scale, 1)

            cy += line_height

    def draw_missing_prediction(self, minimap, text: str, index: int):
        y = 280 - index * 22
        self.draw_text(minimap, text, 8, y, (255, 255, 255), 0.42, 1)

    def draw_creeps(self, minimap, status: dict):
        if not self.runtime_config.VIZ_CREEPS:
            return
        for definition in CREEP_REGISTRY.values():
            key = definition.zone.name
            cd_text = status.get(f"{key}_cd_text", "")
            present = status.get(f"{key}_present", False)
            active_positions = status.get(f"{key}_active_positions", [])
            radius = definition.zone_radius

            if present and not active_positions:
                active_positions = definition.positions[:1]

            if cd_text and cd_text.isdigit():
                for cx, cy in definition.positions:
                    cv2.circle(minimap, (cx, cy), radius, (0, 165, 255), 2)
                cx, cy = definition.positions[0]
                self.draw_text(
                    minimap, cd_text, cx + radius + 8, cy + 7, (255, 255, 255), 0.82, 2
                )

            elif present and active_positions:
                for cx, cy in active_positions:
                    cv2.circle(minimap, (cx, cy), radius, (0, 255, 100), 2)

            else:
                for cx, cy in definition.positions:
                    cv2.circle(minimap, (cx, cy), radius, (100, 100, 100), 1)

    def draw_graph(self, minimap, graph: MinimapGraph):
        if not self.runtime_config.VIZ_GRAPH:
            return
        for a in graph.nodes:
            ax, ay = graph.centers[a]
            for b, _ in graph.static_adj.get(a, {}).items():
                if b > a:
                    bx, by = graph.centers[b]
                    cv2.line(minimap, (ax, ay), (bx, by), (55, 55, 55), 1)

    def draw_probability_dots(self, minimap, preds: list, creep_status: dict):
        if not self.runtime_config.VIZ_PROB_DOTS:
            return
        for zone_name, pct, _ in preds[:4]:
            if zone_name not in self.config.ZONE_CENTERS:
                continue
            x, y = self.config.ZONE_CENTERS[zone_name]
            radius = max(5, int(pct / 9))

            overlay = minimap.copy()
            cv2.circle(overlay, (x, y), radius + 4, (255, 215, 0), -1)
            cv2.addWeighted(overlay, 0.45, minimap, 0.55, 0, minimap)

            cv2.circle(minimap, (x, y), radius, (255, 215, 0), -1)
            cv2.circle(minimap, (x, y), radius + 1, (255, 255, 255), 1)
