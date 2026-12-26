from dataclasses import dataclass, field
import math
import time

import cv2
import numpy as np

from src.gestures import (
    FingerStates,
    INDEX_MCP_INDEX,
    INDEX_TIP_INDEX,
    MIDDLE_MCP_INDEX,
    Point2D,
    THUMB_TIP_INDEX,
    WRIST_INDEX,
)


DRAW_MODES: tuple[str, ...] = ("Pointing", "Pinch")


@dataclass
class Stroke:
    color: tuple[int, int, int]
    thickness: int
    points: list[tuple[int, int]] = field(default_factory=list)


def get_draw_point(landmarks: list[Point2D], mode: str) -> Point2D | None:
    """Връща точката на четката спрямо режима (Pointing или Pinch)."""
    if len(landmarks) < 21:
        return None
    if mode == "Pinch":
        thumb = landmarks[THUMB_TIP_INDEX]
        index = landmarks[INDEX_TIP_INDEX]
        return ((thumb[0] + index[0]) * 0.5, (thumb[1] + index[1]) * 0.5)
    return landmarks[INDEX_TIP_INDEX]


def is_draw_gesture_active(
    mode: str,
    landmarks: list[Point2D],
    finger_states: FingerStates | None,
    gesture_name: str | None,
    is_currently_drawing: bool,
    pinch_start_ratio: float = 0.38,
    pinch_release_ratio: float = 0.55,
    pinch_min_index_reach: float = 0.40,
) -> bool:
    """Определя дали четката да рисува с хистерезис за стабилно задържане при движение."""
    if mode == "Pointing":
        if gesture_name == "Pointing":
            return True
        # Докато рисуваме, кратко премигване на палеца не прекъсва линията
        if is_currently_drawing and finger_states is not None:
            _, index, middle, ring, pinky = finger_states
            return index and not any((middle, ring, pinky))
        return False

    # Режим Pinch
    if len(landmarks) < 21 or finger_states is None:
        return gesture_name == "Pinch"

    palm_size = math.hypot(
        landmarks[WRIST_INDEX][0] - landmarks[MIDDLE_MCP_INDEX][0],
        landmarks[WRIST_INDEX][1] - landmarks[MIDDLE_MCP_INDEX][1],
    )
    if palm_size <= 1e-6:
        return False

    _, _, middle, ring, pinky = finger_states
    index_reach = math.hypot(
        landmarks[INDEX_TIP_INDEX][0] - landmarks[INDEX_MCP_INDEX][0],
        landmarks[INDEX_TIP_INDEX][1] - landmarks[INDEX_MCP_INDEX][1],
    )
    not_fist = any((middle, ring, pinky)) or (index_reach / palm_size) > pinch_min_index_reach

    pinch_dist = math.hypot(
        landmarks[THUMB_TIP_INDEX][0] - landmarks[INDEX_TIP_INDEX][0],
        landmarks[THUMB_TIP_INDEX][1] - landmarks[INDEX_TIP_INDEX][1],
    )
    norm_dist = pinch_dist / palm_size

    if is_currently_drawing:
        return not_fist and norm_dist <= pinch_release_ratio

    return gesture_name == "Pinch" or (not_fist and norm_dist <= pinch_start_ratio)


class AirDrawController:
    """Управлява щрихи, Undo/Clear, цветове, режими и наслагване на рисунката."""

    def __init__(
        self,
        brush_colors: tuple[tuple[int, int, int], ...],
        brush_thickness: int = 5,
        opacity: float = 1.0,
        grace_seconds: float = 0.30,
        min_point_distance: float = 3.0,
        max_jump_distance: float = 260.0,
        point_smoothing_min_alpha: float = 0.40,
        point_smoothing_max_alpha: float = 0.90,
        default_mode: str = "Pointing",
    ) -> None:
        self.brush_colors = brush_colors if brush_colors else ((255, 210, 0),)
        self.brush_thickness = max(1, brush_thickness)
        self.opacity = max(0.05, min(1.0, opacity))
        self.grace_seconds = max(0.0, grace_seconds)
        self.min_point_distance = max(0.0, min_point_distance)
        self.max_jump_distance = max(10.0, max_jump_distance)
        self.point_smoothing_min_alpha = max(0.05, min(1.0, point_smoothing_min_alpha))
        self.point_smoothing_max_alpha = max(
            self.point_smoothing_min_alpha, min(1.0, point_smoothing_max_alpha)
        )

        self._mode = default_mode if default_mode in DRAW_MODES else DRAW_MODES[0]
        self._color_index = 0
        self._strokes: list[Stroke] = []
        self._active_strokes: dict[int, Stroke] = {}
        self._last_seen: dict[int, float] = {}
        self._last_raw: dict[int, Point2D] = {}
        self._last_smooth: dict[int, Point2D] = {}

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def current_color(self) -> tuple[int, int, int]:
        return self.brush_colors[self._color_index]

    @property
    def stroke_count(self) -> int:
        return len(self._strokes)

    @property
    def has_content(self) -> bool:
        return bool(self._strokes)

    def is_stroke_active(self, track_id: int) -> bool:
        return track_id in self._active_strokes

    def cycle_color(self) -> tuple[int, int, int]:
        """Сменя цвета на четката и приключва текущите щрихи."""
        self.end_all_strokes()
        self._color_index = (self._color_index + 1) % len(self.brush_colors)
        return self.current_color

    def toggle_mode(self) -> str:
        """Превключва между Pointing и Pinch и приключва текущите щрихи."""
        self.end_all_strokes()
        idx = DRAW_MODES.index(self._mode)
        self._mode = DRAW_MODES[(idx + 1) % len(DRAW_MODES)]
        return self._mode

    def end_all_strokes(self) -> None:
        """Вдига четката за всички ръце, без да трие нарисуваното."""
        self._active_strokes.clear()
        self._last_seen.clear()
        self._last_raw.clear()
        self._last_smooth.clear()

    def _end_track(self, track_id: int) -> None:
        self._active_strokes.pop(track_id, None)
        self._last_seen.pop(track_id, None)
        self._last_raw.pop(track_id, None)
        self._last_smooth.pop(track_id, None)

    def update_hand(
        self,
        track_id: int,
        point: Point2D | None,
        active: bool,
        frame_w: int = 0,
        now: float | None = None,
    ) -> bool:
        """Обновява щриха за конкретна ръка. Връща True, ако е добавена/продължена точка."""
        now = time.monotonic() if now is None else now

        if not active or point is None:
            last_seen = self._last_seen.get(track_id)
            if last_seen is not None and (now - last_seen) > self.grace_seconds:
                self._end_track(track_id)
            return False

        stroke = self._active_strokes.get(track_id)
        prev_raw = self._last_raw.get(track_id)
        prev_smooth = self._last_smooth.get(track_id)
        effective_max_jump = (
            max(self.max_jump_distance, frame_w * 0.25)
            if frame_w > 0
            else self.max_jump_distance
        )
        jump = (
            math.hypot(point[0] - prev_raw[0], point[1] - prev_raw[1])
            if prev_raw is not None
            else 0.0
        )

        # Нова линия, ако няма активен щрих или ръката е прескочила прекалено рязко
        if stroke is None or jump > effective_max_jump:
            int_pt = (int(round(point[0])), int(round(point[1])))
            new_stroke = Stroke(
                color=self.current_color,
                thickness=self.brush_thickness,
                points=[int_pt],
            )
            self._strokes.append(new_stroke)
            self._active_strokes[track_id] = new_stroke
            self._last_raw[track_id] = point
            self._last_smooth[track_id] = point
            self._last_seen[track_id] = now
            return True

        # Адаптивно изглаждане: по-плавно при бавно движение, по-бърза реакция при рязко
        t = max(0.0, min(1.0, (jump - 8.0) / 42.0))
        a = self.point_smoothing_min_alpha + t * (
            self.point_smoothing_max_alpha - self.point_smoothing_min_alpha
        )
        if prev_smooth is not None:
            smooth_pt = (
                a * point[0] + (1.0 - a) * prev_smooth[0],
                a * point[1] + (1.0 - a) * prev_smooth[1],
            )
        else:
            smooth_pt = point

        self._last_raw[track_id] = point
        self._last_smooth[track_id] = smooth_pt
        self._last_seen[track_id] = now

        last_saved = stroke.points[-1]
        if math.hypot(smooth_pt[0] - last_saved[0], smooth_pt[1] - last_saved[1]) >= self.min_point_distance:
            stroke.points.append((int(round(smooth_pt[0])), int(round(smooth_pt[1]))))
        return True

    def finalize_stale(self, active_ids: set[int], now: float | None = None) -> None:
        """Приключва щрихите на ръце, които вече не са в кадър."""
        now = time.monotonic() if now is None else now
        for tid in list(self._active_strokes.keys()):
            if tid not in active_ids:
                last_seen = self._last_seen.get(tid, 0.0)
                if (now - last_seen) > self.grace_seconds:
                    self._end_track(tid)

    def undo(self) -> bool:
        """Премахва последния щрих. Връща True, ако е имало какво да се върне."""
        if not self._strokes:
            return False

        popped = self._strokes.pop()
        for tid in [k for k, s in self._active_strokes.items() if s is popped]:
            self._end_track(tid)
        return True

    def clear(self) -> None:
        """Изтрива всички щрихи."""
        self._strokes.clear()
        self.end_all_strokes()

    def _render_strokes(self, target: np.ndarray) -> None:
        for stroke in self._strokes:
            if not stroke.points:
                continue
            if len(stroke.points) == 1:
                radius = max(2, stroke.thickness // 2)
                cv2.circle(target, stroke.points[0], radius, stroke.color, -1, cv2.LINE_AA)
            else:
                pts = np.array(stroke.points, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(target, [pts], False, stroke.color, stroke.thickness, cv2.LINE_AA)

    def composite(self, frame: np.ndarray) -> None:
        """Наслагва всички щрихи върху кадъра."""
        if not self._strokes:
            return
        if self.opacity >= 1.0:
            self._render_strokes(frame)
            return

        overlay = frame.copy()
        self._render_strokes(overlay)
        cv2.addWeighted(overlay, self.opacity, frame, 1.0 - self.opacity, 0.0, dst=frame)


def draw_brush_cursor(
    frame: np.ndarray,
    point: Point2D,
    color: tuple[int, int, int],
    thickness: int,
    is_drawing: bool,
) -> None:
    """Рисува курсор върху пръста без да скрива магента индикатора при Pinch."""
    pt = (int(round(point[0])), int(round(point[1])))
    if is_drawing:
        radius = max(4, thickness // 2 + 1)
        cv2.circle(frame, pt, radius + 1, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(frame, pt, radius, color, -1, cv2.LINE_AA)
    else:
        radius = max(7, thickness // 2 + 4)
        cv2.circle(frame, pt, radius, color, 2, cv2.LINE_AA)
        cv2.circle(frame, pt, 2, color, -1, cv2.LINE_AA)
