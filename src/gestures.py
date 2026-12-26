from collections import Counter, deque
import math

import cv2


Point2D = tuple[float, float]
BBox = tuple[float, float, float, float]
FingerStates = tuple[bool, bool, bool, bool, bool]  # (thumb, index, middle, ring, pinky)

WRIST_INDEX = 0
THUMB_MCP_INDEX = 2
THUMB_IP_INDEX = 3
THUMB_TIP_INDEX = 4
INDEX_MCP_INDEX = 5
INDEX_TIP_INDEX = 8
MIDDLE_MCP_INDEX = 9
MIDDLE_TIP_INDEX = 12
PINKY_MCP_INDEX = 17

FINGERTIP_INDICES: tuple[int, ...] = (4, 8, 12, 16, 20)
# Двойки (връх, средна става PIP) за показалец, среден, безименен и кутре
FINGER_TIP_PIP_PAIRS: tuple[tuple[int, int], ...] = (
    (8, 6),
    (12, 10),
    (16, 14),
    (20, 18),
)

# Стандартна 21-точкова топология на ръката в MediaPipe (без mp.solutions)
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),          # Палец
    (0, 5), (5, 6), (6, 7), (7, 8),          # Показалец
    (5, 9), (9, 10), (10, 11), (11, 12),     # Среден
    (9, 13), (13, 14), (14, 15), (15, 16),   # Безименен
    (13, 17), (17, 18), (18, 19), (19, 20),  # Кутре
    (0, 17),                                 # Основа на дланта
)


def _distance(a: Point2D, b: Point2D) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def get_finger_states(
    landmarks: list[Point2D],
    thumb_extend_ratio: float = 1.12,
    finger_extend_ratio: float = 1.12,
) -> FingerStates:
    """Връща кои пръсти са вдигнати: (thumb, index, middle, ring, pinky)."""
    if len(landmarks) < 21:
        return (False, False, False, False, False)

    wrist = landmarks[WRIST_INDEX]
    pinky_mcp = landmarks[PINKY_MCP_INDEX]
    states: list[bool] = []

    # 1. Палец (спрямо основата на кутрето)
    thumb_ip_dist = _distance(landmarks[THUMB_IP_INDEX], pinky_mcp)
    thumb_extended = False
    if thumb_ip_dist > 1e-6:
        thumb_tip_dist = _distance(landmarks[THUMB_TIP_INDEX], pinky_mcp)
        thumb_extended = thumb_tip_dist > thumb_ip_dist * thumb_extend_ratio
    states.append(thumb_extended)

    # 2. Останалите 4 пръста (спрямо китката)
    for tip_idx, pip_idx in FINGER_TIP_PIP_PAIRS:
        pip_dist = _distance(landmarks[pip_idx], wrist)
        extended = False
        if pip_dist > 1e-6:
            tip_dist = _distance(landmarks[tip_idx], wrist)
            extended = tip_dist > pip_dist * finger_extend_ratio
        states.append(extended)

    return (states[0], states[1], states[2], states[3], states[4])


def count_extended_fingers(
    landmarks: list[Point2D],
    thumb_extend_ratio: float = 1.12,
    finger_extend_ratio: float = 1.12,
) -> int:
    """Брои вдигнатите пръсти (0..5) от 21 ключови точки, независимо от ориентацията."""
    return sum(get_finger_states(landmarks, thumb_extend_ratio, finger_extend_ratio))


def get_pinch_metrics(
    landmarks: list[Point2D],
    pinch_distance_ratio: float = 0.35,
    pinch_max_ratio: float = 1.20,
) -> tuple[float, float] | None:
    """Връща (нормализирано разстояние, близост 0.0..1.0) между палеца и показалеца."""
    if len(landmarks) < 21:
        return None

    palm_size = _distance(landmarks[WRIST_INDEX], landmarks[MIDDLE_MCP_INDEX])
    if palm_size <= 1e-6:
        return None

    norm_dist = _distance(landmarks[THUMB_TIP_INDEX], landmarks[INDEX_TIP_INDEX]) / palm_size
    span = pinch_max_ratio - pinch_distance_ratio
    if span <= 1e-6:
        closeness = 1.0 if norm_dist <= pinch_distance_ratio else 0.0
    else:
        closeness = 1.0 - ((norm_dist - pinch_distance_ratio) / span)
        closeness = max(0.0, min(1.0, closeness))

    return (norm_dist, closeness)


def classify_gesture(
    landmarks: list[Point2D],
    finger_states: FingerStates | None = None,
    thumb_extend_ratio: float = 1.12,
    finger_extend_ratio: float = 1.12,
    pinch_distance_ratio: float = 0.35,
    pinch_min_index_reach: float = 0.55,
    thumb_vertical_ratio: float = 0.8,
    victory_vertical_ratio: float = 0.8,
) -> str | None:
    """Разпознава основен жест от 21 точки. Връща име на жеста или None."""
    if len(landmarks) < 21:
        return None

    if finger_states is None:
        finger_states = get_finger_states(landmarks, thumb_extend_ratio, finger_extend_ratio)

    thumb, index, middle, ring, pinky = finger_states
    palm_size = _distance(landmarks[WRIST_INDEX], landmarks[MIDDLE_MCP_INDEX])
    if palm_size <= 1e-6:
        return None

    # 1. Щипване (Pinch): допрени върхове на палец и показалец, без да се бърка със свит юмрук
    pinch_dist = _distance(landmarks[THUMB_TIP_INDEX], landmarks[INDEX_TIP_INDEX])
    index_reach = _distance(landmarks[INDEX_TIP_INDEX], landmarks[INDEX_MCP_INDEX])
    if (pinch_dist / palm_size) < pinch_distance_ratio:
        if any((middle, ring, pinky)) or (index_reach / palm_size) > pinch_min_index_reach:
            return "Pinch"

    # 2. Жестове по комбинация от вдигнати пръсти
    if all(finger_states):
        return "Open Palm"
    if not any(finger_states):
        return "Fist"
    if thumb and not any((index, middle, ring, pinky)):
        thumb_tip = landmarks[THUMB_TIP_INDEX]
        thumb_mcp = landmarks[THUMB_MCP_INDEX]
        dx = abs(thumb_tip[0] - thumb_mcp[0])
        dy = thumb_tip[1] - thumb_mcp[1]
        if abs(dy) > dx * thumb_vertical_ratio:
            return "Thumbs Up" if dy < 0 else "Thumbs Down"
        return None
    if index and middle and not any((thumb, ring, pinky)):
        index_mcp = landmarks[INDEX_MCP_INDEX]
        index_tip = landmarks[INDEX_TIP_INDEX]
        middle_mcp = landmarks[MIDDLE_MCP_INDEX]
        middle_tip = landmarks[MIDDLE_TIP_INDEX]

        base_x = (index_mcp[0] + middle_mcp[0]) * 0.5
        base_y = (index_mcp[1] + middle_mcp[1]) * 0.5
        tip_x = (index_tip[0] + middle_tip[0]) * 0.5
        tip_y = (index_tip[1] + middle_tip[1]) * 0.5

        dx = abs(tip_x - base_x)
        dy = tip_y - base_y
        both_above = index_tip[1] < index_mcp[1] and middle_tip[1] < middle_mcp[1]
        if both_above and abs(dy) > dx * victory_vertical_ratio:
            return "Victory"
        return None
    if index and not any((thumb, middle, ring, pinky)):
        return "Pointing"

    return None


class GestureStabilizer:
    """Изглажда разпознатия жест чрез мажоритарно гласуване в последните N кадъра."""

    def __init__(self, window_size: int = 5, min_votes: int = 3) -> None:
        self.window_size = max(1, window_size)
        self.min_votes = max(1, min(min_votes, self.window_size))
        self._history: dict[int, deque[str | None]] = {}
        self._current: dict[int, str | None] = {}

    def update(self, track_id: int, gesture: str | None) -> str | None:
        history = self._history.setdefault(track_id, deque(maxlen=self.window_size))
        history.append(gesture)

        best_gesture, votes = Counter(history).most_common(1)[0]
        if votes >= self.min_votes:
            self._current[track_id] = best_gesture
        return self._current.get(track_id)

    def prune(self, active_ids: set[int]) -> None:
        stale_ids = [tid for tid in self._history if tid not in active_ids]
        for tid in stale_ids:
            del self._history[tid]
            self._current.pop(tid, None)


def draw_hand_skeleton(
    frame,
    landmarks: list[Point2D],
    line_color: tuple[int, int, int],
    joint_color: tuple[int, int, int],
    tip_color: tuple[int, int, int],
    connection_thickness: int = 2,
    joint_radius: int = 3,
    tip_radius: int = 5,
) -> None:
    """Изчертава връзките и 21-те ключови точки на ръката."""
    if len(landmarks) < 21:
        return

    points = [(int(round(x)), int(round(y))) for x, y in landmarks]

    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(
            frame,
            points[start_idx],
            points[end_idx],
            line_color,
            connection_thickness,
            cv2.LINE_AA,
        )

    for idx, pt in enumerate(points):
        if idx in FINGERTIP_INDICES:
            cv2.circle(frame, pt, tip_radius, tip_color, -1, cv2.LINE_AA)
        else:
            cv2.circle(frame, pt, joint_radius, joint_color, -1, cv2.LINE_AA)


def draw_pinch_approach_line(
    frame,
    landmarks: list[Point2D],
    color: tuple[int, int, int],
    thickness: int = 1,
) -> None:
    """Рисува тънка насочваща линия между палеца и показалеца при доближаване."""
    if len(landmarks) < 21:
        return

    thumb_pt = (int(round(landmarks[THUMB_TIP_INDEX][0])), int(round(landmarks[THUMB_TIP_INDEX][1])))
    index_pt = (int(round(landmarks[INDEX_TIP_INDEX][0])), int(round(landmarks[INDEX_TIP_INDEX][1])))
    cv2.line(frame, thumb_pt, index_pt, color, thickness, cv2.LINE_AA)


def draw_pinch_indicator(
    frame,
    landmarks: list[Point2D],
    color: tuple[int, int, int],
    thickness: int = 3,
    radius: int = 7,
) -> None:
    """Откроява линията и средната точка между палеца и показалеца при активен Pinch."""
    if len(landmarks) < 21:
        return

    thumb_pt = (int(round(landmarks[THUMB_TIP_INDEX][0])), int(round(landmarks[THUMB_TIP_INDEX][1])))
    index_pt = (int(round(landmarks[INDEX_TIP_INDEX][0])), int(round(landmarks[INDEX_TIP_INDEX][1])))
    mid_pt = ((thumb_pt[0] + index_pt[0]) // 2, (thumb_pt[1] + index_pt[1]) // 2)

    cv2.line(frame, thumb_pt, index_pt, color, thickness, cv2.LINE_AA)
    cv2.circle(frame, mid_pt, radius, color, -1, cv2.LINE_AA)


def draw_pinch_meter(
    frame,
    bbox: BBox,
    closeness: float,
    frame_w: int,
    frame_h: int,
    fill_color: tuple[int, int, int],
    border_color: tuple[int, int, int],
    shadow_color: tuple[int, int, int] = (0, 0, 0),
    bar_width: int = 8,
    gap: int = 6,
) -> None:
    """Рисува компактна вертикална скала за близостта при Pinch до рамката на ръката."""
    x1 = max(0, int(round(bbox[0])))
    y1 = max(0, int(round(bbox[1])))
    x2 = min(frame_w - 1, int(round(bbox[2])))
    y2 = min(frame_h - 1, int(round(bbox[3])))

    if x2 + gap + bar_width < frame_w:
        bar_x1 = x2 + gap
        bar_x2 = bar_x1 + bar_width
    else:
        bar_x2 = max(bar_width, x1 - gap)
        bar_x1 = max(0, bar_x2 - bar_width)

    bar_h = max(48, min(180, y2 - y1))
    bar_y2 = min(frame_h - 1, y2)
    bar_y1 = max(0, bar_y2 - bar_h)

    if bar_x2 <= bar_x1 + 2 or bar_y2 <= bar_y1 + 2:
        return

    clamped = max(0.0, min(1.0, closeness))
    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (20, 20, 20), -1)

    inner_h = bar_y2 - bar_y1 - 2
    fill_h = int(round(inner_h * clamped))
    if fill_h > 0:
        fill_y1 = max(bar_y1 + 1, bar_y2 - 1 - fill_h)
        cv2.rectangle(frame, (bar_x1 + 1, fill_y1), (bar_x2 - 1, bar_y2 - 1), fill_color, -1)

    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), border_color, 1)

    pct_text = f"{int(round(clamped * 100))}%"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.4
    (text_w, text_h), _ = cv2.getTextSize(pct_text, font, font_scale, 1)
    text_x = max(2, min(bar_x1 - (text_w - bar_width) // 2, frame_w - text_w - 2))
    text_y = bar_y1 - 5 if bar_y1 - 5 > text_h + 2 else min(frame_h - 4, bar_y2 + text_h + 4)

    cv2.putText(frame, pct_text, (text_x, text_y), font, font_scale, shadow_color, 3, cv2.LINE_AA)
    cv2.putText(frame, pct_text, (text_x, text_y), font, font_scale, fill_color, 1, cv2.LINE_AA)
