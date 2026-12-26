import math

import cv2


Point2D = tuple[float, float]

WRIST_INDEX = 0
THUMB_IP_INDEX = 3
THUMB_TIP_INDEX = 4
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


def count_extended_fingers(
    landmarks: list[Point2D],
    thumb_extend_ratio: float = 1.12,
    finger_extend_ratio: float = 1.12,
) -> int:
    """Брои вдигнатите пръсти (0..5) от 21 ключови точки, независимо от ориентацията."""
    if len(landmarks) < 21:
        return 0

    wrist = landmarks[WRIST_INDEX]
    pinky_mcp = landmarks[PINKY_MCP_INDEX]
    count = 0

    # 1. Палец (спрямо основата на кутрето)
    thumb_ip_dist = _distance(landmarks[THUMB_IP_INDEX], pinky_mcp)
    if thumb_ip_dist > 1e-6:
        thumb_tip_dist = _distance(landmarks[THUMB_TIP_INDEX], pinky_mcp)
        if thumb_tip_dist > thumb_ip_dist * thumb_extend_ratio:
            count += 1

    # 2. Останалите 4 пръста (спрямо китката)
    for tip_idx, pip_idx in FINGER_TIP_PIP_PAIRS:
        pip_dist = _distance(landmarks[pip_idx], wrist)
        if pip_dist > 1e-6:
            tip_dist = _distance(landmarks[tip_idx], wrist)
            if tip_dist > pip_dist * finger_extend_ratio:
                count += 1

    return count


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
