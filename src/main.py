import cv2

from src.camera import CameraStream
from src.detectors import VisionDetectors
from src.tracker import BoxTracker, Detection, TrackedObject, box_overlap_ratio


GREEN = (0, 255, 0)
BLACK = (0, 0, 0)


def filter_face_hand_conflicts(
    face_dets: list[Detection],
    hand_dets: list[Detection],
    max_suspect_score: float = 0.85,
    overlap_threshold: float = 0.55,
) -> list[Detection]:
    """Игнорира колебливи face детекции, които силно се припокриват с открита ръка."""
    if not hand_dets:
        return face_dets

    filtered: list[Detection] = []
    for face in face_dets:
        is_false_hand = face.score < max_suspect_score and any(
            box_overlap_ratio(face.bbox, hand.bbox) >= overlap_threshold
            for hand in hand_dets
        )
        if not is_false_hand:
            filtered.append(face)
    return filtered


def draw_labeled_box(frame, track: TrackedObject, frame_w: int, frame_h: int) -> None:
    """Рисува зелена рамка и етикет с ID и процент увереност."""
    x1 = max(0, int(round(track.bbox[0])))
    y1 = max(0, int(round(track.bbox[1])))
    x2 = min(frame_w - 1, int(round(track.bbox[2])))
    y2 = min(frame_h - 1, int(round(track.bbox[3])))

    cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, 2)

    score_text = f" {track.score * 100:.0f}%" if track.score > 0 else ""
    label = f"{track.label} #{track.track_id}{score_text}"
    label_y = y1 - 10 if y1 - 10 > 20 else y1 + 22

    cv2.putText(frame, label, (x1, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN, 2, cv2.LINE_AA)


def draw_hud(frame, fps: float, show_faces: bool, show_hands: bool, use_smoothing: bool) -> None:
    """Показва FPS и активните превключватели в горния ляв ъгъл."""
    status = (
        f"FPS: {fps:4.1f} | "
        f"Faces [f]: {'ON' if show_faces else 'OFF'} | "
        f"Hands [h]: {'ON' if show_hands else 'OFF'} | "
        f"Adaptive EMA [s]: {'ON' if use_smoothing else 'OFF'}"
    )
    pos = (12, 28)
    cv2.putText(frame, status, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55, BLACK, 4, cv2.LINE_AA)
    cv2.putText(frame, status, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55, GREEN, 1, cv2.LINE_AA)


def main() -> None:
    face_tracker = BoxTracker(
        min_alpha=0.20,
        max_alpha=0.75,
        low_move_ratio=0.02,
        high_move_ratio=0.16,
        iou_threshold=0.3,
        max_distance=150.0,
        min_hits=3,
        max_missed=5,
    )
    hand_tracker = BoxTracker(
        min_alpha=0.25,
        max_alpha=0.92,
        low_move_ratio=0.02,
        high_move_ratio=0.15,
        iou_threshold=0.2,
        max_distance=220.0,
        min_hits=2,
        max_missed=4,
    )

    show_faces = True
    show_hands = True
    use_smoothing = True

    with (
        CameraStream(camera_index=0, mirror=True) as camera,
        VisionDetectors(face_confidence=0.7, max_hands=2, hand_padding=20, swap_handedness=True) as detectors,
    ):
        print(
            f"Камерата е активна: {camera.width}x{camera.height}\n"
            "Клавиши: [f] лица | [h] ръце | [s] адаптивно изглаждане | [q] / [Esc] изход"
        )

        try:
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("Неуспешно прочитане на кадър от камерата.")
                    break

                frame_h, frame_w = frame.shape[:2]
                face_dets, hand_dets = detectors.detect(
                    frame,
                    detect_faces=show_faces,
                    detect_hands=show_hands,
                )

                if show_faces:
                    face_dets = filter_face_hand_conflicts(face_dets, hand_dets)
                    for track in face_tracker.update(face_dets, use_smoothing=use_smoothing):
                        draw_labeled_box(frame, track, frame_w, frame_h)

                if show_hands:
                    for track in hand_tracker.update(hand_dets, use_smoothing=use_smoothing):
                        draw_labeled_box(frame, track, frame_w, frame_h)

                draw_hud(frame, camera.fps, show_faces, show_hands, use_smoothing)
                cv2.imshow("Face & Hand Tracker", frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key in (ord("f"), ord("F")):
                    show_faces = not show_faces
                elif key in (ord("h"), ord("H")):
                    show_hands = not show_hands
                elif key in (ord("s"), ord("S")):
                    use_smoothing = not use_smoothing
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
