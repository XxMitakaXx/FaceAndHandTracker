import cv2

from src.camera import CameraStream
from src.config import AppConfig, DEFAULT_CONFIG, TrackerConfig
from src.detectors import VisionDetectors
from src.tracker import BoxTracker, Detection, TrackedObject, box_overlap_ratio


def build_tracker(cfg: TrackerConfig) -> BoxTracker:
    return BoxTracker(
        min_alpha=cfg.min_alpha,
        max_alpha=cfg.max_alpha,
        low_move_ratio=cfg.low_move_ratio,
        high_move_ratio=cfg.high_move_ratio,
        iou_threshold=cfg.iou_threshold,
        max_distance=cfg.max_distance,
        min_hits=cfg.min_hits,
        max_missed=cfg.max_missed,
    )


def filter_face_hand_conflicts(
    face_dets: list[Detection],
    hand_dets: list[Detection],
    max_suspect_score: float,
    overlap_threshold: float,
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


def draw_labeled_box(
    frame,
    track: TrackedObject,
    frame_w: int,
    frame_h: int,
    color: tuple[int, int, int],
) -> None:
    """Рисува цветна рамка и етикет с ID и процент увереност."""
    x1 = max(0, int(round(track.bbox[0])))
    y1 = max(0, int(round(track.bbox[1])))
    x2 = min(frame_w - 1, int(round(track.bbox[2])))
    y2 = min(frame_h - 1, int(round(track.bbox[3])))

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    score_text = f" {track.score * 100:.0f}%" if track.score > 0 else ""
    label = f"{track.label} #{track.track_id}{score_text}"
    label_y = y1 - 10 if y1 - 10 > 20 else y1 + 22

    cv2.putText(frame, label, (x1, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def draw_hud(
    frame,
    fps: float,
    show_faces: bool,
    show_hands: bool,
    use_smoothing: bool,
    fg_color: tuple[int, int, int],
    shadow_color: tuple[int, int, int],
) -> None:
    """Показва FPS и активните превключватели в горния ляв ъгъл."""
    status = (
        f"FPS: {fps:4.1f} | "
        f"Faces [f]: {'ON' if show_faces else 'OFF'} | "
        f"Hands [h]: {'ON' if show_hands else 'OFF'} | "
        f"Adaptive EMA [s]: {'ON' if use_smoothing else 'OFF'}"
    )
    pos = (12, 28)
    cv2.putText(frame, status, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55, shadow_color, 4, cv2.LINE_AA)
    cv2.putText(frame, status, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55, fg_color, 1, cv2.LINE_AA)


def main(config: AppConfig = DEFAULT_CONFIG) -> None:
    face_tracker = build_tracker(config.face_tracker)
    hand_tracker = build_tracker(config.hand_tracker)

    show_faces = config.display.show_faces
    show_hands = config.display.show_hands
    use_smoothing = config.display.use_smoothing
    det_cfg = config.detector
    conflict_cfg = config.conflict_filter
    disp_cfg = config.display

    with (
        CameraStream(camera_index=config.camera.index, mirror=config.camera.mirror) as camera,
        VisionDetectors(
            face_model_path=det_cfg.face_model_path,
            hand_model_path=det_cfg.hand_model_path,
            face_confidence=det_cfg.face_confidence,
            max_hands=det_cfg.max_hands,
            hand_detection_confidence=det_cfg.hand_detection_confidence,
            hand_presence_confidence=det_cfg.hand_presence_confidence,
            hand_tracking_confidence=det_cfg.hand_tracking_confidence,
            hand_padding=det_cfg.hand_padding,
            swap_handedness=det_cfg.swap_handedness,
        ) as detectors,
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
                    face_dets = filter_face_hand_conflicts(
                        face_dets,
                        hand_dets,
                        max_suspect_score=conflict_cfg.max_suspect_score,
                        overlap_threshold=conflict_cfg.overlap_threshold,
                    )
                    for track in face_tracker.update(face_dets, use_smoothing=use_smoothing):
                        draw_labeled_box(frame, track, frame_w, frame_h, disp_cfg.box_color)

                if show_hands:
                    for track in hand_tracker.update(hand_dets, use_smoothing=use_smoothing):
                        draw_labeled_box(frame, track, frame_w, frame_h, disp_cfg.box_color)

                draw_hud(
                    frame,
                    camera.fps,
                    show_faces,
                    show_hands,
                    use_smoothing,
                    fg_color=disp_cfg.box_color,
                    shadow_color=disp_cfg.hud_shadow_color,
                )
                cv2.imshow(disp_cfg.window_title, frame)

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
