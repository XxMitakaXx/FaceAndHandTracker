import cv2

from src.camera import CameraStream
from src.config import AppConfig, DEFAULT_CONFIG, TrackerConfig
from src.detectors import VisionDetectors
from src.gestures import (
    GestureStabilizer,
    classify_gesture,
    draw_hand_skeleton,
    draw_pinch_indicator,
    get_finger_states,
)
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
    finger_count: int | None = None,
    gesture: str | None = None,
) -> None:
    """Рисува цветна рамка и етикет с ID, брой пръсти, жест и увереност."""
    x1 = max(0, int(round(track.bbox[0])))
    y1 = max(0, int(round(track.bbox[1])))
    x2 = min(frame_w - 1, int(round(track.bbox[2])))
    y2 = min(frame_h - 1, int(round(track.bbox[3])))

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    fingers_text = f" ({finger_count}/5)" if finger_count is not None else ""
    gesture_text = f" [{gesture}]" if gesture else ""
    score_text = f" {track.score * 100:.0f}%" if track.score > 0 else ""
    label = f"{track.label} #{track.track_id}{fingers_text}{gesture_text}{score_text}"
    label_y = y1 - 10 if y1 - 10 > 20 else y1 + 22

    cv2.putText(frame, label, (x1, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def draw_hud(
    frame,
    fps: float,
    show_faces: bool,
    show_hands: bool,
    show_skeleton: bool,
    show_gestures: bool,
    use_smoothing: bool,
    total_fingers: int | None,
    fg_color: tuple[int, int, int],
    shadow_color: tuple[int, int, int],
) -> None:
    """Показва FPS, общия брой пръсти и превключвателите на два компактни реда."""
    line1 = f"FPS: {fps:4.1f}"
    if total_fingers is not None:
        line1 += f" | Fingers: {total_fingers}"

    line2 = (
        f"[f]Faces:{'ON' if show_faces else 'OFF'} "
        f"[h]Hands:{'ON' if show_hands else 'OFF'} "
        f"[l]Skel:{'ON' if show_skeleton else 'OFF'} "
        f"[g]Gest:{'ON' if show_gestures else 'OFF'} "
        f"[s]EMA:{'ON' if use_smoothing else 'OFF'}"
    )

    for text, pos in ((line1, (12, 26)), (line2, (12, 50))):
        cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55, shadow_color, 4, cv2.LINE_AA)
        cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55, fg_color, 1, cv2.LINE_AA)


def main(config: AppConfig = DEFAULT_CONFIG) -> None:
    face_tracker = build_tracker(config.face_tracker)
    hand_tracker = build_tracker(config.hand_tracker)

    det_cfg = config.detector
    conflict_cfg = config.conflict_filter
    disp_cfg = config.display
    gesture_cfg = config.gesture

    gesture_stabilizer = GestureStabilizer(
        window_size=gesture_cfg.stability_window,
        min_votes=gesture_cfg.stability_min_votes,
    )

    show_faces = disp_cfg.show_faces
    show_hands = disp_cfg.show_hands
    show_skeleton = disp_cfg.show_skeleton
    show_gestures = disp_cfg.show_gestures
    use_smoothing = disp_cfg.use_smoothing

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
            "Клавиши: [f] лица | [h] ръце | [l] скелет | [g] жестове | [s] изглаждане | [q] / [Esc] изход"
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

                total_fingers: int | None = None
                active_hand_ids: set[int] = set()
                if show_hands:
                    total_fingers = 0 if disp_cfg.show_finger_count else None
                    for track in hand_tracker.update(hand_dets, use_smoothing=use_smoothing):
                        active_hand_ids.add(track.track_id)
                        finger_count: int | None = None
                        gesture_name: str | None = None

                        if track.landmarks is not None:
                            finger_states = None
                            if disp_cfg.show_finger_count or show_gestures:
                                finger_states = get_finger_states(
                                    track.landmarks,
                                    thumb_extend_ratio=gesture_cfg.thumb_extend_ratio,
                                    finger_extend_ratio=gesture_cfg.finger_extend_ratio,
                                )

                            if disp_cfg.show_finger_count and finger_states is not None:
                                finger_count = sum(finger_states)
                                total_fingers += finger_count

                            if show_gestures and finger_states is not None:
                                raw_gesture = classify_gesture(
                                    track.landmarks,
                                    finger_states=finger_states,
                                    thumb_extend_ratio=gesture_cfg.thumb_extend_ratio,
                                    finger_extend_ratio=gesture_cfg.finger_extend_ratio,
                                    pinch_distance_ratio=gesture_cfg.pinch_distance_ratio,
                                    pinch_min_index_reach=gesture_cfg.pinch_min_index_reach,
                                    thumb_vertical_ratio=gesture_cfg.thumb_vertical_ratio,
                                    victory_vertical_ratio=gesture_cfg.victory_vertical_ratio,
                                )
                                gesture_name = gesture_stabilizer.update(track.track_id, raw_gesture)

                            if show_skeleton:
                                draw_hand_skeleton(
                                    frame,
                                    track.landmarks,
                                    line_color=disp_cfg.skeleton_line_color,
                                    joint_color=disp_cfg.joint_color,
                                    tip_color=disp_cfg.tip_color,
                                    connection_thickness=disp_cfg.connection_thickness,
                                    joint_radius=disp_cfg.joint_radius,
                                    tip_radius=disp_cfg.tip_radius,
                                )

                            if gesture_name == "Pinch":
                                draw_pinch_indicator(frame, track.landmarks, color=disp_cfg.pinch_color)

                        draw_labeled_box(
                            frame,
                            track,
                            frame_w,
                            frame_h,
                            disp_cfg.box_color,
                            finger_count=finger_count,
                            gesture=gesture_name,
                        )

                gesture_stabilizer.prune(active_hand_ids if show_gestures else set())

                draw_hud(
                    frame,
                    camera.fps,
                    show_faces,
                    show_hands,
                    show_skeleton,
                    show_gestures,
                    use_smoothing,
                    total_fingers=total_fingers,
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
                elif key in (ord("l"), ord("L")):
                    show_skeleton = not show_skeleton
                elif key in (ord("g"), ord("G")):
                    show_gestures = not show_gestures
                elif key in (ord("s"), ord("S")):
                    use_smoothing = not use_smoothing
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
