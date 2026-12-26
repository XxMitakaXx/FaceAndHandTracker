import time

import cv2

from src.air_draw import (
    AirDrawController,
    draw_brush_cursor,
    get_draw_point,
    is_draw_gesture_active,
)
from src.camera import CameraStream
from src.capture import (
    GestureCaptureController,
    draw_capture_flash,
    draw_capture_progress,
    draw_capture_toast,
)
from src.config import AppConfig, DEFAULT_CONFIG, DisplayConfig, TrackerConfig
from src.detectors import VisionDetectors
from src.gestures import (
    GestureStabilizer,
    classify_gesture,
    draw_hand_skeleton,
    draw_pinch_approach_line,
    draw_pinch_indicator,
    draw_pinch_meter,
    get_finger_states,
    get_pinch_metrics,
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


def get_hand_color(label: str, disp_cfg: DisplayConfig) -> tuple[int, int, int]:
    """Връща цвета за лява/дясна ръка (или резервния цвят при неизвестна)."""
    if label.startswith("Left"):
        return disp_cfg.left_hand_color
    if label.startswith("Right"):
        return disp_cfg.right_hand_color
    return disp_cfg.box_color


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
    box_color: tuple[int, int, int],
    pill_color: tuple[int, int, int],
    text_color: tuple[int, int, int],
    thickness: int = 2,
    finger_count: int | None = None,
    gesture: str | None = None,
) -> None:
    """Рисува рамка и контрастна цветна лентичка с ID, брой пръсти, жест и увереност."""
    x1 = max(0, int(round(track.bbox[0])))
    y1 = max(0, int(round(track.bbox[1])))
    x2 = min(frame_w - 1, int(round(track.bbox[2])))
    y2 = min(frame_h - 1, int(round(track.bbox[3])))

    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, thickness)

    fingers_text = f" ({finger_count}/5)" if finger_count is not None else ""
    gesture_text = f" [{gesture}]" if gesture else ""
    score_text = f" {track.score * 100:.0f}%" if track.score > 0 else ""
    label = f"{track.label} #{track.track_id}{fingers_text}{gesture_text}{score_text}"

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    font_thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, font_thickness)
    pad_x, pad_y = 6, 4
    pill_w = text_w + 2 * pad_x
    pill_h = text_h + baseline + 2 * pad_y

    rect_x1 = max(0, min(x1, frame_w - 1 - pill_w))
    rect_x2 = min(frame_w - 1, rect_x1 + pill_w)
    if y1 - pill_h - 2 >= 0:
        rect_y2 = y1 - 2
        rect_y1 = rect_y2 - pill_h
    else:
        rect_y1 = max(0, min(y1 + 2, frame_h - 1 - pill_h))
        rect_y2 = min(frame_h - 1, rect_y1 + pill_h)

    cv2.rectangle(frame, (rect_x1, rect_y1), (rect_x2, rect_y2), pill_color, -1)
    text_pos = (rect_x1 + pad_x, rect_y1 + pad_y + text_h)
    cv2.putText(frame, label, text_pos, font, font_scale, text_color, font_thickness, cv2.LINE_AA)


def draw_hud(
    frame,
    fps: float,
    hand_count: int,
    max_hands: int,
    saved_count: int,
    stroke_count: int,
    show_faces: bool,
    show_hands: bool,
    show_skeleton: bool,
    show_gestures: bool,
    show_pinch_meter: bool,
    auto_capture: bool,
    use_smoothing: bool,
    air_draw_enabled: bool,
    draw_mode: str,
    brush_color: tuple[int, int, int],
    total_fingers: int | None,
    fg_color: tuple[int, int, int],
    shadow_color: tuple[int, int, int],
) -> None:
    """Показва FPS, броячи, контролите и индикатора за цвета на четката."""
    line1 = f"FPS: {fps:4.1f}"
    if show_hands:
        line1 += f" | Hands: {hand_count}/{max_hands}"
        if total_fingers is not None:
            line1 += f" | Fingers: {total_fingers}"
    line1 += f" | Photos: {saved_count}"
    if stroke_count > 0:
        line1 += f" | Strokes: {stroke_count}"

    line2 = (
        f"[f]Face:{'ON' if show_faces else 'OFF'} "
        f"[h]Hand:{'ON' if show_hands else 'OFF'} "
        f"[l]Skel:{'ON' if show_skeleton else 'OFF'} "
        f"[g]Gest:{'ON' if show_gestures else 'OFF'}"
    )

    line3 = (
        f"[p]Pinch:{'ON' if show_pinch_meter else 'OFF'} "
        f"[s]EMA:{'ON' if use_smoothing else 'OFF'} "
        f"[a]AutoCap:{'ON' if auto_capture else 'OFF'} "
        f"[c]Snap"
    )

    mode_short = "Point" if draw_mode == "Pointing" else "Pinch"
    line4 = (
        f"[d]Draw:{'ON' if air_draw_enabled else 'OFF'}({mode_short}) "
        f"[m]Mode [z]Undo [x]Clr [b]Col:"
    )

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    for text, pos in ((line1, (12, 22)), (line2, (12, 44)), (line3, (12, 66)), (line4, (12, 88))):
        cv2.putText(frame, text, pos, font, font_scale, shadow_color, 4, cv2.LINE_AA)
        cv2.putText(frame, text, pos, font, font_scale, fg_color, 1, cv2.LINE_AA)

    (line4_w, line4_h), _ = cv2.getTextSize(line4, font, font_scale, 1)
    swatch_center = (12 + line4_w + 10, 88 - line4_h // 2)
    cv2.circle(frame, swatch_center, 7, shadow_color, -1, cv2.LINE_AA)
    cv2.circle(frame, swatch_center, 5, brush_color, -1, cv2.LINE_AA)
    cv2.circle(frame, swatch_center, 6, (255, 255, 255), 1, cv2.LINE_AA)


def main(config: AppConfig = DEFAULT_CONFIG) -> None:
    face_tracker = build_tracker(config.face_tracker)
    hand_tracker = build_tracker(config.hand_tracker)

    det_cfg = config.detector
    conflict_cfg = config.conflict_filter
    disp_cfg = config.display
    gesture_cfg = config.gesture
    capture_cfg = config.capture
    air_draw_cfg = config.air_draw

    gesture_stabilizer = GestureStabilizer(
        window_size=gesture_cfg.stability_window,
        min_votes=gesture_cfg.stability_min_votes,
    )
    capture = GestureCaptureController(
        output_dir=capture_cfg.output_dir,
        trigger_gesture=capture_cfg.trigger_gesture,
        hold_seconds=capture_cfg.hold_seconds,
        cooldown_seconds=capture_cfg.cooldown_seconds,
        grace_seconds=capture_cfg.grace_seconds,
        flash_seconds=capture_cfg.flash_seconds,
        toast_seconds=capture_cfg.toast_seconds,
        file_extension=capture_cfg.file_extension,
    )
    air_draw = AirDrawController(
        brush_colors=air_draw_cfg.brush_colors,
        brush_thickness=air_draw_cfg.brush_thickness,
        opacity=air_draw_cfg.opacity,
        grace_seconds=air_draw_cfg.grace_seconds,
        min_point_distance=air_draw_cfg.min_point_distance,
        max_jump_distance=air_draw_cfg.max_jump_distance,
        point_smoothing_min_alpha=air_draw_cfg.point_smoothing_min_alpha,
        point_smoothing_max_alpha=air_draw_cfg.point_smoothing_max_alpha,
        default_mode=air_draw_cfg.default_mode,
    )

    show_faces = disp_cfg.show_faces
    show_hands = disp_cfg.show_hands
    show_skeleton = disp_cfg.show_skeleton
    show_gestures = disp_cfg.show_gestures
    show_pinch_meter = disp_cfg.show_pinch_meter
    auto_capture = capture_cfg.auto_capture_enabled
    air_draw_enabled = air_draw_cfg.enabled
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
            f"Камерата е активна: {camera.width}x{camera.height} | До {det_cfg.max_hands} ръце\n"
            f"Auto Capture: задръж [{capture_cfg.trigger_gesture}] за {capture_cfg.hold_seconds:.1f}s "
            f"-> {capture_cfg.output_dir}\n"
            "Air Draw: [d] вкл/изкл | [m] режим (Pointing/Pinch) | [b] цвят | [z] Undo | [x] Clear\n"
            "Останали: [f] лица | [h] ръце | [l] скелет | [g] жестове | [p] Pinch | "
            "[a] AutoCap | [c] снимка | [s] EMA | [q] / [Esc] изход"
        )

        try:
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("Неуспешно прочитане на кадър от камерата.")
                    break

                now = time.monotonic()
                clean_frame = frame.copy() if capture_cfg.save_clean_frame else None
                frame_h, frame_w = frame.shape[:2]
                face_dets, hand_dets = detectors.detect(
                    frame,
                    detect_faces=show_faces,
                    detect_hands=show_hands,
                )

                # Проход 1: събираме траковете, жестовете и обновяваме Air Draw (преди наслагването)
                need_gesture = show_gestures or air_draw_enabled
                total_fingers: int | None = None
                active_hand_ids: set[int] = set()
                hand_count = 0
                trigger_active = False
                hand_render_data: list[dict] = []

                if show_hands:
                    total_fingers = 0 if disp_cfg.show_finger_count else None
                    hand_tracks = hand_tracker.update(hand_dets, use_smoothing=use_smoothing)
                    hand_count = len(hand_tracks)

                    for track in hand_tracks:
                        active_hand_ids.add(track.track_id)
                        finger_count: int | None = None
                        gesture_name: str | None = None
                        pinch_closeness: float | None = None
                        draw_point = None
                        is_drawing = False

                        if track.landmarks is not None:
                            finger_states = None
                            if disp_cfg.show_finger_count or need_gesture:
                                finger_states = get_finger_states(
                                    track.landmarks,
                                    thumb_extend_ratio=gesture_cfg.thumb_extend_ratio,
                                    finger_extend_ratio=gesture_cfg.finger_extend_ratio,
                                )

                            if disp_cfg.show_finger_count and finger_states is not None:
                                finger_count = sum(finger_states)
                                total_fingers += finger_count

                            if need_gesture and finger_states is not None:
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
                                if show_gestures and gesture_name == capture_cfg.trigger_gesture:
                                    trigger_active = True

                            if show_pinch_meter:
                                pinch_metrics = get_pinch_metrics(
                                    track.landmarks,
                                    pinch_distance_ratio=gesture_cfg.pinch_distance_ratio,
                                    pinch_max_ratio=gesture_cfg.pinch_max_ratio,
                                )
                                if pinch_metrics is not None:
                                    pinch_closeness = pinch_metrics[1]

                            if air_draw_enabled:
                                draw_point = get_draw_point(track.landmarks, air_draw.mode)
                                draw_active = is_draw_gesture_active(
                                    mode=air_draw.mode,
                                    landmarks=track.landmarks,
                                    finger_states=finger_states,
                                    gesture_name=gesture_name,
                                    is_currently_drawing=air_draw.is_stroke_active(track.track_id),
                                    pinch_start_ratio=air_draw_cfg.pinch_start_ratio,
                                    pinch_release_ratio=air_draw_cfg.pinch_release_ratio,
                                    pinch_min_index_reach=air_draw_cfg.pinch_min_index_reach,
                                )
                                wrote_point = air_draw.update_hand(
                                    track.track_id,
                                    draw_point,
                                    active=draw_active,
                                    frame_w=frame_w,
                                    now=now,
                                )
                                is_drawing = wrote_point or air_draw.is_stroke_active(track.track_id)

                        hand_render_data.append(
                            {
                                "track": track,
                                "finger_count": finger_count,
                                "gesture_name": gesture_name,
                                "pinch_closeness": pinch_closeness,
                                "draw_point": draw_point,
                                "is_drawing": is_drawing,
                            }
                        )

                gesture_stabilizer.prune(active_hand_ids if need_gesture else set())
                air_draw.finalize_stale(
                    active_hand_ids if (show_hands and air_draw_enabled) else set(),
                    now=now,
                )

                # Наслагваме рисунката под рамките, скелета и текстовете за по-добра четимост
                if air_draw.has_content:
                    air_draw.composite(frame)

                # Проход 2: лица, скелети, Pinch метър, етикети и курсор за четката
                if show_faces:
                    face_dets = filter_face_hand_conflicts(
                        face_dets,
                        hand_dets,
                        max_suspect_score=conflict_cfg.max_suspect_score,
                        overlap_threshold=conflict_cfg.overlap_threshold,
                    )
                    for track in face_tracker.update(face_dets, use_smoothing=use_smoothing):
                        draw_labeled_box(
                            frame,
                            track,
                            frame_w,
                            frame_h,
                            box_color=disp_cfg.box_color,
                            pill_color=disp_cfg.box_color,
                            text_color=disp_cfg.label_text_color,
                        )

                for item in hand_render_data:
                    track = item["track"]
                    hand_color = get_hand_color(track.label, disp_cfg)
                    gesture_name = item["gesture_name"]
                    pinch_closeness = item["pinch_closeness"]

                    if track.landmarks is not None:
                        is_pinch_drawing = (
                            air_draw_enabled and air_draw.mode == "Pinch" and item["is_drawing"]
                        )
                        is_pinched = (
                            gesture_name == "Pinch"
                            if show_gestures
                            else (pinch_closeness is not None and pinch_closeness >= 1.0)
                        ) or is_pinch_drawing
                        is_pinch_muted = (
                            show_gestures and gesture_name == "Fist" and not is_pinch_drawing
                        )

                        if show_skeleton:
                            draw_hand_skeleton(
                                frame,
                                track.landmarks,
                                line_color=hand_color,
                                joint_color=disp_cfg.joint_color,
                                tip_color=disp_cfg.tip_color,
                                connection_thickness=disp_cfg.connection_thickness,
                                joint_radius=disp_cfg.joint_radius,
                                tip_radius=disp_cfg.tip_radius,
                            )

                        if show_pinch_meter and pinch_closeness is not None:
                            if (
                                not is_pinched
                                and not is_pinch_muted
                                and pinch_closeness >= gesture_cfg.pinch_line_threshold
                            ):
                                draw_pinch_approach_line(frame, track.landmarks, color=hand_color)

                            meter_color = (
                                disp_cfg.pinch_color
                                if is_pinched
                                else (disp_cfg.muted_color if is_pinch_muted else hand_color)
                            )
                            draw_pinch_meter(
                                frame,
                                track.bbox,
                                pinch_closeness,
                                frame_w,
                                frame_h,
                                fill_color=meter_color,
                                border_color=meter_color,
                                shadow_color=disp_cfg.hud_shadow_color,
                            )

                        if is_pinched:
                            draw_pinch_indicator(frame, track.landmarks, color=disp_cfg.pinch_color)
                    else:
                        is_pinched = False

                    box_color = disp_cfg.pinch_color if is_pinched else hand_color
                    box_thickness = 3 if is_pinched else 2
                    draw_labeled_box(
                        frame,
                        track,
                        frame_w,
                        frame_h,
                        box_color=box_color,
                        pill_color=hand_color,
                        text_color=disp_cfg.label_text_color,
                        thickness=box_thickness,
                        finger_count=item["finger_count"],
                        gesture=gesture_name if show_gestures else None,
                    )

                    if air_draw_enabled and item["draw_point"] is not None:
                        draw_brush_cursor(
                            frame,
                            item["draw_point"],
                            color=air_draw.current_color,
                            thickness=air_draw.brush_thickness,
                            is_drawing=item["is_drawing"],
                        )

                capture_state = capture.update(
                    trigger_active=show_hands and show_gestures and trigger_active,
                    enabled=auto_capture,
                    now=now,
                )

                annotated_snapshot = None if capture_cfg.save_clean_frame else frame.copy()

                def build_capture_frame():
                    if clean_frame is not None:
                        out = clean_frame.copy()
                        if air_draw_cfg.include_in_capture and air_draw.has_content:
                            air_draw.composite(out)
                        return out
                    return annotated_snapshot if annotated_snapshot is not None else frame

                if capture_state.should_capture:
                    capture.save_frame(build_capture_frame(), now=now)

                draw_hud(
                    frame,
                    camera.fps,
                    hand_count,
                    det_cfg.max_hands,
                    capture.saved_count,
                    air_draw.stroke_count,
                    show_faces,
                    show_hands,
                    show_skeleton,
                    show_gestures,
                    show_pinch_meter,
                    auto_capture,
                    use_smoothing,
                    air_draw_enabled,
                    air_draw.mode,
                    air_draw.current_color,
                    total_fingers=total_fingers,
                    fg_color=disp_cfg.box_color,
                    shadow_color=disp_cfg.hud_shadow_color,
                )

                if not capture_state.should_capture and capture_state.progress > 0.0:
                    draw_capture_progress(
                        frame,
                        trigger_gesture=capture_cfg.trigger_gesture,
                        progress=capture_state.progress,
                        remaining_seconds=capture_state.remaining_seconds,
                        accent_color=disp_cfg.capture_accent_color,
                        shadow_color=disp_cfg.hud_shadow_color,
                    )

                toast = capture.toast_info(now=now)
                if toast is not None:
                    draw_capture_toast(
                        frame,
                        text=toast[0],
                        accent_color=disp_cfg.capture_accent_color,
                        is_error=toast[1],
                    )

                draw_capture_flash(frame, capture.flash_alpha(now=now))

                cv2.imshow(disp_cfg.window_title, frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key in (ord("f"), ord("F")):
                    show_faces = not show_faces
                elif key in (ord("h"), ord("H")):
                    show_hands = not show_hands
                    if not show_hands:
                        air_draw.end_all_strokes()
                elif key in (ord("l"), ord("L")):
                    show_skeleton = not show_skeleton
                elif key in (ord("g"), ord("G")):
                    show_gestures = not show_gestures
                elif key in (ord("p"), ord("P")):
                    show_pinch_meter = not show_pinch_meter
                elif key in (ord("a"), ord("A")):
                    auto_capture = not auto_capture
                elif key in (ord("c"), ord("C")):
                    capture.save_frame(build_capture_frame(), now=now)
                elif key in (ord("d"), ord("D")):
                    air_draw_enabled = not air_draw_enabled
                    if not air_draw_enabled:
                        air_draw.end_all_strokes()
                elif key in (ord("m"), ord("M")):
                    air_draw.toggle_mode()
                elif key in (ord("b"), ord("B")):
                    air_draw.cycle_color()
                elif key in (ord("z"), ord("Z")):
                    air_draw.undo()
                elif key in (ord("x"), ord("X")):
                    air_draw.clear()
                elif key in (ord("s"), ord("S")):
                    use_smoothing = not use_smoothing
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
