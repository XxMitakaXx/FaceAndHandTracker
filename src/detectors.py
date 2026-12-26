from contextlib import ExitStack
from pathlib import Path
import time

import cv2
import mediapipe as mp

from src.tracker import Detection


SWAP_HAND = {"Left": "Right", "Right": "Left"}


class VisionDetectors:
    """Управлява MediaPipe Face Detector и Hand Landmarker в режим VIDEO."""

    def __init__(
        self,
        face_model_path: Path,
        hand_model_path: Path,
        face_confidence: float = 0.7,
        max_hands: int = 2,
        hand_detection_confidence: float = 0.5,
        hand_presence_confidence: float = 0.5,
        hand_tracking_confidence: float = 0.5,
        hand_padding: int = 20,
        swap_handedness: bool = True,
    ) -> None:
        for path in (face_model_path, hand_model_path):
            if not path.exists():
                raise FileNotFoundError(
                    f"Липсва моделният файл: {path}\n"
                    "Изтегли го в папка models/ и опитай отново."
                )

        self.hand_padding = hand_padding
        self.swap_handedness = swap_handedness
        self._start_time = time.monotonic()
        self._last_timestamp_ms = -1

        face_options = mp.tasks.vision.FaceDetectorOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(face_model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            min_detection_confidence=face_confidence,
        )

        hand_options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(hand_model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=hand_detection_confidence,
            min_hand_presence_confidence=hand_presence_confidence,
            min_tracking_confidence=hand_tracking_confidence,
        )

        self._stack = ExitStack()
        try:
            self._face_detector = self._stack.enter_context(
                mp.tasks.vision.FaceDetector.create_from_options(face_options)
            )
            self._hand_landmarker = self._stack.enter_context(
                mp.tasks.vision.HandLandmarker.create_from_options(hand_options)
            )
        except Exception:
            self._stack.close()
            raise

    def _next_timestamp_ms(self) -> int:
        timestamp_ms = int((time.monotonic() - self._start_time) * 1000)
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms
        return timestamp_ms

    def detect(
        self,
        frame_bgr,
        detect_faces: bool = True,
        detect_hands: bool = True,
    ) -> tuple[list[Detection], list[Detection]]:
        face_detections: list[Detection] = []
        hand_detections: list[Detection] = []

        if not detect_faces and not detect_hands:
            return face_detections, hand_detections

        frame_h, frame_w = frame_bgr.shape[:2]
        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = self._next_timestamp_ms()

        if detect_faces:
            face_result = self._face_detector.detect_for_video(mp_image, timestamp_ms)
            for detection in face_result.detections:
                bbox = detection.bounding_box
                x1 = float(max(0, bbox.origin_x))
                y1 = float(max(0, bbox.origin_y))
                x2 = float(min(frame_w - 1, bbox.origin_x + bbox.width))
                y2 = float(min(frame_h - 1, bbox.origin_y + bbox.height))
                score = detection.categories[0].score if detection.categories else 0.0
                face_detections.append(Detection(bbox=(x1, y1, x2, y2), label="Face", score=score))

        if detect_hands:
            hand_result = self._hand_landmarker.detect_for_video(mp_image, timestamp_ms)
            for idx, hand_landmarks in enumerate(hand_result.hand_landmarks):
                points = [(lm.x * frame_w, lm.y * frame_h) for lm in hand_landmarks]
                xs = [p[0] for p in points]
                ys = [p[1] for p in points]

                x1 = float(max(0, min(xs) - self.hand_padding))
                y1 = float(max(0, min(ys) - self.hand_padding))
                x2 = float(min(frame_w - 1, max(xs) + self.hand_padding))
                y2 = float(min(frame_h - 1, max(ys) + self.hand_padding))

                if idx < len(hand_result.handedness) and hand_result.handedness[idx]:
                    category = hand_result.handedness[idx][0]
                    raw_name = category.category_name
                    hand_name = SWAP_HAND.get(raw_name, raw_name) if self.swap_handedness else raw_name
                    label = f"{hand_name} Hand"
                    score = category.score
                else:
                    label = "Hand"
                    score = 0.0

                hand_detections.append(
                    Detection(bbox=(x1, y1, x2, y2), label=label, score=score, landmarks=points)
                )

        return face_detections, hand_detections

    def close(self) -> None:
        self._stack.close()

    def __enter__(self) -> "VisionDetectors":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
