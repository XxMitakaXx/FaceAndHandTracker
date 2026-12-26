import time

import cv2


class CameraStream:
    """Обвивка около cv2.VideoCapture с огледално обръщане и изгладен FPS брояч."""

    def __init__(self, camera_index: int = 0, mirror: bool = True) -> None:
        self.camera_index = camera_index
        self.mirror = mirror
        self._cap = cv2.VideoCapture(camera_index)

        if not self._cap.isOpened():
            self._cap.release()
            raise RuntimeError(
                f"Неуспешно отваряне на камерата (индекс {camera_index}). "
                "Провери правата в System Settings и дали друго приложение не я ползва."
            )

        self._prev_time: float | None = None
        self.fps: float = 0.0

    @property
    def width(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    @property
    def height(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def read(self):
        ok, frame = self._cap.read()
        if not ok:
            return False, None

        if self.mirror:
            frame = cv2.flip(frame, 1)

        now = time.monotonic()
        if self._prev_time is not None:
            dt = now - self._prev_time
            if dt > 0:
                instant_fps = 1.0 / dt
                self.fps = instant_fps if self.fps == 0.0 else (0.9 * self.fps + 0.1 * instant_fps)
        self._prev_time = now

        return True, frame

    def release(self) -> None:
        self._cap.release()

    def __enter__(self) -> "CameraStream":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
