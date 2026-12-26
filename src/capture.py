from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import time

import cv2
import numpy as np


@dataclass(frozen=True)
class CaptureState:
    should_capture: bool
    progress: float
    remaining_seconds: float


class GestureCaptureController:
    """Управлява задържане на жест, cooldown, запис на снимки и визуална обратна връзка."""

    def __init__(
        self,
        output_dir: Path,
        trigger_gesture: str = "Victory",
        hold_seconds: float = 1.5,
        cooldown_seconds: float = 2.5,
        grace_seconds: float = 0.25,
        flash_seconds: float = 0.25,
        toast_seconds: float = 2.0,
        file_extension: str = ".png",
    ) -> None:
        self.output_dir = output_dir
        self.trigger_gesture = trigger_gesture
        self.hold_seconds = max(0.2, hold_seconds)
        self.cooldown_seconds = max(0.0, cooldown_seconds)
        self.grace_seconds = max(0.0, grace_seconds)
        self.flash_seconds = max(0.0, flash_seconds)
        self.toast_seconds = max(0.0, toast_seconds)
        self.file_extension = file_extension if file_extension.startswith(".") else f".{file_extension}"

        self._hold_start: float | None = None
        self._last_seen: float | None = None
        self._cooldown_until: float = 0.0
        self._flash_until: float = 0.0
        self._toast_until: float = 0.0
        self._toast_text: str | None = None
        self._toast_is_error: bool = False
        self._saved_count: int = 0

    @property
    def saved_count(self) -> int:
        return self._saved_count

    def update(self, trigger_active: bool, enabled: bool = True, now: float | None = None) -> CaptureState:
        """Обновява таймера за задържане и връща дали да се заснеме кадър."""
        now = time.monotonic() if now is None else now
        in_cooldown = now < self._cooldown_until

        if not enabled or in_cooldown:
            self._hold_start = None
            self._last_seen = None
            return CaptureState(should_capture=False, progress=0.0, remaining_seconds=0.0)

        if trigger_active:
            if self._hold_start is None:
                self._hold_start = now
            self._last_seen = now

            elapsed = max(0.0, now - self._hold_start)
            progress = min(1.0, elapsed / self.hold_seconds)
            remaining = max(0.0, self.hold_seconds - elapsed)

            if elapsed >= self.hold_seconds:
                self._hold_start = None
                self._last_seen = None
                return CaptureState(should_capture=True, progress=1.0, remaining_seconds=0.0)
            return CaptureState(should_capture=False, progress=progress, remaining_seconds=remaining)

        if (
            self._hold_start is not None
            and self._last_seen is not None
            and (now - self._last_seen) <= self.grace_seconds
        ):
            elapsed = min(self.hold_seconds, max(0.0, self._last_seen - self._hold_start))
            progress = min(1.0, elapsed / self.hold_seconds)
            remaining = max(0.0, self.hold_seconds - elapsed)
            return CaptureState(should_capture=False, progress=progress, remaining_seconds=remaining)

        self._hold_start = None
        self._last_seen = None
        return CaptureState(should_capture=False, progress=0.0, remaining_seconds=0.0)

    def save_frame(self, frame, now: float | None = None) -> Path | None:
        """Записва кадъра в output_dir и стартира ефектите за светкавица и съобщение."""
        now = time.monotonic() if now is None else now
        self._hold_start = None
        self._last_seen = None

        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            stem = f"capture_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]}"
            path = self.output_dir / f"{stem}{self.file_extension}"
            counter = 1
            while path.exists():
                path = self.output_dir / f"{stem}_{counter:02d}{self.file_extension}"
                counter += 1

            ok = cv2.imwrite(str(path), frame)
        except OSError:
            ok = False
            path = None

        if not ok or path is None:
            self._toast_text = "Capture failed"
            self._toast_is_error = True
            self._toast_until = now + self.toast_seconds
            self._cooldown_until = now + min(1.0, self.cooldown_seconds)
            return None

        self._saved_count += 1
        self._toast_text = f"Saved: {path.name}"
        self._toast_is_error = False
        self._toast_until = now + self.toast_seconds
        self._flash_until = now + self.flash_seconds
        self._cooldown_until = now + self.cooldown_seconds
        print(f"Запазена снимка: {path}")
        return path

    def flash_alpha(self, now: float | None = None) -> float:
        """Сила на светкавицата (0.0..1.0)."""
        now = time.monotonic() if now is None else now
        if self.flash_seconds <= 0.0 or now >= self._flash_until:
            return 0.0
        return min(1.0, (self._flash_until - now) / self.flash_seconds)

    def toast_info(self, now: float | None = None) -> tuple[str, bool] | None:
        """Връща (текст, дали_е_грешка) или None, ако съобщението е изтекло."""
        now = time.monotonic() if now is None else now
        if self._toast_text is None or now >= self._toast_until:
            return None
        return (self._toast_text, self._toast_is_error)


def draw_capture_flash(frame, alpha: float) -> None:
    """Наслагва кратка бяла светкавица върху кадъра."""
    if alpha <= 0.0:
        return
    strength = min(0.75, alpha * 0.75)
    white = np.full_like(frame, 255)
    cv2.addWeighted(white, strength, frame, 1.0 - strength, 0, dst=frame)


def draw_capture_progress(
    frame,
    trigger_gesture: str,
    progress: float,
    remaining_seconds: float,
    accent_color: tuple[int, int, int],
    shadow_color: tuple[int, int, int] = (0, 0, 0),
) -> None:
    """Рисува лента за напредък и обратен брояч долу в центъра на кадъра."""
    if progress <= 0.0:
        return

    frame_h, frame_w = frame.shape[:2]
    bar_w = min(280, max(120, frame_w - 40))
    bar_h = 14
    bar_x1 = (frame_w - bar_w) // 2
    bar_x2 = bar_x1 + bar_w
    bar_y2 = max(bar_h + 24, frame_h - 24)
    bar_y1 = bar_y2 - bar_h

    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (20, 20, 20), -1)
    inner_w = max(0, bar_w - 2)
    fill_w = int(round(inner_w * max(0.0, min(1.0, progress))))
    if fill_w > 0:
        cv2.rectangle(frame, (bar_x1 + 1, bar_y1 + 1), (bar_x1 + 1 + fill_w, bar_y2 - 1), accent_color, -1)
    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), accent_color, 1)

    text = f"Hold {trigger_gesture}: {remaining_seconds:.1f}s"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    (text_w, _), _ = cv2.getTextSize(text, font, font_scale, 1)
    text_x = max(8, (frame_w - text_w) // 2)
    text_y = bar_y1 - 8

    cv2.putText(frame, text, (text_x, text_y), font, font_scale, shadow_color, 4, cv2.LINE_AA)
    cv2.putText(frame, text, (text_x, text_y), font, font_scale, accent_color, 1, cv2.LINE_AA)


def draw_capture_toast(
    frame,
    text: str,
    accent_color: tuple[int, int, int],
    is_error: bool = False,
) -> None:
    """Показва кратко потвърждение за запазена снимка (или грешка) долу в центъра."""
    frame_h, frame_w = frame.shape[:2]
    border_color = (60, 60, 255) if is_error else accent_color
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.52
    thickness = 1
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad_x, pad_y = 10, 6

    pill_w = min(frame_w - 16, text_w + 2 * pad_x)
    pill_h = text_h + baseline + 2 * pad_y
    rect_x1 = max(8, (frame_w - pill_w) // 2)
    rect_x2 = min(frame_w - 8, rect_x1 + pill_w)
    rect_y2 = max(pill_h + 8, frame_h - 20)
    rect_y1 = rect_y2 - pill_h

    cv2.rectangle(frame, (rect_x1, rect_y1), (rect_x2, rect_y2), (20, 20, 20), -1)
    cv2.rectangle(frame, (rect_x1, rect_y1), (rect_x2, rect_y2), border_color, 1)
    text_pos = (rect_x1 + pad_x, rect_y1 + pad_y + text_h)
    cv2.putText(frame, text, text_pos, font, font_scale, border_color, thickness, cv2.LINE_AA)
