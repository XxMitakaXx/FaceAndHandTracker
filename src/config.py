from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
CAPTURES_DIR = PROJECT_ROOT / "captures"


@dataclass(frozen=True)
class CameraConfig:
    index: int = 0
    mirror: bool = True


@dataclass(frozen=True)
class DetectorConfig:
    face_model_path: Path = MODELS_DIR / "blaze_face_short_range.tflite"
    hand_model_path: Path = MODELS_DIR / "hand_landmarker.task"
    face_confidence: float = 0.7
    max_hands: int = 4
    hand_detection_confidence: float = 0.5
    hand_presence_confidence: float = 0.5
    hand_tracking_confidence: float = 0.5
    hand_padding: int = 20
    swap_handedness: bool = True


@dataclass(frozen=True)
class TrackerConfig:
    min_alpha: float = 0.25
    max_alpha: float = 0.90
    low_move_ratio: float = 0.02
    high_move_ratio: float = 0.18
    iou_threshold: float = 0.3
    max_distance: float = 150.0
    min_hits: int = 3
    max_missed: int = 5


@dataclass(frozen=True)
class ConflictFilterConfig:
    max_suspect_score: float = 0.85
    overlap_threshold: float = 0.55


@dataclass(frozen=True)
class GestureConfig:
    thumb_extend_ratio: float = 1.12
    finger_extend_ratio: float = 1.12
    pinch_distance_ratio: float = 0.35
    pinch_max_ratio: float = 1.20
    pinch_line_threshold: float = 0.45
    pinch_min_index_reach: float = 0.55
    thumb_vertical_ratio: float = 0.8
    victory_vertical_ratio: float = 0.8
    stability_window: int = 5
    stability_min_votes: int = 3


@dataclass(frozen=True)
class CaptureConfig:
    output_dir: Path = CAPTURES_DIR
    trigger_gesture: str = "Victory"
    hold_seconds: float = 1.5
    cooldown_seconds: float = 2.5
    grace_seconds: float = 0.25
    flash_seconds: float = 0.25
    toast_seconds: float = 2.0
    save_clean_frame: bool = True
    file_extension: str = ".png"
    auto_capture_enabled: bool = True


@dataclass(frozen=True)
class AirDrawConfig:
    enabled: bool = False
    default_mode: str = "Pointing"  # "Pointing" или "Pinch"
    brush_thickness: int = 5
    opacity: float = 1.0            # 1.0 = без frame.copy() и addWeighted за по-висок FPS
    grace_seconds: float = 0.30
    min_point_distance: float = 3.0
    max_jump_distance: float = 260.0
    point_smoothing_min_alpha: float = 0.40
    point_smoothing_max_alpha: float = 0.90
    pinch_start_ratio: float = 0.38
    pinch_release_ratio: float = 0.55
    pinch_min_index_reach: float = 0.40
    include_in_capture: bool = True
    brush_colors: tuple[tuple[int, int, int], ...] = (
        (255, 210, 0),    # BGR: циан
        (0, 128, 255),    # BGR: оранжево
        (255, 0, 255),    # BGR: магента
        (0, 255, 0),      # BGR: зелено
        (0, 255, 255),    # BGR: жълто
        (0, 0, 255),      # BGR: червено
        (255, 255, 255),  # BGR: бяло
    )


@dataclass(frozen=True)
class DisplayConfig:
    window_title: str = "Face & Hand Tracker"
    box_color: tuple[int, int, int] = (0, 255, 0)               # BGR: зелено (лица / резервен цвят)
    left_hand_color: tuple[int, int, int] = (255, 210, 0)       # BGR: циан (лява ръка)
    right_hand_color: tuple[int, int, int] = (0, 128, 255)      # BGR: оранжево (дясна ръка)
    joint_color: tuple[int, int, int] = (255, 255, 255)         # BGR: бели стави
    tip_color: tuple[int, int, int] = (0, 255, 255)             # BGR: жълти върхове
    pinch_color: tuple[int, int, int] = (255, 0, 255)           # BGR: магента при Pinch
    capture_accent_color: tuple[int, int, int] = (180, 255, 0)  # BGR: ментово зелено (Auto Capture)
    muted_color: tuple[int, int, int] = (110, 110, 110)         # BGR: сиво (притъмнен метър при Fist)
    label_text_color: tuple[int, int, int] = (0, 0, 0)          # BGR: черен текст върху цветен етикет
    joint_radius: int = 3
    tip_radius: int = 5
    connection_thickness: int = 2
    hud_shadow_color: tuple[int, int, int] = (0, 0, 0)          # BGR: черно
    show_faces: bool = True
    show_hands: bool = True
    show_skeleton: bool = True
    show_finger_count: bool = True
    show_gestures: bool = True
    show_pinch_meter: bool = True
    use_smoothing: bool = True


@dataclass(frozen=True)
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    face_tracker: TrackerConfig = field(
        default_factory=lambda: TrackerConfig(
            min_alpha=0.20,
            max_alpha=0.75,
            low_move_ratio=0.02,
            high_move_ratio=0.16,
            iou_threshold=0.3,
            max_distance=150.0,
            min_hits=3,
            max_missed=5,
        )
    )
    hand_tracker: TrackerConfig = field(
        default_factory=lambda: TrackerConfig(
            min_alpha=0.25,
            max_alpha=0.92,
            low_move_ratio=0.02,
            high_move_ratio=0.15,
            iou_threshold=0.2,
            max_distance=300.0,
            min_hits=2,
            max_missed=4,
        )
    )
    conflict_filter: ConflictFilterConfig = field(default_factory=ConflictFilterConfig)
    gesture: GestureConfig = field(default_factory=GestureConfig)
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    air_draw: AirDrawConfig = field(default_factory=AirDrawConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)


DEFAULT_CONFIG = AppConfig()
