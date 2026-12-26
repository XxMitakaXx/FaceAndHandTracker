from dataclasses import dataclass
import math


BBox = tuple[float, float, float, float]  # (x1, y1, x2, y2)

Point2D = tuple[float, float]

@dataclass
class Detection:
    bbox: BBox
    label: str
    score: float
    landmarks: list[Point2D] | None = None

@dataclass
class TrackedObject:
    track_id: int
    bbox: BBox
    label: str
    score: float
    landmarks: list[Point2D] | None = None
    hits: int = 1
    missed: int = 0


def _intersection_area(box_a: BBox, box_b: BBox) -> float:
    inter_x1 = max(box_a[0], box_b[0])
    inter_y1 = max(box_a[1], box_b[1])
    inter_x2 = min(box_a[2], box_b[2])
    inter_y2 = min(box_a[3], box_b[3])
    return max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)


def compute_iou(box_a: BBox, box_b: BBox) -> float:
    """Изчислява Intersection over Union (припокриване) между два правоъгълника."""
    inter_area = _intersection_area(box_a, box_b)
    if inter_area == 0.0:
        return 0.0

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0.0 else 0.0


def box_overlap_ratio(inner: BBox, other: BBox) -> float:
    """Каква част от площта на inner попада вътре в other (0.0 .. 1.0)."""
    inner_area = max(0.0, inner[2] - inner[0]) * max(0.0, inner[3] - inner[1])
    if inner_area == 0.0:
        return 0.0
    return _intersection_area(inner, other) / inner_area


def center_distance(box_a: BBox, box_b: BBox) -> float:
    """Евклидово разстояние между центровете на два правоъгълника (в пиксели)."""
    acx = (box_a[0] + box_a[2]) * 0.5
    acy = (box_a[1] + box_a[3]) * 0.5
    bcx = (box_b[0] + box_b[2]) * 0.5
    bcy = (box_b[1] + box_b[3]) * 0.5
    return math.hypot(acx - bcx, acy - bcy)


class BoxTracker:
    """Тракер с IoU + centroid асоцииране, адаптивна EMA и debounce."""

    def __init__(
        self,
        min_alpha: float = 0.25,
        max_alpha: float = 0.90,
        low_move_ratio: float = 0.02,
        high_move_ratio: float = 0.18,
        iou_threshold: float = 0.3,
        max_distance: float = 150.0,
        min_hits: int = 3,
        max_missed: int = 5,
    ) -> None:
        self.min_alpha = min_alpha
        self.max_alpha = max_alpha
        self.low_move_ratio = low_move_ratio
        self.high_move_ratio = high_move_ratio
        self.iou_threshold = iou_threshold
        self.max_distance = max_distance
        self.min_hits = min_hits
        self.max_missed = max_missed

        self._next_id = 1
        self._tracks: dict[int, TrackedObject] = {}

    def _compute_alpha(self, old: BBox, new: BBox) -> float:
        """Пресмята alpha спрямо изместването, мащабирано по размера на рамката."""
        box_w = max(1.0, new[2] - new[0])
        box_h = max(1.0, new[3] - new[1])
        box_size = (box_w + box_h) * 0.5

        dist = center_distance(old, new)
        edge_shift = max(abs(new[i] - old[i]) for i in range(4))
        rel_move = max(dist, edge_shift) / box_size

        span = self.high_move_ratio - self.low_move_ratio
        if span <= 0.0:
            return self.max_alpha

        t = (rel_move - self.low_move_ratio) / span
        t = max(0.0, min(1.0, t))
        return self.min_alpha + t * (self.max_alpha - self.min_alpha)

    def update(self, detections: list[Detection], use_smoothing: bool = True) -> list[TrackedObject]:
        unmatched_tracks = set(self._tracks.keys())
        unmatched_dets = set(range(len(detections)))
        matched_pairs: list[tuple[int, int]] = []

        # 1. Свързване по припокриване (IoU)
        iou_candidates: list[tuple[float, int, int]] = []
        for tid in unmatched_tracks:
            for did in unmatched_dets:
                iou = compute_iou(self._tracks[tid].bbox, detections[did].bbox)
                if iou >= self.iou_threshold:
                    iou_candidates.append((iou, tid, did))
        iou_candidates.sort(key=lambda item: item[0], reverse=True)

        for _, tid, did in iou_candidates:
            if tid in unmatched_tracks and did in unmatched_dets:
                matched_pairs.append((tid, did))
                unmatched_tracks.remove(tid)
                unmatched_dets.remove(did)

        # 2. Резервно свързване по най-близък център
        dist_candidates: list[tuple[float, int, int]] = []
        for tid in unmatched_tracks:
            for did in unmatched_dets:
                dist = center_distance(self._tracks[tid].bbox, detections[did].bbox)
                if dist <= self.max_distance:
                    dist_candidates.append((dist, tid, did))
        dist_candidates.sort(key=lambda item: item[0])

        for _, tid, did in dist_candidates:
            if tid in unmatched_tracks and did in unmatched_dets:
                matched_pairs.append((tid, did))
                unmatched_tracks.remove(tid)
                unmatched_dets.remove(did)

        # 3. Обновяване с адаптивна EMA
        for tid, did in matched_pairs:
            track = self._tracks[tid]
            det = detections[did]
            old = track.bbox
            new = det.bbox
            a = self._compute_alpha(old, new) if use_smoothing else 1.0
            b = 1.0 - a
            track.bbox = (
                a * new[0] + b * old[0],
                a * new[1] + b * old[1],
                a * new[2] + b * old[2],
                a * new[3] + b * old[3],
            )
            track.label = det.label
            track.score = det.score
            if det.landmarks is not None:
                if (
                        use_smoothing
                        and track.landmarks is not None
                        and len(track.landmarks) == len(det.landmarks)
                ):
                    track.landmarks = [
                        (a * nx + b * ox, a * ny + b * oy)
                        for (ox, oy), (nx, ny) in zip(track.landmarks, det.landmarks)
                    ]
                else:
                    track.landmarks = det.landmarks
            track.hits += 1
            track.missed = 0

        # 4. Дебаунс и премахване на изгубени тракове
        for tid in unmatched_tracks:
            track = self._tracks[tid]
            track.missed += 1
            unconfirmed_lost = track.hits < self.min_hits and track.missed > 0
            expired = track.missed > self.max_missed
            if unconfirmed_lost or expired:
                del self._tracks[tid]

        # 5. Нови тракове
        for did in sorted(unmatched_dets):
            det = detections[did]
            self._tracks[self._next_id] = TrackedObject(
                track_id=self._next_id,
                bbox=det.bbox,
                label=det.label,
                score=det.score,
            )
            self._next_id += 1

        return [
            track
            for track in sorted(self._tracks.values(), key=lambda t: t.track_id)
            if track.hits >= self.min_hits
        ]
