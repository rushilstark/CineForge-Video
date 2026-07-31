"""
face_matcher.py
───────────────
Identifies which video clips contain a specific character.

Pipeline:
  1. MediaPipe Face Detection — fast, finds face bounding boxes
  2. DeepFace verification — compares face against reference photo

Optimized for Apple Silicon M-series (runs well on CPU via MediaPipe XNNPACK).
"""
from __future__ import annotations

import logging
import os
import tempfile
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ── mediapipe / deepface are imported lazily to allow partial use ────────────

DEFAULT_MATCH_THRESHOLD = 0.45   # distance below this = same person
DEFAULT_SAMPLE_EVERY    = 15     # sample 1 frame every N frames


def _load_face_detector():
    """Lazy-load MediaPipe face detector."""
    import mediapipe as mp
    mp_face = mp.solutions.face_detection
    return mp_face.FaceDetection(model_selection=1, min_detection_confidence=0.5)


def detect_faces_in_frame(
    frame_bgr: np.ndarray,
    detector,
) -> List[Tuple[int, int, int, int]]:
    """
    Detect face bounding boxes in a BGR frame.

    Args:
        frame_bgr: OpenCV BGR image.
        detector:  MediaPipe FaceDetection instance.

    Returns:
        List of (x, y, w, h) bounding boxes (pixel coords).
    """
    import mediapipe as mp
    h, w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    result = detector.process(rgb)

    boxes = []
    if result.detections:
        for det in result.detections:
            bb = det.location_data.relative_bounding_box
            x1 = max(0, int(bb.xmin * w))
            y1 = max(0, int(bb.ymin * h))
            bw = int(bb.width  * w)
            bh = int(bb.height * h)
            boxes.append((x1, y1, bw, bh))
    return boxes


def crop_face(
    frame_bgr: np.ndarray,
    box: Tuple[int, int, int, int],
    margin: float = 0.3,
) -> np.ndarray:
    """
    Crop and return a face region with added margin.

    Args:
        frame_bgr: Full frame.
        box:       (x, y, w, h) bounding box.
        margin:    Fraction of box size to add as padding.

    Returns:
        Cropped BGR face image.
    """
    h, w = frame_bgr.shape[:2]
    x, y, bw, bh = box
    pad_x = int(bw * margin)
    pad_y = int(bh * margin)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(w, x + bw + pad_x)
    y2 = min(h, y + bh + pad_y)
    return frame_bgr[y1:y2, x1:x2]


def compare_faces(
    face_crop_bgr: np.ndarray,
    reference_photo_path: str,
    threshold: float = DEFAULT_MATCH_THRESHOLD,
) -> Tuple[bool, float]:
    """
    Compare a face crop against a reference photo.

    Args:
        face_crop_bgr:       Cropped face as BGR numpy array.
        reference_photo_path: Path to the reference photo.
        threshold:            Distance threshold for a match.

    Returns:
        (is_match: bool, distance: float)
    """
    from deepface import DeepFace

    # Write face crop to temp file
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        tmp_path = f.name

    try:
        cv2.imwrite(tmp_path, face_crop_bgr)
        result = DeepFace.verify(
            img1_path=tmp_path,
            img2_path=reference_photo_path,
            model_name="VGG-Face",
            detector_backend="skip",   # face already cropped
            enforce_detection=False,
            distance_metric="cosine",
        )
        distance = float(result.get("distance", 1.0))
        return distance < threshold, distance
    except Exception as e:
        logger.debug("DeepFace compare failed: %s", e)
        return False, 1.0
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def score_clip_for_character(
    video_path: str,
    reference_photo_path: str,
    sample_every: int = DEFAULT_SAMPLE_EVERY,
    threshold: float = DEFAULT_MATCH_THRESHOLD,
    max_frames: int = 30,
) -> float:
    """
    Score a video clip for the presence of a specific character.

    Samples frames, detects faces, compares to reference photo.

    Args:
        video_path:            Path to the clip video.
        reference_photo_path:  Path to reference photo of character.
        sample_every:          Check every Nth frame.
        threshold:             Face match distance threshold.
        max_frames:            Max frames to check (for speed).

    Returns:
        Score in [0, 1]:
          0.0 = character not present
          0.5 = character appears briefly
          1.0 = character is main subject throughout
    """
    if not os.path.exists(reference_photo_path):
        raise FileNotFoundError(f"Reference photo not found: {reference_photo_path}")

    detector = _load_face_detector()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0.0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    checked = 0
    matched = 0
    frames_with_any_face = 0

    frame_idx = 0
    while checked < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % sample_every != 0:
            frame_idx += 1
            continue

        boxes = detect_faces_in_frame(frame, detector)
        if boxes:
            frames_with_any_face += 1
            for box in boxes:
                crop = crop_face(frame, box)
                if crop.size == 0:
                    continue
                is_match, dist = compare_faces(
                    crop, reference_photo_path, threshold
                )
                if is_match:
                    # Weight by confidence: closer distance = higher weight
                    matched += 1.0 - min(dist / threshold, 1.0)
                    break   # one match per frame is enough

        checked += 1
        frame_idx += 1

    cap.release()

    if checked == 0:
        return 0.0

    # Score: ratio of matched frames weighted by confidence
    score = matched / checked
    return float(np.clip(score, 0.0, 1.0))


def batch_score_clips(
    clip_paths: List[str],
    reference_photo_path: str,
    sample_every: int = DEFAULT_SAMPLE_EVERY,
    threshold: float = DEFAULT_MATCH_THRESHOLD,
    progress_callback=None,
) -> Dict[str, float]:
    """
    Score multiple clips for character presence.

    Args:
        clip_paths:           List of clip video paths.
        reference_photo_path: Path to character reference photo.
        sample_every:         Sample frequency.
        threshold:            Face match threshold.
        progress_callback:    Called with (current, total) after each clip.

    Returns:
        Dict mapping clip_path → face_score (0→1).
    """
    scores: Dict[str, float] = {}
    total = len(clip_paths)

    for i, path in enumerate(clip_paths):
        try:
            score = score_clip_for_character(
                path, reference_photo_path,
                sample_every=sample_every,
                threshold=threshold,
            )
        except Exception as e:
            logger.warning("Face scoring failed for %s: %s", path, e)
            score = 0.0

        scores[path] = score
        logger.debug("Face score %s: %.3f", os.path.basename(path), score)

        if progress_callback:
            progress_callback(i + 1, total)

    return scores
