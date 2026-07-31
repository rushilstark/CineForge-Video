"""
edit_analyzer.py
────────────────
Analyzes a reference edit video to extract its editing fingerprint:
- Cut positions and timing
- Zoom/pan motion detection (optical flow)
- Speed ramp detection
- Color grade profile
- Text overlay detection (OCR)
- Cuts-per-minute and section-level pacing
"""
from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .scene_detector import SceneInfo

logger = logging.getLogger(__name__)


@dataclass
class CutEvent:
    time_sec: float
    beat_aligned: bool = False


@dataclass
class ZoomEvent:
    time_sec: float
    zoom_rate: float      # positive = zoom in, negative = zoom out
    direction: str        # 'in' | 'out' | 'pan'


@dataclass
class SpeedEvent:
    time_sec: float
    speed_factor: float   # < 1 = slow-mo, > 1 = speed-up


@dataclass
class TextEvent:
    time_sec: float
    duration_sec: float
    text: str
    position: str = "center"   # 'center' | 'bottom' | 'top'
    x_frac: float = 0.5        # horizontal center as fraction of width
    y_frac: float = 0.5        # vertical center as fraction of height
    color_hex: str = "#FFFFFF"
    font_size_px: int = 72
    has_stroke: bool = True


@dataclass
class ReferenceShot:
    start_sec: float
    end_sec: float
    vibe_embedding: List[float]
    mean_rgb: List[float]
    lab_mean: List[float] = field(default_factory=list)
    lab_std: List[float] = field(default_factory=list)
    # Split-toning: separate color casts for shadows/midtones/highlights
    shadow_ab: List[float] = field(default_factory=list)   # [A_mean, B_mean] for L<85
    mid_ab: List[float] = field(default_factory=list)       # [A_mean, B_mean] for 85<=L<=170
    hi_ab: List[float] = field(default_factory=list)        # [A_mean, B_mean] for L>170
    l_histogram: List[float] = field(default_factory=list)  # 256-bin normalized L histogram
    zoom_direction: Optional[str] = None
    zoom_strength: float = 0.0
    grain_intensity: float = 0.0
    vignette_strength: float = 0.0
    transition_type: str = "hard_cut"
    speed_ramp: float = 1.0
    sat_mean: float = 0.5         # HSV saturation mean (0-1)
    sat_std: float = 0.2          # HSV saturation std (0-1)
    shake_score: float = 0.0      # 0-1 score for camera shake
    halation_intensity: float = 0.0 # 0-1 score for film glow
    reference_frame_path: str = "" # Path to reference frame for MKL


@dataclass
class QualityReport:
    """Quality feedback for reference-based editing path."""
    # Clip availability
    total_scenes: int = 0
    scenes_with_character: int = 0
    high_quality_scenes: int = 0  # aesthetic score > 0.6
    
    # Vibe matching quality
    vibe_match_available: bool = False
    avg_vibe_similarity: float = 0.0  # 0-1
    
    # Motion energy match
    avg_motion_energy: float = 0.5
    ref_motion_energy: float = 0.5
    motion_match_score: float = 0.0  # 0-1
    
    # Overall assessment
    can_produce_full_edit: bool = True
    recommended_strategy: str = "normal"  # "normal", "adaptive", "limited"
    message: str = ""
    
    def to_dict(self) -> dict:
        from dataclasses import asdict
        return asdict(self)
    
    @staticmethod
    def from_dict(d: dict) -> "QualityReport":
        return QualityReport(**d)


@dataclass
class EditStyle:
    """Complete editing fingerprint of the reference edit."""
    # Timing
    cuts: List[CutEvent]          = field(default_factory=list)
    cuts_per_minute: float        = 0.0
    avg_clip_duration_sec: float  = 2.0
    min_clip_duration_sec: float  = 0.5
    max_clip_duration_sec: float  = 5.0
    has_flash_cuts: bool          = False   # sub-0.3s cuts
    total_duration_sec: float     = 0.0
    resolution: Tuple[int, int]   = (1920, 1080) # (width, height)

    # Motion
    zoom_events: List[ZoomEvent]  = field(default_factory=list)
    dominant_zoom: str            = "none"  # 'in' | 'out' | 'none'
    has_zoom: bool                = False
    has_pan: bool                 = False

    # Speed
    speed_events: List[SpeedEvent] = field(default_factory=list)
    has_slowmo: bool               = False
    has_speedup: bool              = False

    # Text
    text_events: List[TextEvent]   = field(default_factory=list)
    has_text_overlays: bool        = False

    # Color
    color_profile: Optional[Dict]  = None   # from StyleMatch color_transfer
    mean_rgb: Optional[List[float]] = None  # RGB fallback for basic color matching

    # Beat alignment
    beat_alignment_ratio: float    = 0.0    # 0=random cuts, 1=all on beat
    
    # Cinematic Style
    letterbox_ratio: float         = 0.0    # crop ratio (e.g., 0.12 for 2.35:1 bars)
    reference_shots: List[ReferenceShot] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Serialize to a plain dict (JSON-safe) for Gradio state storage."""
        from dataclasses import asdict
        import dataclasses

        def _convert(obj):
            if dataclasses.is_dataclass(obj):
                return {k: _convert(v) for k, v in dataclasses.asdict(obj).items()}
            if isinstance(obj, list):
                return [_convert(i) for i in obj]
            if isinstance(obj, dict):
                return {k: _convert(v) for k, v in obj.items()}
            if isinstance(obj, tuple):
                return list(obj)
            return obj

        return _convert(self)

    @staticmethod
    def from_dict(d: dict) -> "EditStyle":
        """Reconstruct from a plain dict (e.g. deserialized from Gradio JSON state)."""
        if not isinstance(d, dict):
            return EditStyle()
        style = EditStyle()
        # Scalars and simple lists
        for key in ("cuts_per_minute", "avg_clip_duration_sec", "min_clip_duration_sec",
                    "max_clip_duration_sec", "has_flash_cuts", "total_duration_sec",
                    "dominant_zoom", "has_zoom", "has_pan", "has_slowmo", "has_speedup",
                    "has_text_overlays", "mean_rgb", "color_profile", "beat_alignment_ratio",
                    "letterbox_ratio"):
            if key in d:
                setattr(style, key, d[key])
        # resolution as tuple
        if "resolution" in d and d["resolution"]:
            res = d["resolution"]
            style.resolution = (int(res[0]), int(res[1]))
        # Nested dataclasses
        style.cuts = [CutEvent(**c) for c in (d.get("cuts") or [])]
        style.zoom_events = [ZoomEvent(**z) for z in (d.get("zoom_events") or [])]
        style.speed_events = [SpeedEvent(**s) for s in (d.get("speed_events") or [])]
        style.text_events = [TextEvent(**t) for t in (d.get("text_events") or [])]
        style.reference_shots = [ReferenceShot(**r) for r in (d.get("reference_shots") or [])]
        return style


def _detect_speed_ramps(
    video_path: str,
    shot_boundaries: List[Tuple[float, float]],
    fps: float,
) -> List[float]:
    """
    Detect per-shot speed factor using optical flow magnitude.
    Slow-mo footage has LOW optical flow (motion looks slow).
    Sped-up footage has HIGH optical flow per frame.
    Returns list of speed factors (one per shot boundary).
    """
    cap = cv2.VideoCapture(video_path)
    results = []
    global_flows = []  # collect all to compute baseline

    for start_sec, end_sec in shot_boundaries:
        mid = (start_sec + end_sec) / 2.0
        sample_times = np.linspace(start_sec + 0.1, end_sec - 0.1, min(5, max(2, int((end_sec - start_sec) * 2))))
        shot_flows = []

        prev_gray = None
        for t in sample_times:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ret, frame = cap.read()
            if not ret:
                continue
            small = cv2.resize(frame, (160, 90))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None:
                flow = cv2.calcOpticalFlowFarneback(
                    prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
                )
                mag = float(np.mean(np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)))
                shot_flows.append(mag)
                global_flows.append(mag)
            prev_gray = gray

        results.append(float(np.median(shot_flows)) if shot_flows else 1.0)

    cap.release()

    # Normalize: express each shot's flow as ratio to global median
    if global_flows:
        global_med = float(np.median(global_flows)) + 1e-6
        normalized = []
        for r in results:
            ratio = r / global_med
            if ratio < 0.45:    # clearly slow-mo
                normalized.append(0.5)
            elif ratio > 2.2:   # clearly sped up
                normalized.append(2.0)
            else:
                normalized.append(1.0)  # normal speed
        return normalized
    return [1.0] * len(shot_boundaries)


def _detect_camera_shake(shot_frames: List[np.ndarray]) -> float:
    """
    Detect camera shake by measuring the frequency of directional reversals
    in global optical flow across consecutive frames in a shot.
    """
    if len(shot_frames) < 4:
        return 0.0
        
    global_flows = []
    prev_gray = None
    for frame in shot_frames:
        small = cv2.resize(frame, (160, 90))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mean_dx = np.mean(flow[..., 0])
            mean_dy = np.mean(flow[..., 1])
            global_flows.append((mean_dx, mean_dy))
        prev_gray = gray
        
    if len(global_flows) < 2:
        return 0.0
        
    flows = np.array(global_flows)
    dot_products = np.sum(flows[:-1] * flows[1:], axis=1)
    mags1 = np.linalg.norm(flows[:-1], axis=1)
    mags2 = np.linalg.norm(flows[1:], axis=1)
    
    valid = (mags1 > 0.1) & (mags2 > 0.1)
    if not np.any(valid):
        return 0.0
        
    cos_theta = dot_products[valid] / (mags1[valid] * mags2[valid])
    # A negative dot product (< -0.5) means the global motion reversed direction (shake)
    reversals = np.sum(cos_theta < -0.5)
    
    # Scale score: e.g. 2 reversals in 6 frames is very shaky
    shake_score = min(1.0, float(reversals) / (len(cos_theta) * 0.5))
    return shake_score


def _detect_halation(frame: np.ndarray) -> float:
    """
    Detect film halation (red/orange glow around bright highlights).
    Finds bright regions (Luma > 200) and checks if the surrounding border
    is significantly redder/oranger than average.
    """
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:,:,0]
    A = lab[:,:,1]  # Green-Red axis
    
    # Mask for highlights
    bright_mask = (L > 220).astype(np.uint8)
    if bright_mask.sum() < 50:
        return 0.0  # Not enough highlights to measure
        
    # Dilate mask to find the "border" of the highlights (where halation bleeds)
    kernel = np.ones((5,5), np.uint8)
    dilated = cv2.dilate(bright_mask, kernel, iterations=2)
    border_mask = dilated - bright_mask
    
    if border_mask.sum() < 50:
        return 0.0
        
    # Measure the A channel (redness) in the border vs the rest of the image
    border_a = A[border_mask == 1].mean()
    global_a = A.mean()
    
    # If the border is significantly redder than the image average, it's halation
    red_shift = border_a - global_a
    intensity = max(0.0, float(red_shift)) / 20.0
    return min(1.0, intensity)


def _detect_grain(frame: np.ndarray) -> float:
    """Detect film grain intensity by measuring high-frequency noise."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    noise = gray - blurred
    intensity = float(np.std(noise))
    return min(1.0, max(0.0, (intensity - 2.0) / 13.0))


def _analyze_split_toning(frame: np.ndarray) -> dict:
    """Analyze split-toning: separate color casts for shadows/midtones/highlights."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:,:,0]
    A = lab[:,:,1]
    B = lab[:,:,2]
    
    result = {}
    # Shadow: L < 85 (dark regions)
    s_mask = L < 85
    if s_mask.sum() > 100:
        result['shadow_ab'] = [float(A[s_mask].mean()), float(B[s_mask].mean())]
    else:
        result['shadow_ab'] = [128.0, 128.0]
    
    # Midtone: 85 <= L <= 170
    m_mask = (L >= 85) & (L <= 170)
    if m_mask.sum() > 100:
        result['mid_ab'] = [float(A[m_mask].mean()), float(B[m_mask].mean())]
    else:
        result['mid_ab'] = [128.0, 128.0]
    
    # Highlight: L > 170
    h_mask = L > 170
    if h_mask.sum() > 100:
        result['hi_ab'] = [float(A[h_mask].mean()), float(B[h_mask].mean())]
    else:
        result['hi_ab'] = [128.0, 128.0]
    
    # L-channel histogram (256 bins, normalized)
    l_uint8 = L.astype(np.uint8).ravel()
    hist, _ = np.histogram(l_uint8, bins=256, range=(0, 256))
    hist_norm = hist.astype(np.float64) / (hist.sum() + 1e-10)
    result['l_histogram'] = hist_norm.tolist()
    
    return result


def _detect_vignette(frame: np.ndarray) -> float:
    """Detect vignette by comparing corner brightness to center brightness."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    ch, cw = int(h * 0.3), int(w * 0.3)
    center = gray[ch:h-ch, cw:w-cw]
    center_mean = float(center.mean())
    if center_mean < 10:
        return 0.0
    cs = int(h * 0.15)
    corners = np.concatenate([
        gray[:cs, :cs].ravel(), gray[:cs, -cs:].ravel(),
        gray[-cs:, :cs].ravel(), gray[-cs:, -cs:].ravel(),
    ])
    corner_mean = float(corners.mean())
    ratio = max(0.0, 1.0 - corner_mean / center_mean)
    return min(1.0, ratio * 2.5)


def detect_cuts(
    video_path: str,
    threshold: float = 30.0,
    min_gap_sec: float = 0.15,
) -> Tuple[List[float], List[str]]:
    """
    Detect cut timestamps and transition types in a video.

    Returns:
        (cut_times, transition_types)
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return [], []

    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    min_gap_frames = int(min_gap_sec * fps)
    fade_window = int(fps * 0.3)

    cuts = []
    transitions = []
    prev_gray = None
    frame_idx = 0
    last_cut_frame = -min_gap_frames
    recent_diffs = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(
            cv2.resize(frame, (320, 180)), cv2.COLOR_BGR2GRAY
        ).astype(np.float32)

        if prev_gray is not None:
            diff = float(np.mean(np.abs(gray - prev_gray)))
            recent_diffs.append(diff)
            if len(recent_diffs) > fade_window:
                recent_diffs.pop(0)

            if diff > threshold and (frame_idx - last_cut_frame) >= min_gap_frames:
                cuts.append(frame_idx / fps)
                last_cut_frame = frame_idx
                if diff > 80:
                    avg_b = float(gray.mean())
                    transitions.append("flash" if avg_b > 200 else "hard_cut")
                elif len(recent_diffs) >= 3:
                    ramp = recent_diffs[-3:]
                    transitions.append("fade" if all(r > threshold * 0.3 for r in ramp) else "hard_cut")
                else:
                    transitions.append("hard_cut")

        prev_gray = gray
        frame_idx += 1

    cap.release()
    return cuts, transitions


def detect_zoom_pan(
    video_path: str,
    sample_every: int = 3,
    min_rate: float = 0.4,
) -> List[ZoomEvent]:
    """
    Detect zoom and pan events using optical flow.

    A zoom-in = radial outward flow from center.
    A zoom-out = radial inward flow toward center.
    A pan = uniform translational flow.

    Args:
        video_path:   Path to video.
        sample_every: Analyze every Nth frame.
        min_rate:     Min flow magnitude to register an event.

    Returns:
        List of ZoomEvent objects.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    events: List[ZoomEvent] = []
    prev_gray = None
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % sample_every == 0:
            small = cv2.resize(frame, (320, 180))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

            if prev_gray is not None:
                try:
                    flow = cv2.calcOpticalFlowFarneback(
                        prev_gray, gray, None,
                        pyr_scale=0.5, levels=3, winsize=15,
                        iterations=3, poly_n=5, poly_sigma=1.2,
                        flags=0
                    )
                    h, w = flow.shape[:2]
                    ys, xs = np.mgrid[0:h:15, 0:w:15]
                    fx = flow[ys, xs, 0]
                    fy = flow[ys, xs, 1]

                    # src points are (xs, ys)
                    # dst points are (xs + fx, ys + fy)
                    src_pts = np.stack([xs.flatten(), ys.flatten()], axis=1).astype(np.float32)
                    dst_pts = np.stack([(xs + fx).flatten(), (ys + fy).flatten()], axis=1).astype(np.float32)

                    if len(src_pts) > 10:
                        # RANSAC perfectly separates global camera motion from subject motion
                        transform, inliers = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC)
                        if transform is not None:
                            a, b = transform[0, 0], transform[1, 0]
                            tx, ty = transform[0, 2], transform[1, 2]
                            
                            scale = float(np.sqrt(a**2 + b**2))
                            pan_mag = float(np.sqrt(tx**2 + ty**2))
                            
                            zoom_rate = scale - 1.0  # > 0 means zoom in
                            t = frame_idx / fps
                            
                            if abs(zoom_rate) > 0.005:  # 0.5% scale change per frame
                                events.append(ZoomEvent(
                                    time_sec=t,
                                    zoom_rate=zoom_rate,
                                    direction="in" if zoom_rate > 0 else "out",
                                ))
                            elif pan_mag > 2.0:
                                events.append(ZoomEvent(
                                    time_sec=t,
                                    zoom_rate=0.0,
                                    direction="pan",
                                ))
                except cv2.error:
                    pass

            prev_gray = gray
        frame_idx += 1

    cap.release()
    return events


def _extract_text_style(frame: np.ndarray, bbox: List[List[float]]) -> Tuple[str, int, bool]:
    """
    Extract text color, font size, and stroke presence from a bounding box.
    Returns: (color_hex, font_size_px, has_stroke)
    """
    try:
        xs = [int(p[0]) for p in bbox]
        ys = [int(p[1]) for p in bbox]
        x_min, x_max = max(0, min(xs)), min(frame.shape[1], max(xs))
        y_min, y_max = max(0, min(ys)), min(frame.shape[0], max(ys))
        
        if x_max <= x_min or y_max <= y_min:
            return "#FFFFFF", 72, True
            
        crop = frame[y_min:y_max, x_min:x_max]
        
        # 1. Font Size: bbox height is relative to 360p frame. Scale to 1080p.
        bh = y_max - y_min
        font_size = int((bh / 360.0) * 1080.0)
        
        # 2. Color Extraction using K-Means (k=2: text vs background)
        pixels = crop.reshape(-1, 3).astype(np.float32)
        if len(pixels) < 2:
            return "#FFFFFF", font_size, True
            
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        ret, labels, centers = cv2.kmeans(pixels, 2, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        
        # Heuristic: Center pixel is likely text
        center_y, center_x = crop.shape[0]//2, crop.shape[1]//2
        text_label = labels.reshape(crop.shape[:2])[center_y, center_x]
        
        text_color_bgr = centers[text_label]
        color_hex = f"#{int(text_color_bgr[2]):02x}{int(text_color_bgr[1]):02x}{int(text_color_bgr[0]):02x}"
        
        # 3. Stroke: Assume bright text gets a black stroke
        luma = 0.299 * text_color_bgr[2] + 0.587 * text_color_bgr[1] + 0.114 * text_color_bgr[0]
        has_stroke = luma > 100
        
        return color_hex, font_size, has_stroke
    except Exception as e:
        logger.warning("Error extracting text style: %s", e)
        return "#FFFFFF", 72, True


def detect_text_overlays(
    video_path: str,
    sample_every: int = 12,
) -> List[TextEvent]:
    """
    Detect text overlays in a video using EasyOCR.
    Falls back gracefully if EasyOCR is not installed.
    """
    try:
        import easyocr
        reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    except ImportError:
        logger.info("EasyOCR not installed — skipping text detection.")
        return []

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    events: List[TextEvent] = []
    frame_idx = 0
    active: Dict[str, float] = {}   # text → start_time

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % sample_every == 0:
            t = frame_idx / fps
            small = cv2.resize(frame, (640, 360))
            try:
                results = reader.readtext(small, detail=1, paragraph=True)
            except Exception:
                results = []

            found_texts = {}  # text -> (x_frac, y_frac, color, size, stroke)
            for r in results:
                bbox, text = r[0], r[1]
                if len(text.strip()) > 2:
                    xs = [p[0] for p in bbox]
                    ys = [p[1] for p in bbox]
                    bw = max(xs) - min(xs)
                    bh = max(ys) - min(ys)
                    area = bw * bh
                    # Screen is 640x360 = 230400. 3% is 6912.
                    if area > 6900:
                        cx = (min(xs) + max(xs)) / 2.0 / 640.0
                        cy = (min(ys) + max(ys)) / 2.0 / 360.0
                        
                        color, size, stroke = _extract_text_style(small, bbox)
                        found_texts[text.strip()] = (cx, cy, color, size, stroke)

            # New text appearing
            for txt, (cx, cy, color, size, stroke) in found_texts.items():
                if txt not in active:
                    # Determine position string from y_frac
                    if cy < 0.33:
                        pos = "top"
                    elif cy > 0.66:
                        pos = "bottom"
                    else:
                        pos = "center"
                    active[txt] = (t, pos, cx, cy, color, size, stroke)

            # Text that disappeared
            for txt in list(active.keys()):
                if txt not in found_texts:
                    start, pos, cx, cy, color, size, stroke = active.pop(txt)
                    events.append(TextEvent(
                        time_sec=start,
                        duration_sec=t - start,
                        text=txt,
                        position=pos,
                        x_frac=cx,
                        y_frac=cy,
                        color_hex=color,
                        font_size_px=size,
                        has_stroke=stroke,
                    ))

        frame_idx += 1

    # Close any still-active text
    total_sec = frame_idx / fps
    for txt, (start, pos, cx, cy, color, size, stroke) in active.items():
        events.append(TextEvent(
            time_sec=start,
            duration_sec=total_sec - start,
            text=txt,
            position=pos,
            x_frac=cx,
            y_frac=cy,
            color_hex=color,
            font_size_px=size,
            has_stroke=stroke,
        ))

    cap.release()
    return events


def assess_source_quality(
    scenes: List[SceneInfo],
    face_scores: Dict[str, float],
    text_scores: Dict[str, float],
    edit_style: EditStyle,
    clip_embeddings: Optional[Dict[str, List[float]]] = None,
    min_face_score: float = 0.05,
) -> QualityReport:
    """
    Assess source movie quality for reference-based editing.
    
    Returns a QualityReport with feedback about whether the source can support
    the reference style and what strategy to use.
    """
    from .clip_scorer import aesthetic_score, motion_energy_score
    
    report = QualityReport()
    report.total_scenes = len(scenes)
    
    # Count scenes with character
    report.scenes_with_character = sum(
        1 for s in scenes
        if face_scores.get(s.clip_path or "", 0.0) >= min_face_score
    )
    
    # Count high-quality scenes (aesthetic > 0.6)
    report.high_quality_scenes = 0
    motion_energies = []
    
    for s in scenes:
        path = s.clip_path or ""
        if path and os.path.exists(path):
            try:
                aes = aesthetic_score(path)
                if aes > 0.6:
                    report.high_quality_scenes += 1
                mot = motion_energy_score(path)
                motion_energies.append(mot)
            except Exception:
                pass
    
    if motion_energies:
        report.avg_motion_energy = sum(motion_energies) / len(motion_energies)
    
    # Assess vibe matching availability
    report.vibe_match_available = bool(
        clip_embeddings and edit_style.reference_shots
    )
    
    if report.vibe_match_available:
        # Calculate average vibe similarity
        similarities = []
        for shot in edit_style.reference_shots:
            ref_emb = shot.vibe_embedding
            if not ref_emb:
                continue
            for path, clip_emb in clip_embeddings.items():
                if clip_emb:
                    import numpy as np
                    c_emb = np.array(clip_emb, dtype=np.float32)
                    r_emb = np.array(ref_emb, dtype=np.float32)
                    if c_emb.size > 0 and r_emb.size > 0:
                        c_norm = np.linalg.norm(c_emb)
                        r_norm = np.linalg.norm(r_emb)
                        if c_norm > 0 and r_norm > 0:
                            sim = np.dot(c_emb / c_norm, r_emb / r_norm)
                            similarities.append(float((sim + 1.0) / 2.0))
        
        if similarities:
            report.avg_vibe_similarity = sum(similarities) / len(similarities)
    
    # Calculate reference motion energy from reference shots
    ref_motions = []
    for shot in edit_style.reference_shots:
        # Estimate motion from speed ramp
        if shot.speed_ramp < 0.8:
            ref_motions.append(0.2)  # slow-mo = low motion
        elif shot.speed_ramp > 1.2:
            ref_motions.append(0.8)  # speed up = high motion
        else:
            ref_motions.append(0.5)  # normal
    
    if ref_motions:
        report.ref_motion_energy = sum(ref_motions) / len(ref_motions)
    
    report.motion_match_score = 1.0 - abs(
        report.avg_motion_energy - report.ref_motion_energy
    )
    
    # Determine if we can produce a full edit
    # Need at least 8 scenes with character for a reasonable edit
    min_scenes_needed = max(8, len(edit_style.reference_shots))
    
    if report.scenes_with_character < min_scenes_needed * 0.5:
        # Less than 50% of needed scenes
        report.can_produce_full_edit = False
        report.recommended_strategy = "limited"
        report.message = (
            f"Only {report.scenes_with_character}/{min_scenes_needed} scenes with character. "
            f"Recommend using style-based path or shorter edit with clip reuse."
        )
    elif report.scenes_with_character < min_scenes_needed:
        # Between 50-100% of needed scenes
        report.can_produce_full_edit = True
        report.recommended_strategy = "adaptive"
        report.message = (
            f"Found {report.scenes_with_character}/{min_scenes_needed} scenes with character. "
            f"Will use adaptive strategies (clip reuse, shorter edit)."
        )
    else:
        # Enough scenes
        report.can_produce_full_edit = True
        report.recommended_strategy = "normal"
        report.message = (
            f"Good source quality: {report.scenes_with_character} scenes with character. "
            f"Can produce full edit matching reference style."
        )
    
    return report


def analyze_reference(
    video_path: str,
    audio_path: Optional[str] = None,
) -> EditStyle:
    """
    Full analysis of a reference edit video.

    Args:
        video_path:  Path to the reference edit.
        audio_path:  Optional separate audio file (uses video audio if None).

    Returns:
        EditStyle with all detected characteristics.
    """
    logger.info("Analyzing reference edit: %s", video_path)
    style = EditStyle()

    # ── Video info ─────────────────────────────────────
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error("Could not open reference video: %s", video_path)
        return style
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    style.resolution = (w, h)
    
    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    style.total_duration_sec = total_frames / fps
    cap.release()

    # ── Cut detection ──────────────────────────────────
    logger.info("  Detecting cuts...")
    cut_times, transition_types = detect_cuts(video_path)
    style.cuts = [CutEvent(time_sec=t) for t in cut_times]
    style.cuts_per_minute = (
        len(cut_times) / style.total_duration_sec * 60
        if style.total_duration_sec > 0 else 0
    )

    if cut_times:
        durations = [
            cut_times[i + 1] - cut_times[i]
            for i in range(len(cut_times) - 1)
        ]
        if durations:
            style.avg_clip_duration_sec = float(np.mean(durations))
            style.min_clip_duration_sec = float(np.min(durations))
            style.max_clip_duration_sec = float(np.max(durations))
            style.has_flash_cuts = style.min_clip_duration_sec < 0.3
            
            # Heuristic for speed ramps: high variance in clip lengths (dramatic pacing)
            if style.max_clip_duration_sec > 2.5 and style.min_clip_duration_sec < 1.0:
                style.has_slowmo = True

    # ── Zoom/pan detection ─────────────────────────────
    logger.info("  Detecting zoom/pan...")
    zoom_events = detect_zoom_pan(video_path)
    style.zoom_events = zoom_events
    if zoom_events:
        style.has_zoom = any(e.direction in ("in", "out") for e in zoom_events)
        style.has_pan  = any(e.direction == "pan" for e in zoom_events)
        directions = [e.direction for e in zoom_events if e.direction != "pan"]
        if directions:
            from collections import Counter
            style.dominant_zoom = Counter(directions).most_common(1)[0][0]

    # ── Text overlay detection ─────────────────────────
    logger.info("  Detecting text overlays...")
    text_events = detect_text_overlays(video_path)
    style.text_events = text_events
    style.has_text_overlays = len(text_events) > 0

    # ── Color & Letterbox & Vibe Analysis ──────────────────────────
    logger.info("  Extracting style (Color, Letterbox, Vibe)...")
    
    # Define shot boundaries
    shot_boundaries = []
    if not cut_times:
        shot_boundaries = [(0.0, style.total_duration_sec)]
    else:
        shot_boundaries.append((0.0, cut_times[0]))
        for i in range(len(cut_times) - 1):
            shot_boundaries.append((cut_times[i], cut_times[i+1]))
        shot_boundaries.append((cut_times[-1], style.total_duration_sec))

    try:
        from .clip_scorer import _get_model
        from PIL import Image
        import torch
        model, preprocess, _ = _get_model()
        device = next(model.parameters()).device
    except Exception as e:
        logger.warning("Failed to load CLIP for vibe extraction: %s", e)
        model = None

    cap = cv2.VideoCapture(video_path)
    reference_shots = []
    sampled_frames = []

    # Detect speed ramps across all shots upfront
    logger.info("  Detecting speed ramps...")
    shot_speed_factors = _detect_speed_ramps(video_path, shot_boundaries, fps)

    for shot_idx, (start_sec, end_sec) in enumerate(shot_boundaries):
        dur = end_sec - start_sec

        # ── FIX 1: Sample 7 frames spread across shot, take MEDIAN stats ──────
        n_samples = 7
        sample_times = np.linspace(
            start_sec + dur * 0.1,
            end_sec - dur * 0.1,
            n_samples
        )
        shot_frames = []
        for t in sample_times:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ret, f = cap.read()
            if ret:
                shot_frames.append(f)

        if not shot_frames:
            continue

        # Use the middle frame for CLIP embedding (most representative)
        mid_frame = shot_frames[len(shot_frames) // 2]
        sampled_frames.append(mid_frame)
        rgb_frame = cv2.cvtColor(mid_frame, cv2.COLOR_BGR2RGB)

        # Compute per-channel median across all sampled frames
        all_bgr = np.stack([f.reshape(-1, 3) for f in shot_frames], axis=0)  # (N, pixels, 3)
        median_bgr = np.median(all_bgr.reshape(len(shot_frames), -1, 3), axis=0).mean(axis=0)
        shot_rgb = [float(median_bgr[2]), float(median_bgr[1]), float(median_bgr[0])]

        # LAB stats: compute per-frame then take median
        lab_means_all, lab_stds_all = [], []
        for f in shot_frames:
            lf = cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(np.float32)
            lab_means_all.append([lf[:,:,c].mean() for c in range(3)])
            lab_stds_all.append([lf[:,:,c].std() for c in range(3)])
        lab_mean = list(np.median(lab_means_all, axis=0).astype(float))
        lab_std  = list(np.median(lab_stds_all,  axis=0).astype(float))

        # Split-toning, grain, vignette from median frame
        split_tone = _analyze_split_toning(mid_frame)
        grain      = float(np.median([_detect_grain(f) for f in shot_frames]))
        vignette   = float(np.median([_detect_vignette(f) for f in shot_frames]))

        # HSV saturation stats
        sat_vals = []
        for f in shot_frames:
            hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV).astype(np.float32)
            sat_vals.append(hsv[:,:,1].mean() / 255.0)
        sat_mean = float(np.median(sat_vals))
        sat_stds = []
        for f in shot_frames:
            hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV).astype(np.float32)
            sat_stds.append(hsv[:,:,1].std() / 255.0)
        sat_std = float(np.median(sat_stds))
        
        # Advanced VFX detection
        shake = _detect_camera_shake(shot_frames)
        halation = float(np.median([_detect_halation(f) for f in shot_frames]))
        
        # Transition type for this shot
        trans = "hard_cut"
        if shot_idx > 0 and shot_idx - 1 < len(transition_types):
            trans = transition_types[shot_idx - 1]

        # Speed ramp for this shot
        speed = shot_speed_factors[shot_idx] if shot_idx < len(shot_speed_factors) else 1.0
        
        # Vibe Embedding
        shot_emb = []
        if model is not None:
            pil_img = Image.fromarray(rgb_frame)
            img_tensor = preprocess(pil_img).unsqueeze(0).to(device)
            with torch.no_grad():
                img_feat = model.encode_image(img_tensor)
                img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
                shot_emb = img_feat.cpu().numpy()[0].tolist()
                
        # Per-shot zoom
        shot_zoom_dir = None
        shot_zoom_strength = 0.0
        shot_zooms = [e for e in zoom_events if start_sec <= e.time_sec < end_sec]
        if shot_zooms:
            from collections import Counter
            dirs = [e.direction for e in shot_zooms]
            shot_zoom_dir = Counter(dirs).most_common(1)[0][0]
            shot_zoom_strength = float(np.mean([abs(e.zoom_rate) for e in shot_zooms]))
            shot_zoom_strength = min(0.3, max(0.05, shot_zoom_strength * 0.15))

        # Save reference frame for MKL
        import os
        cache_dir = "cache/ref_frames"
        os.makedirs(cache_dir, exist_ok=True)
        ref_frame_path = os.path.abspath(os.path.join(cache_dir, f"ref_shot_{shot_idx:04d}.jpg"))
        cv2.imwrite(ref_frame_path, mid_frame, [cv2.IMWRITE_JPEG_QUALITY, 90])

        reference_shots.append(ReferenceShot(
            start_sec=start_sec,
            end_sec=end_sec,
            vibe_embedding=shot_emb,
            mean_rgb=shot_rgb,
            lab_mean=lab_mean,
            lab_std=lab_std,
            shadow_ab=split_tone['shadow_ab'],
            mid_ab=split_tone['mid_ab'],
            hi_ab=split_tone['hi_ab'],
            l_histogram=split_tone['l_histogram'],
            zoom_direction=shot_zoom_dir,
            zoom_strength=shot_zoom_strength,
            grain_intensity=grain,
            vignette_strength=vignette,
            transition_type=trans,
            speed_ramp=speed,
            sat_mean=sat_mean,
            sat_std=sat_std,
            shake_score=shake,
            halation_intensity=halation,
            reference_frame_path=ref_frame_path,
        ))
        
    style.reference_shots = reference_shots
    cap.release()

    if sampled_frames:
        # 1. Calculate average RGB
        all_pixels = np.vstack([f.reshape(-1, 3) for f in sampled_frames])
        mean_bgr = all_pixels.mean(axis=0)
        style.mean_rgb = [float(mean_bgr[2]), float(mean_bgr[1]), float(mean_bgr[0])] # R, G, B
        
        # 2. Detect Letterbox
        avg_frame = np.mean(np.array(sampled_frames), axis=0)
        gray_avg = cv2.cvtColor(avg_frame.astype(np.uint8), cv2.COLOR_BGR2GRAY)
        h, w = gray_avg.shape
        
        top_crop = 0
        for y in range(h // 2):
            if np.mean(gray_avg[y, :]) > 15:
                top_crop = y
                break
                
        bottom_crop = 0
        for y in range(h - 1, h // 2, -1):
            if np.mean(gray_avg[y, :]) > 15:
                bottom_crop = h - 1 - y
                break
                
        if top_crop > h * 0.05 and abs(top_crop - bottom_crop) < h * 0.05:
            style.letterbox_ratio = float(top_crop) / float(h)
            logger.info(f"  Detected cinematic letterbox (ratio: {style.letterbox_ratio:.2f})")


    logger.info(
        "Reference analysis complete: %.1f CPM, zoom=%s, text=%d events",
        style.cuts_per_minute, style.has_zoom, len(style.text_events),
    )
    return style
