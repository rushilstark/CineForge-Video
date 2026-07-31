"""
scene_detector.py
─────────────────
Detects scene/shot boundaries in a video using PySceneDetect.
Handles 2GB+ files via streaming. Caches results to disk.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

CACHE_DIR = Path("cache")


@dataclass
class SceneInfo:
    """Metadata for a single detected scene."""
    scene_id: int
    start_sec: float
    end_sec: float
    duration_sec: float
    thumbnail_path: str       # JPEG path
    video_path: str           # source video
    clip_path: str = ""      # extracted clip path (filled later)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "SceneInfo":
        return SceneInfo(**d)


def _cache_key(video_path: str) -> str:
    """Stable cache key based on file name + size."""
    stat = os.stat(video_path)
    raw = f"{os.path.basename(video_path)}:{stat.st_size}"
    return hashlib.md5(raw.encode()).hexdigest()[:16]


def _thumb_path(cache_dir: Path, scene_id: int) -> str:
    return str(cache_dir / f"thumb_{scene_id:04d}.jpg")


def _extract_thumbnail(
    video_path: str,
    timestamp_sec: float,
    out_path: str,
    size: tuple = (320, 180),
) -> str:
    """Extract a JPEG thumbnail at a specific timestamp."""
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_MSEC, timestamp_sec * 1000)
    ret, frame = cap.read()
    cap.release()
    if ret:
        frame = cv2.resize(frame, size)
        cv2.imwrite(out_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return out_path


def detect_scenes(
    video_path: str,
    threshold: float = 27.0,
    min_scene_len_sec: float = 0.5,
    downscale: int = 2,
    use_cache: bool = True,
) -> List[SceneInfo]:
    """
    Detect all scene boundaries in a video.

    Streams the file — safe for 2GB+ inputs.
    Results are cached so repeated calls on the same file are instant.

    Args:
        video_path:        Path to the source video.
        threshold:         Sensitivity (lower = more scenes). Default 27.
        min_scene_len_sec: Minimum scene duration to keep.
        downscale:         Reduce frame size by this factor for speed.
        use_cache:         Load cached results if available.

    Returns:
        List of SceneInfo objects sorted by start time.
    """
    video_path = os.path.abspath(video_path)
    key = _cache_key(video_path)
    cache_dir = CACHE_DIR / key
    cache_file = cache_dir / "scenes.json"

    # ── Load from cache ────────────────────────────────
    if use_cache and cache_file.exists():
        logger.info("Loading scene cache: %s", cache_file)
        with open(cache_file) as f:
            raw = json.load(f)
        scenes = [SceneInfo.from_dict(d) for d in raw]
        # Verify thumbnails still exist
        if all(os.path.exists(s.thumbnail_path) for s in scenes):
            return scenes
        logger.warning("Thumbnails missing, re-detecting scenes.")

    cache_dir.mkdir(parents=True, exist_ok=True)

    # ── Detect with PySceneDetect ──────────────────────
    try:
        from scenedetect import ContentDetector, SceneManager, open_video
        video = open_video(video_path, framerate=None)
        scene_manager = SceneManager()
        scene_manager.add_detector(
            ContentDetector(threshold=threshold, min_scene_len=1)
        )
        scene_manager.detect_scenes(
            video,
            show_progress=False,
            frame_skip=downscale - 1,
        )
        raw_scenes = scene_manager.get_scene_list()
    except Exception as e:
        logger.error("PySceneDetect failed: %s. Falling back to fixed splits.", e)
        raw_scenes = []

    # ── Fallback: split into fixed-length chunks ───────
    if not raw_scenes:
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        duration = max(1.0, total / fps) if total > 0 else 1.0
        chunk = 3.0  # 3-second chunks
        n_chunks = max(1, int(duration / chunk))  # always at least 1 chunk
        boundaries = [(i * chunk, min((i + 1) * chunk, duration))
                      for i in range(n_chunks)]
        scenes_out = []
        for i, (s, e) in enumerate(boundaries):
            if e - s < min_scene_len_sec:
                continue
            mid = (s + e) / 2
            thumb = _thumb_path(cache_dir, i)
            _extract_thumbnail(video_path, mid, thumb)
            scenes_out.append(SceneInfo(
                scene_id=i, start_sec=s, end_sec=e,
                duration_sec=e - s, thumbnail_path=thumb,
                video_path=video_path,
            ))
        # If still empty (e.g. video < min_scene_len_sec), make one scene for the whole duration
        if not scenes_out:
            thumb = _thumb_path(cache_dir, 0)
            _extract_thumbnail(video_path, duration / 2, thumb)
            scenes_out.append(SceneInfo(
                scene_id=0, start_sec=0.0, end_sec=duration,
                duration_sec=duration, thumbnail_path=thumb,
                video_path=video_path,
            ))
        _save_cache(scenes_out, cache_file)
        return scenes_out

    # ── Convert PySceneDetect output ───────────────────
    scenes_out = []
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    cap.release()

    for i, (start_tc, end_tc) in enumerate(raw_scenes):
        start_sec = start_tc.get_seconds()
        end_sec = end_tc.get_seconds()
        dur = end_sec - start_sec

        if dur < min_scene_len_sec:
            continue

        mid = start_sec + dur / 2
        thumb = _thumb_path(cache_dir, len(scenes_out))
        _extract_thumbnail(video_path, mid, thumb)

        scenes_out.append(SceneInfo(
            scene_id=len(scenes_out),
            start_sec=start_sec,
            end_sec=end_sec,
            duration_sec=dur,
            thumbnail_path=thumb,
            video_path=video_path,
        ))

    logger.info("Detected %d scenes in %s", len(scenes_out), video_path)
    _save_cache(scenes_out, cache_file)
    return scenes_out


def _save_cache(scenes: List[SceneInfo], cache_file: Path) -> None:
    with open(cache_file, "w") as f:
        json.dump([s.to_dict() for s in scenes], f, indent=2)


def extract_clip(
    scene: SceneInfo,
    output_dir: str,
    padding_sec: float = 0.0,
    mute_audio: bool = False,
) -> str:
    """
    Extract a scene as a standalone clip file using FFmpeg stream-copy.
    Fast — no re-encoding.

    Args:
        scene:      SceneInfo to extract.
        output_dir: Directory to save the clip.
        padding_sec: Extra seconds added to each end.
        mute_audio: If True, removes audio from the clip (for style-based path).

    Returns:
        Path to the extracted clip MP4.
    """
    import subprocess

    out_path = os.path.join(
        output_dir, f"clip_{scene.scene_id:04d}.mp4"
    )
    if os.path.exists(out_path):
        return out_path

    start = max(0.0, scene.start_sec - padding_sec)
    duration = scene.duration_sec + 2 * padding_sec

    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start),
        "-i", scene.video_path,
        "-t", str(duration),
        "-c", "copy",
    ]
    
    # Add -an to remove audio if mute_audio is True
    if mute_audio:
        cmd.append("-an")
    
    cmd.extend([
        "-avoid_negative_ts", "make_zero",
        out_path,
    ])
    
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=120)
        if result.returncode != 0:
            logger.error("FFmpeg clip extract failed: %s", result.stderr.decode()[:200])
            return None
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        logger.error("FFmpeg clip extract error: %s", e)
        return None
    return out_path
