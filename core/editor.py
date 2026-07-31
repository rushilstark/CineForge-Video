"""
editor.py
─────────
Assembles selected clips into a final edit:
  1. Extract raw clips from movie
  2. Apply effects (zoom, speed, color grade)
  3. Concatenate in beat-aligned order
  4. Mix with music (fade in, fade out)
  5. Apply text overlays (separate pass, fast re-render)
  6. Export final MP4
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np

from .clip_selector import SelectedClip
from .beat_analyzer import BeatGrid
from .edit_analyzer import EditStyle
from .effects import (
    apply_zoom, apply_speed, apply_text_overlays,
    apply_color_grade, apply_film_grain, apply_vignette,
    apply_all_effects, TextConfig,
)
from .scene_detector import extract_clip

logger = logging.getLogger(__name__)


def _ffmpeg_concat(
    clip_paths: List[str],
    output_path: str,
    fps: Optional[float] = None,
    resolution: Optional[tuple] = None,
    fade_indices: Optional[set] = None,
) -> str:
    """
    Concatenate multiple video clips.
    Uses ultra-fast FFmpeg concat demuxer for hard cuts (stream copy).
    Falls back to re-encoding if stream copy fails.
    """
    if not clip_paths:
        raise ValueError("No clips to concatenate.")

    import tempfile

    # ── Fast Path: FFmpeg Concat Demuxer (stream copy — no re-encode) ──
    # Try this first regardless of fade_indices; fades will be handled below if it works
    fd, list_path = tempfile.mkstemp(suffix=".txt", text=True)
    try:
        with os.fdopen(fd, 'w') as f:
            for path in clip_paths:
                f.write(f"file '{os.path.abspath(path)}'\n")

        cmd = [
            "ffmpeg", "-y", "-f", "concat", "-safe", "0",
            "-i", list_path, "-c", "copy", output_path
        ]
        result = subprocess.run(cmd, capture_output=True, timeout=300)
        if result.returncode == 0 and os.path.exists(output_path) and os.path.getsize(output_path) > 1000:
            return output_path
        logger.warning("FFmpeg stream-copy concat failed, re-encoding: %s", result.stderr.decode()[:300])
    finally:
        if os.path.exists(list_path):
            os.remove(list_path)

    # ── Fallback: FFmpeg re-encode concat (handles codec/resolution mismatches) ──
    # Build a filter_complex that scales all clips to the same resolution then concats
    target_w, target_h = resolution or (1280, 720)
    fps_val = fps or 25.0

    filter_parts = []
    for i in range(len(clip_paths)):
        filter_parts.append(
            f"[{i}:v]scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,"
            f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2,fps={fps_val}[v{i}];"
        )

    concat_v = "".join(f"[v{i}]" for i in range(len(clip_paths)))
    filter_complex = "".join(filter_parts) + f"{concat_v}concat=n={len(clip_paths)}:v=1:a=0[vout]"

    cmd = ["ffmpeg", "-y"]
    for path in clip_paths:
        cmd.extend(["-i", path])
    cmd.extend([
        "-filter_complex", filter_complex,
        "-map", "[vout]",
        "-an",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
        output_path
    ])

    timeout_s = max(120, 10 * len(clip_paths))
    result = subprocess.run(cmd, capture_output=True, timeout=timeout_s)
    if result.returncode != 0:
        logger.error("FFmpeg re-encode concat also failed: %s", result.stderr.decode()[-500:])
        raise RuntimeError(f"Failed to concatenate {len(clip_paths)} clips.")
    return output_path


def _has_audio(video_path: str) -> bool:
    try:
        cmd = ["ffprobe", "-i", video_path, "-show_streams", "-select_streams", "a", "-loglevel", "error"]
        res = subprocess.run(cmd, capture_output=True, timeout=15)
        return len(res.stdout.strip()) > 0
    except Exception:
        return False


def _mix_music(
    video_path: str,
    music_path: str,
    output_path: str,
    fade_in_sec: float = 0.5,
    fade_out_sec: float = 1.5,
) -> str:
    """
    Mix music audio into a video.
    If the video has native audio, uses Sidechain Compression (Ducking) 
    so the music ducks under loud transients.
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    # Guard against corrupt/missing file returning 0 or -1 frames
    if frames <= 0:
        duration = 60.0  # safe fallback
    else:
        duration = frames / fps

    has_native = _has_audio(video_path)
    
    cmd = ["ffmpeg", "-y", "-i", video_path, "-i", music_path]

    if has_native:
        # Sidechain compress: [1:a] (music) ducks when [0:a] (video) is loud
        fade = f"afade=t=in:st=0:d={fade_in_sec:.2f},afade=t=out:st={max(0, duration - fade_out_sec):.2f}:d={fade_out_sec:.2f}"
        filter_complex = (
            f"[1:a]{fade},volume=0.85[bgm];"
            f"[0:a]volume=1.0[voice];"
            f"[bgm][voice]sidechaincompress=threshold=0.08:ratio=4:attack=5:release=150[comp_bg];"
            f"[comp_bg][voice]amix=inputs=2:duration=first:weights='1 0.8':dropout_transition=2[aout]"
        )
        cmd.extend([
            "-filter_complex", filter_complex,
            "-map", "0:v",
            "-map", "[aout]",
        ])
    else:
        # No native audio, just replace with music
        fade = f"afade=t=in:st=0:d={fade_in_sec:.2f},afade=t=out:st={max(0, duration - fade_out_sec):.2f}:d={fade_out_sec:.2f}"
        cmd.extend([
            "-map", "0:v",
            "-map", "1:a",
            "-filter:a", fade,
        ])

    cmd.extend([
        "-t", str(duration),
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        output_path,
    ])
    result = subprocess.run(cmd, capture_output=True, timeout=300)
    if result.returncode != 0:
        logger.error("Music mix failed: %s", result.stderr.decode()[:300])
        shutil.copy(video_path, output_path)
    return output_path


def assemble_edit(
    selected_clips: List[SelectedClip],
    beat_grid: BeatGrid,
    edit_style: EditStyle,
    music_path: str,
    output_dir: str,
    output_name: str = "edit.mp4",
    text_configs: Optional[List[TextConfig]] = None,
    apply_grade: bool = True,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> str:
    """
    Full pipeline: clips → effects → assemble → music → text → final MP4.

    Args:
        selected_clips:  Ordered SelectedClip list from clip_selector.
        beat_grid:       Analyzed music beat grid.
        edit_style:      Reference edit fingerprint.
        music_path:      Path to music file (MP3/WAV/AAC).
        output_dir:      Directory for intermediate and final files.
        output_name:     Final output filename.
        text_configs:    Optional text overlays.
        apply_grade:     Whether to apply color grading from reference.
        progress_callback: Called with (stage_name, fraction_done).

    Returns:
        Path to the final assembled video.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    clips_dir = output_dir / "clips"
    fx_dir    = output_dir / "fx"
    clips_dir.mkdir(exist_ok=True)
    fx_dir.mkdir(exist_ok=True)

    import time
    pipeline_start = time.time()
    _ewma_speed = [None]   # exponential moving average of progress/sec, in a list for closure mutability
    _last_update = [time.time()]
    _last_pct = [0.0]
    _ALPHA = 0.12          # EWMA smoothing factor (0.05=very smooth, 0.25=responsive)

    # Global pipeline weights: extraction=15%, VFX=60%, assembly=10%, music=7%, text=8%
    _STAGE_OFFSETS = {
        "extract":   (0.00, 0.15),
        "vfx":       (0.15, 0.75),
        "assemble":  (0.75, 0.85),
        "music":     (0.85, 0.92),
        "text":      (0.92, 1.00),
    }

    def _progress(stage: str, stage_pct: float, stage_key: str = "vfx", step_idx: int = 0, total_steps: int = 0):
        """Report progress with EWMA-smoothed ETA across the full pipeline (like HandBrake)."""
        lo, hi = _STAGE_OFFSETS.get(stage_key, (0.0, 1.0))
        global_pct = lo + stage_pct * (hi - lo)

        now = time.time()
        elapsed = now - pipeline_start
        delta_t = now - _last_update[0]
        delta_pct = global_pct - _last_pct[0]

        # Update EWMA speed (pct/sec)
        if delta_t > 0.5 and delta_pct > 0:
            instant_speed = delta_pct / delta_t
            if _ewma_speed[0] is None:
                _ewma_speed[0] = instant_speed
            else:
                _ewma_speed[0] = _ALPHA * instant_speed + (1 - _ALPHA) * _ewma_speed[0]
            _last_update[0] = now
            _last_pct[0] = global_pct

        # Compute ETA using EWMA speed
        if _ewma_speed[0] and _ewma_speed[0] > 0 and global_pct > 0.02:
            remaining_pct = 1.0 - global_pct
            eta_sec = remaining_pct / _ewma_speed[0]
            mins, secs = divmod(int(eta_sec), 60)
            hours, mins = divmod(mins, 60)
            if hours > 0:
                eta_str = f"ETA {hours}h {mins:02d}m"
            else:
                eta_str = f"ETA {mins:02d}:{secs:02d}"
        elif global_pct > 0.02 and elapsed > 0:
            # Fallback to simple ratio before EWMA warms up
            eta_sec = elapsed * (1.0 - global_pct) / global_pct
            mins, secs = divmod(int(eta_sec), 60)
            hours, mins = divmod(mins, 60)
            if hours > 0:
                eta_str = f"ETA ~{hours}h {mins:02d}m"
            else:
                eta_str = f"ETA ~{mins:02d}:{secs:02d}"
        else:
            eta_str = "Calculating ETA..."

        if total_steps > 1:
            full_msg = f"{stage} — {step_idx}/{total_steps} · {eta_str}"
        else:
            full_msg = f"{stage} · {eta_str}"

        if progress_callback:
            progress_callback(full_msg, global_pct)
        logger.info("[%s] %.0f%% | %s", stage, global_pct * 100, eta_str)

    if not selected_clips:
        raise ValueError("assemble_edit called with zero clips — nothing to assemble.")

    # ── STEP 1: Extract raw clips ──────────────────────────────────────────────
    _progress("📂 Extracting clips", 0.0, "extract")
    raw_paths = []
    n_clips = len(selected_clips)
    for i, sc in enumerate(selected_clips):
        raw_path = clips_dir / f"raw_{i:03d}.mp4"
        if sc.scene.clip_path and os.path.exists(sc.scene.clip_path):
            if not raw_path.exists():
                shutil.copy(sc.scene.clip_path, raw_path)
            extracted = str(raw_path)
        else:
            if not raw_path.exists():
                extract_clip(sc.scene, str(clips_dir))
            extracted = str(clips_dir / f"clip_{sc.scene.scene_id:04d}.mp4")
            if not os.path.exists(extracted):
                extracted = str(raw_path)
        raw_paths.append(extracted)
        _progress("📂 Extracting clips", (i + 1) / n_clips, "extract", step_idx=i + 1, total_steps=n_clips)

    # ── STEP 2: Apply ALL effects in ONE FFmpeg pass per clip ──────────────
    _progress("Applying effects", 0.0, "vfx")
    fx_paths = []
    
    target_w, target_h = getattr(edit_style, 'resolution', (1920, 1080))
    total_clips = len(selected_clips)
    
    for i, (sc, raw_path) in enumerate(zip(selected_clips, raw_paths)):
        out = str(fx_dir / f"fx_{i:03d}.mp4")

        apply_all_effects(
            input_path=raw_path,
            output_path=out,
            duration_sec=sc.target_duration_sec,
            speed=sc.speed,
            zoom_type=sc.zoom_type if sc.zoom_type in ("in", "out") else None,
            zoom_strength=sc.zoom_strength,
            lab_mean=getattr(sc, 'target_lab_mean', None),
            lab_std=getattr(sc, 'target_lab_std', None),
            mean_rgb=sc.target_mean_rgb or edit_style.mean_rgb,
            shadow_ab=getattr(sc, 'shadow_ab', None),
            mid_ab=getattr(sc, 'mid_ab', None),
            hi_ab=getattr(sc, 'hi_ab', None),
            l_histogram=getattr(sc, 'l_histogram', None),
            grain_intensity=getattr(sc, 'grain_intensity', 0.0),
            vignette_strength=getattr(sc, 'vignette_strength', 0.0),
            color_strength=0.9 if apply_grade else 0.0,
            ref_sat_mean=getattr(sc, 'sat_mean', 0.5),
            ref_sat_std=getattr(sc, 'sat_std', 0.2),
            shake_score=getattr(sc, 'shake_score', 0.0),
            halation_intensity=getattr(sc, 'halation_intensity', 0.0),
            reference_frame_path=getattr(sc, 'reference_frame_path', ''),
            target_w=target_w,
            target_h=target_h,
        )

        fx_paths.append(out)
        _progress("🎨 Applying effects", (i + 1) / total_clips, "vfx", step_idx=i + 1, total_steps=total_clips)

    # ── STEP 3: Concatenate (hard cuts, fades, flashes, flow blends) ────────
    _progress("✂️  Assembling edit", 0.0, "assemble")
    base_video = str(output_dir / "base_no_audio.mp4")

    def _create_trans_clip(prev_p: str, next_p: str, trans_type: str, out_p: str) -> bool:
        dur = 0.5 if trans_type == "flow_blend" else 0.5
        # Extract last 0.5s of prev and first 0.5s of next
        prev_end = str(fx_dir / f"tmp_prev_{i}.mp4")
        next_start = str(fx_dir / f"tmp_next_{i}.mp4")
        subprocess.run(["ffmpeg", "-y", "-sseof", f"-{dur}", "-i", prev_p, "-c", "copy", prev_end], capture_output=True)
        subprocess.run(["ffmpeg", "-y", "-t", str(dur), "-i", next_p, "-c", "copy", next_start], capture_output=True)
        
        if trans_type == "flow_blend":
            vf = f"[0:v][1:v]xfade=transition=fade:duration={dur}:offset=0[xf]; [xf]minterpolate=fps=24:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:scd=none[vout]"
        else:
            vf = f"[0:v][1:v]xfade=transition=fade:duration={dur}:offset=0[vout]"
            
        cmd = ["ffmpeg", "-y", "-i", prev_end, "-i", next_start, "-filter_complex", vf, "-map", "[vout]", "-c:v", "libx264", "-preset", "fast", out_p]
        res = subprocess.run(cmd, capture_output=True)
        return res.returncode == 0

    final_clip_paths = []
    flash_frame_path = str(fx_dir / "flash_frame.mp4")
    flash_created = False

    for i, (sc, fx_path) in enumerate(zip(selected_clips, fx_paths)):
        trans = getattr(sc, 'transition_type', 'hard_cut')
        
        if i > 0:
            if trans == 'flash':
                if not flash_created:
                    try:
                        cap = cv2.VideoCapture(fx_path)
                        fps_v = cap.get(cv2.CAP_PROP_FPS) or 24.0
                        cap.release()
                        flash_cmd = [
                            "ffmpeg", "-y", "-f", "lavfi",
                            "-i", f"color=white:size={target_w}x{target_h}:rate={fps_v:.2f}:duration=0.1",
                            "-c:v", "libx264", "-preset", "ultrafast", flash_frame_path,
                        ]
                        subprocess.run(flash_cmd, capture_output=True, timeout=30)
                        flash_created = os.path.exists(flash_frame_path)
                    except Exception as e:
                        logger.warning("Flash frame creation failed: %s", e)
                if flash_created:
                    final_clip_paths.append(flash_frame_path)
                    
            elif trans in ['fade', 'flow_blend']:
                trans_clip = str(fx_dir / f"trans_{i}.mp4")
                prev_path = final_clip_paths[-1]
                if _create_trans_clip(prev_path, fx_path, trans, trans_clip):
                    # Trim previous and next to accommodate the 0.5s transition
                    trim_prev = str(fx_dir / f"trim_prev_{i}.mp4")
                    trim_next = str(fx_dir / f"trim_next_{i}.mp4")
                    # Calculate duration of prev_path to trim the end
                    cap = cv2.VideoCapture(prev_path)
                    prev_dur = (cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)) if cap.isOpened() else 1.0
                    cap.release()
                    new_prev_dur = max(0.1, prev_dur - 0.5)
                    
                    subprocess.run(["ffmpeg", "-y", "-i", prev_path, "-t", str(new_prev_dur), "-c", "copy", trim_prev], capture_output=True)
                    subprocess.run(["ffmpeg", "-y", "-ss", "0.5", "-i", fx_path, "-c", "copy", trim_next], capture_output=True)
                    
                    final_clip_paths[-1] = trim_prev
                    final_clip_paths.append(trans_clip)
                    fx_path = trim_next

        final_clip_paths.append(fx_path)

    _ffmpeg_concat(final_clip_paths, base_video, resolution=(target_w, target_h))

    # ── STEP 4: Mix music ─────────────────────────────────────────────────────
    _progress("🎵 Mixing music", 0.0, "music")
    with_audio = str(output_dir / "base_with_audio.mp4")
    _mix_music(base_video, music_path, with_audio)

    # ── STEP 5: Text overlays & Letterboxing ──────────────────────────────────
    final_path = str(output_dir / output_name)
    if text_configs or (getattr(edit_style, 'letterbox_ratio', 0.0) or 0.0) > 0.0:
        _progress("📝 Rendering text & letterbox", 0.0, "text")
        apply_text_overlays(
            with_audio,
            final_path,
            text_configs or [],
            letterbox_ratio=getattr(edit_style, 'letterbox_ratio', 0.0),
            target_w=target_w,
            target_h=target_h,
        )
    else:
        shutil.copy(with_audio, final_path)

    _progress("✅ Done", 1.0, "text")
    logger.info("Final edit saved: %s", final_path)
    return final_path


def apply_refinements(
    base_video_path: str,         # assembled video WITHOUT text (base)
    text_configs: List[TextConfig],
    color_adjustments: Optional[Dict] = None,
    output_path: Optional[str] = None,
) -> str:
    """
    Fast re-render: apply text and minor color tweaks to the base video.

    This skips the expensive clip extraction + assembly pipeline.
    Typically takes 10-30 seconds for a 1-minute video.

    Args:
        base_video_path:  The base assembled video (no text).
        text_configs:     New text configuration.
        color_adjustments: e.g. {'brightness': 0.1, 'contrast': 0.05}
        output_path:      Output path (overwrites base_video_path if None).

    Returns:
        Path to the refined video.
    """
    if output_path is None:
        out_dir = os.path.dirname(base_video_path)
        output_path = os.path.join(out_dir, "refined_edit.mp4")

    current = base_video_path

    # Apply brightness/contrast tweaks if requested
    if color_adjustments:
        current = _apply_ffmpeg_color_tweaks(
            current, output_path + ".tmp.mp4", color_adjustments
        )

    # Apply text
    apply_text_overlays(current, output_path, text_configs)

    # Cleanup temp
    if current != base_video_path and os.path.exists(current):
        os.remove(current)

    return output_path


def _trim_clip(input_path: str, output_path: str, duration_sec: float) -> str:
    """Trim a clip to the specified duration using stream copy."""
    if not os.path.exists(input_path):
        return input_path

    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-t", str(duration_sec),
        "-c", "copy",
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, timeout=120)
    if result.returncode != 0 or not os.path.exists(output_path):
        shutil.copy(input_path, output_path)
    return output_path


def _apply_ffmpeg_color_tweaks(
    input_path: str,
    output_path: str,
    adjustments: Dict,
) -> str:
    """Apply brightness/contrast/saturation tweaks via FFmpeg eq filter."""
    brightness = adjustments.get("brightness", 0.0)  # -1 to 1
    contrast   = adjustments.get("contrast", 1.0)    # 0 to 2
    saturation = adjustments.get("saturation", 1.0)  # 0 to 3
    warmth     = adjustments.get("warmth", 0.0)       # approx via gamma_r/gamma_b

    filters = [
        f"eq=brightness={brightness:.3f}:contrast={contrast:.3f}:saturation={saturation:.3f}"
    ]

    if abs(warmth) > 0.01:
        # Approximate warmth via channel curves
        if warmth > 0:
            filters.append(f"curves=r='0/0 1/{min(1.0, 1+warmth*0.2):.3f}'")
        else:
            filters.append(f"curves=b='0/0 1/{min(1.0, 1+abs(warmth)*0.2):.3f}'")

    vf = ",".join(filters)
    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-vf", vf,
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "17",
        "-c:a", "copy",
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, timeout=300)
    if result.returncode != 0:
        shutil.copy(input_path, output_path)
    return output_path
