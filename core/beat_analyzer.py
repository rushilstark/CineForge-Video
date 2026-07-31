"""
beat_analyzer.py
────────────────
Analyzes music to extract beat positions, BPM, and section structure.
Used to align video cuts to music beats.
"""
from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class BeatGrid:
    """Beat positions and section structure for a music track."""
    beats: List[float]            # beat timestamps in seconds
    strong_beats: List[float]     # beats 1 and 3 (downbeats)
    bpm: float                    # average BPM
    duration_sec: float           # total audio duration
    sections: List[Tuple[float, float, str]]  # (start, end, label)
    # label is one of: 'intro', 'verse', 'chorus', 'bridge', 'outro'

    def beats_in_range(self, start: float, end: float) -> List[float]:
        """Return beats between start and end seconds."""
        return [b for b in self.beats if start <= b <= end]

    def nearest_beat(self, t: float) -> float:
        """Return the beat closest to time t."""
        if not self.beats:
            return t
        idx = int(np.argmin([abs(b - t) for b in self.beats]))
        return self.beats[idx]

    def snap_to_beat(self, timestamps: List[float], tolerance: float = 0.1) -> List[float]:
        """
        Snap each timestamp to the nearest beat if within tolerance.
        Used to align cut points to music.
        """
        result = []
        for t in timestamps:
            nearest = self.nearest_beat(t)
            if abs(nearest - t) <= tolerance:
                result.append(nearest)
            else:
                result.append(t)
        return result

    def section_label_at(self, t: float) -> str:
        """Return the section label ('intro','verse','chorus','outro') at time t."""
        for start, end, label in self.sections:
            if start <= t < end:
                return label
        return "verse"

    def energy_at_time(self, t: float) -> float:
        """
        Return a 0-1 energy score at time t based on music section.
        chorus=1.0, verse=0.4, intro=0.2, bridge=0.6, outro=0.2
        """
        label = self.section_label_at(t)
        return {"chorus": 1.0, "verse": 0.4, "intro": 0.2, "bridge": 0.6, "outro": 0.2}.get(label, 0.5)

    def to_dict(self) -> dict:
        return {
            "beats": self.beats,
            "strong_beats": self.strong_beats,
            "bpm": self.bpm,
            "duration_sec": self.duration_sec,
            "sections": [list(s) for s in self.sections],
        }

    @staticmethod
    def from_dict(d: dict) -> "BeatGrid":
        if isinstance(d, BeatGrid):
            return d
        return BeatGrid(
            beats=d.get("beats", []),
            strong_beats=d.get("strong_beats", []),
            bpm=float(d.get("bpm", 120.0)),
            duration_sec=float(d.get("duration_sec", 0.0)),
            sections=[tuple(s) for s in d.get("sections", [])],
        )



def extract_audio(
    video_path: str,
    output_path: Optional[str] = None,
) -> Optional[str]:
    """
    Extract audio from a video file as WAV using FFmpeg.

    Returns:
        Path to extracted WAV, or None if video has no audio.
    """
    if output_path is None:
        fd, output_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)

    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "22050",
        "-ac", "1",
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, timeout=300)
    if result.returncode != 0 or not os.path.exists(output_path):
        return None
    if os.path.getsize(output_path) < 1000:
        return None
    return output_path


def analyze_beats(
    audio_path: str,
    sr: int = 22050,
) -> BeatGrid:
    """
    Analyze a music file and return a BeatGrid.

    Works with WAV, MP3, AAC, or any format FFmpeg can decode.
    If audio_path is a video, audio is extracted automatically.

    Args:
        audio_path: Path to audio or video file.
        sr:         Sample rate to use for analysis.

    Returns:
        BeatGrid with beats, BPM, and sections.
    """
    import librosa

    # ── Load audio ─────────────────────────────────────
    wav_path = None
    created_temp = False
    try:
        y, sr = librosa.load(audio_path, sr=sr, mono=True)
        wav_path = audio_path
    except Exception:
        # May be a video file — extract audio first
        wav_path = extract_audio(audio_path)
        if wav_path is None:
            logger.error("No audio found in: %s", audio_path)
            return _empty_grid()
        try:
            y, sr = librosa.load(wav_path, sr=sr, mono=True)
            created_temp = True
        except Exception:
            if os.path.exists(wav_path):
                os.remove(wav_path)
            return _empty_grid()

    duration = float(len(y)) / sr

    # ── Beat tracking (librosa) ──────────────────────────────────
    tempo, beat_frames = librosa.beat.beat_track(
        y=y, sr=sr, units="frames", trim=False
    )
    beat_times = librosa.frames_to_time(beat_frames, sr=sr).tolist()
    # Fix: tempo may be a 0-d numpy array in librosa >= 0.10; atleast_1d handles all cases
    bpm = float(np.atleast_1d(tempo)[0])

    if created_temp and os.path.exists(wav_path):
        os.remove(wav_path)

    # ── Strong beats (downbeats) ───────────────────────
    # Approximate: every 2nd beat in 4/4 time (beat 1 and 3)
    strong_beats = beat_times[::2]

    # ── Section detection via RMS energy ──────────────
    sections = _detect_sections(y, sr, duration)

    logger.info(
        "Beat analysis: %.1f BPM, %d beats, %d sections, %.1fs",
        bpm, len(beat_times), len(sections), duration
    )

    return BeatGrid(
        beats=beat_times,
        strong_beats=strong_beats,
        bpm=bpm,
        duration_sec=duration,
        sections=sections,
    )


def _detect_sections(
    y: np.ndarray,
    sr: int,
    duration: float,
) -> List[Tuple[float, float, str]]:
    """
    Segment music into structural sections using Agglomerative clustering
    on the beat-synchronous MFCCs. This aligns cuts to actual song structure.
    """
    import librosa
    
    hop_length = 512
    # 1. Compute MFCCs for timbral features
    mfcc = librosa.feature.mfcc(y=y, sr=sr, hop_length=hop_length, n_mfcc=13)
    
    # 2. Get beat frames for synchronization
    _, beats = librosa.beat.beat_track(y=y, sr=sr, hop_length=hop_length)
    if len(beats) < 8:
        return [(0.0, duration, "verse")]
        
    # Sync MFCCs to beats (structural changes happen on beats)
    mfcc_sync = librosa.util.sync(mfcc, beats, aggregate=np.median)
    
    # 3. Agglomerative clustering into sections
    n_clusters = min(5, max(2, len(beats) // 16))
    try:
        bounds = librosa.segment.agglomerative(mfcc_sync, n_clusters)
        # Clip bounds to valid range — agglomerative may return index == len(beats)
        bounds = np.clip(bounds, 0, len(beats) - 1)
        bound_frames = beats[bounds]
        bound_times = librosa.frames_to_time(bound_frames, sr=sr, hop_length=hop_length)
        bound_times = np.concatenate(([0.0], bound_times, [duration]))
        bound_times = np.unique(bound_times)
    except Exception as e:
        logger.warning("Agglomerative clustering failed: %s", e)
        return [(0.0, duration, "verse")]
    
    # 4. Measure RMS energy to label segments
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop_length)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)
    med_energy = np.median(rms)
    
    sections = []
    total_segs = len(bound_times) - 1
    kept_idx = 0  # Track actual position in final sections list for intro/outro labeling
    for i in range(total_segs):
        t_start = bound_times[i]
        t_end = bound_times[i+1]
        if t_end - t_start < 0.5:
            continue
        
        mask = (times >= t_start) & (times < t_end)
        seg_rms = rms[mask] if mask.any() else np.array([med_energy])
        seg_energy = float(seg_rms.mean())

        # Label based on position and energy
        if kept_idx == 0 and seg_energy < med_energy * 1.1:
            label = "intro"
        elif i >= total_segs - 2 and seg_energy < med_energy * 1.1:
            label = "outro"
        elif seg_energy > med_energy * 1.3:
            label = "chorus"
        else:
            label = "verse"

        sections.append((float(t_start), float(t_end), label))
        kept_idx += 1
            
    return sections if sections else [(0.0, duration, "verse")]


def _empty_grid() -> BeatGrid:
    return BeatGrid(
        beats=[], strong_beats=[], bpm=120.0,
        duration_sec=0.0, sections=[]
    )


def beats_for_n_clips(
    beat_grid: BeatGrid,
    n_clips: int,
    offset_sec: float = 0.0,
) -> List[float]:
    """
    Return N evenly-spaced beat timestamps suitable for cut points.
    Used when the beat grid has more beats than needed clips.

    Args:
        beat_grid:  The analyzed beat grid.
        n_clips:    How many cut points are needed.
        offset_sec: Start offset in the track.

    Returns:
        List of n_clips beat timestamps.
    """
    available = [b for b in beat_grid.beats if b >= offset_sec]
    if not available:
        # Fallback: evenly spaced
        step = (beat_grid.duration_sec - offset_sec) / max(1, n_clips)
        return [offset_sec + i * step for i in range(n_clips)]

    if len(available) <= n_clips:
        return available

    # Pick n_clips beats evenly spread through the track
    indices = np.linspace(0, len(available) - 1, n_clips, dtype=int)
    return [available[i] for i in indices]
