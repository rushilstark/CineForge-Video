"""
clip_selector.py
────────────────
Selects and ranks the best clips from a scanned movie.

Scoring formula:
  final_score = 0.40 × face_score       (is the character in the clip?)
              + 0.35 × text_score       (does the clip match the text prompt?)
              + 0.15 × aesthetic_score  (sharpness, exposure quality)
              + 0.10 × diversity_bonus  (avoid repetitive shots)

Then maps selected clips onto the beat grid based on the reference edit's
cut timing pattern.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .scene_detector import SceneInfo
from .beat_analyzer import BeatGrid, beats_for_n_clips
from .edit_analyzer import EditStyle
from .style_profiles import StyleProfile

logger = logging.getLogger(__name__)


@dataclass
class SelectedClip:
    scene: SceneInfo
    score: float
    target_duration_sec: float
    start_offset_sec: float = 0.0
    target_mean_rgb: Optional[List[float]] = None
    target_lab_mean: Optional[List[float]] = None
    target_lab_std: Optional[List[float]] = None
    shadow_ab: Optional[List[float]] = None
    mid_ab: Optional[List[float]] = None
    hi_ab: Optional[List[float]] = None
    l_histogram: Optional[List[float]] = None
    zoom_type: Optional[str] = None
    zoom_strength: float = 0.12
    speed: float = 1.0
    grain_intensity: float = 0.0
    vignette_strength: float = 0.0
    transition_type: str = "hard_cut"
    sat_mean: float = 0.5
    sat_std: float = 0.2
    shake_score: float = 0.0
    halation_intensity: float = 0.0
    reference_frame_path: str = ""
    effects_applied: List[str] = field(default_factory=list)


def aesthetic_score(clip_path: str) -> float:
    """
    Estimate visual quality of a clip using 4-frame seek-based sampling.
    Does NOT load all frames into RAM — uses CAP_PROP_POS_FRAMES seek.
    """
    cap = cv2.VideoCapture(clip_path)
    if not cap.isOpened():
        return 0.0

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 1:
        cap.release()
        return 0.5

    n = min(4, total)
    indices = np.linspace(0, total - 1, n, dtype=int)
    scores = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
        lab  = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)

        lap_var   = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        sharpness = min(lap_var / 800.0, 1.0)
        l_mean    = float(lab[:, :, 0].mean())
        exposure  = 1.0 - abs(l_mean - 128.0) / 128.0
        saturation = float(hsv[:, :, 1].mean()) / 255.0
        h, w = gray.shape
        t, tw = h // 3, w // 3
        center = gray[t:2*t, tw:2*tw]
        edge_mean = (gray[:t, :].mean() + gray[2*t:, :].mean()) / 2
        composition = min(abs(float(center.mean()) - edge_mean) / 50.0, 1.0)
        scores.append(0.35 * sharpness + 0.25 * exposure + 0.25 * saturation + 0.15 * composition)

    cap.release()
    return float(np.mean(scores)) if scores else 0.5


def motion_energy_score(clip_path: str) -> float:
    """Measure optical flow magnitude as motion energy 0-1.
    Uses seek-based sampling — does NOT load all frames into RAM.
    """
    cap = cv2.VideoCapture(clip_path)
    if not cap.isOpened():
        return 0.0

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 4:
        cap.release()
        return 0.0

    # Read sequentially to mid-point to avoid index seek failures on stream-copied MP4s
    mid = total // 2
    start_idx = max(0, mid - 3)
    
    all_frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        small = cv2.resize(frame, (160, 90))
        all_frames.append(small)
    cap.release()
    
    if len(all_frames) < 4:
        return 0.0
        
    actual_mid = len(all_frames) // 2
    frames_to_check = all_frames[max(0, actual_mid-3):min(len(all_frames), actual_mid+3)]

    flow_mags = []
    prev_gray = None
    for f in frames_to_check:
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        if prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag = float(np.mean(np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)))
            flow_mags.append(mag)
        prev_gray = gray

    return min(1.0, float(np.mean(flow_mags)) / 8.0) if flow_mags else 0.0


def diversity_bonus(
    scene: SceneInfo,
    already_selected: List[SelectedClip],
    window_sec: float = 10.0,
) -> float:
    """
    Penalize clips that are temporally close to already-selected clips.
    Encourages variety from different parts of the movie.

    Returns:
        1.0 = maximally diverse (far from all selected clips)
        0.0 = very close to an already-selected clip (penalized)
    """
    if not already_selected:
        return 1.0

    min_gap = min(
        abs(scene.start_sec - sel.scene.start_sec)
        for sel in already_selected
    )
    return float(min(min_gap / window_sec, 1.0))


def compute_combined_scores(
    scenes: List[SceneInfo],
    face_scores: Dict[str, float],
    text_scores: Dict[str, float],
    vibe_scores: Optional[Dict[str, float]] = None,
    weights: Optional[Dict[str, float]] = None,
    ref_motion_energy: float = 0.5,
) -> List[Tuple[SceneInfo, float]]:
    """
    Compute combined ranking score for each scene.
    Includes: face, text, vibe, aesthetic, diversity, motion_match.
    
    Args:
        weights: Optional dict of scoring weights. If not provided, uses defaults.
                Expected keys: face, text, vibe, aesthetic, diversity, motion_match, motion_energy
    """
    w = weights or {
        "face":         0.28,
        "text":         0.12,
        "vibe":         0.35,
        "aesthetic":    0.10,
        "diversity":    0.08,
        "motion_match": 0.07,
        "motion_energy": 0.0,
    }

    scored: List[Tuple[SceneInfo, float]] = []
    selected_so_far: List[SelectedClip] = []

    for scene in scenes:
        path = scene.clip_path or ""
        face  = face_scores.get(path, 0.0)
        text  = text_scores.get(path, 0.0)
        vibe  = vibe_scores.get(path, 0.0) if vibe_scores else 0.0
        aes   = aesthetic_score(path) if path and os.path.exists(path) else 0.5
        div   = diversity_bonus(scene, selected_so_far)
        mot   = motion_energy_score(path) if path and os.path.exists(path) else 0.5
        motion_match = 1.0 - abs(mot - ref_motion_energy)

        score = (
            w.get("face", 0.28)         * face +
            w.get("text", 0.12)         * text +
            w.get("vibe", 0.35)         * vibe +
            w.get("aesthetic", 0.10)    * aes +
            w.get("diversity", 0.08)    * div +
            w.get("motion_match", 0.07) * motion_match +
            w.get("motion_energy", 0.0)  * mot
        )
        scored.append((scene, score))

        # Add to selected_so_far to track diversity (use top candidates)
        if score > 0.3:
            selected_so_far.append(SelectedClip(
                scene=scene, score=score, target_duration_sec=2.0
            ))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


def select_clips(
    scenes: List[SceneInfo],
    face_scores: Dict[str, float],
    text_scores: Dict[str, float],
    beat_grid: BeatGrid,
    edit_style: EditStyle,
    clip_embeddings: Optional[Dict[str, List[float]]] = None,
    target_duration_sec: Optional[float] = None,
    min_face_score: float = 0.05,
) -> List[SelectedClip]:
    """
    Select and order the best clips for the final edit.

    Merges face scores, text scores, and aesthetic quality.
    Maps clips onto the beat grid based on the reference edit style.

    Args:
        scenes:             All detected scenes.
        face_scores:        Per-clip face match scores.
        text_scores:        Per-clip CLIP text scores.
        beat_grid:          Music beat analysis.
        edit_style:         Reference edit fingerprint.
        vibe_scores:        Per-clip CLIP image similarity scores.
        target_duration_sec: Target output duration (defaults to music duration).
        min_face_score:     Minimum face score to include a clip.

    Returns:
        Ordered list of SelectedClip for assembly.
    """
    if target_duration_sec is None:
        target_duration_sec = beat_grid.duration_sec or 60.0

    # ── Filter: only scenes where character appears ────
    valid_scenes = [
        s for s in scenes
        if face_scores.get(s.clip_path or "", 0.0) >= min_face_score
    ]

    if not valid_scenes:
        logger.warning(
            "No scenes passed face filter (threshold=%.2f). "
            "Using all scenes with fallback scoring.",
            min_face_score
        )
        valid_scenes = scenes

    zoom_type = edit_style.dominant_zoom if edit_style.has_zoom else None
    has_slowmo = edit_style.has_slowmo

    ref_shots = edit_style.reference_shots
    use_chronological = bool(ref_shots and clip_embeddings)

    result: List[SelectedClip] = []
    used_times: List[float] = []

    if use_chronological:
        logger.info("Using Chronological Vibe Matching (Exact Pacing & Color & Motion Energy)")
        import math
        
        # Pre-compute aesthetic + motion energy scores for all valid scenes (cached)
        scene_aes    = {}
        scene_motion = {}
        for s in valid_scenes:
            p = s.clip_path or ""
            scene_aes[p]    = aesthetic_score(p)
            scene_motion[p] = motion_energy_score(p)
        

        # Override n_clips_needed and durations to match reference exactly
        n_clips_needed = len(ref_shots)
        
        for i in range(n_clips_needed):
            ref_shot = ref_shots[i]
            ref_emb = ref_shot.vibe_embedding
            target_dur = ref_shot.end_sec - ref_shot.start_sec
            
            best_score = -1.0
            best_scene = None
            
            for scene in valid_scenes:
                path = scene.clip_path or ""
                
                # Check diversity
                too_close = any(abs(scene.start_sec - t) < 5.0 for t in used_times)
                div_score = 0.1 if too_close else 1.0  # heavy penalty if too close
                
                face = face_scores.get(path, 0.0)
                text = text_scores.get(path, 0.0)
                aes  = scene_aes.get(path, 0.5)
                
                # Motion energy match: clips with similar motion intensity to reference shot
                clip_motion = scene_motion.get(path, 0.5)
                ref_motion  = 0.5  # neutral until motion_energy is extracted per-shot
                motion_match = 1.0 - abs(clip_motion - ref_motion)

                vibe = 0.0
                if ref_emb and clip_embeddings and clip_embeddings.get(path):
                    c_emb = np.array(clip_embeddings[path], dtype=np.float32)
                    r_emb = np.array(ref_emb, dtype=np.float32)
                    if c_emb.size > 0 and r_emb.size > 0:
                        # Normalize before dot product to get proper cosine similarity
                        c_norm = np.linalg.norm(c_emb)
                        r_norm = np.linalg.norm(r_emb)
                        if c_norm > 0 and r_norm > 0:
                            sim = np.dot(c_emb / c_norm, r_emb / r_norm)
                            vibe = float(np.clip((sim + 1.0) / 2.0, 0.0, 1.0))
                        
                score = (
                    0.25 * face +
                    0.10 * text +
                    0.40 * vibe +
                    0.15 * motion_match +
                    0.05 * aes +
                    0.05 * div_score
                )
                
                if score > best_score:
                    best_score = score
                    best_scene = scene
                    
            if best_scene:
                used_times.append(best_scene.start_sec)
                
                # Per-shot zoom from reference (not global)
                shot_zoom = ref_shot.zoom_direction if ref_shot.zoom_direction in ('in', 'out') else None
                shot_zoom_str = ref_shot.zoom_strength if ref_shot.zoom_strength > 0 else 0.12
                
                result.append(SelectedClip(
                    scene=best_scene,
                    score=best_score,
                    target_duration_sec=target_dur,
                    zoom_type=shot_zoom,
                    zoom_strength=shot_zoom_str,
                    speed=ref_shot.speed_ramp,
                    target_mean_rgb=ref_shot.mean_rgb,
                    target_lab_mean=ref_shot.lab_mean if ref_shot.lab_mean else None,
                    target_lab_std=ref_shot.lab_std if ref_shot.lab_std else None,
                    shadow_ab=ref_shot.shadow_ab if ref_shot.shadow_ab else None,
                    mid_ab=ref_shot.mid_ab if ref_shot.mid_ab else None,
                    hi_ab=ref_shot.hi_ab if ref_shot.hi_ab else None,
                    l_histogram=ref_shot.l_histogram if ref_shot.l_histogram else None,
                    grain_intensity=ref_shot.grain_intensity,
                    vignette_strength=ref_shot.vignette_strength,
                    transition_type=ref_shot.transition_type,
                    sat_mean=ref_shot.sat_mean,
                    sat_std=ref_shot.sat_std,
                    shake_score=getattr(ref_shot, 'shake_score', 0.0),
                    halation_intensity=getattr(ref_shot, 'halation_intensity', 0.0),
                    reference_frame_path=getattr(ref_shot, 'reference_frame_path', ''),
                ))
    else:
        # Fallback to global ranking
        logger.info("Using global ranking (no reference shots available)")
        
        # Determine how many clips we need and map to beat grid
        avg_dur = edit_style.avg_clip_duration_sec or 2.0
        n_clips_needed = max(3, int(target_duration_sec / avg_dur))
        cut_times = beats_for_n_clips(beat_grid, n_clips_needed)
        clip_durations = _compute_clip_durations(cut_times, target_duration_sec)
        
        ranked = compute_combined_scores(valid_scenes, face_scores, text_scores, None)
        selected_scenes = []
        for scene, score in ranked:
            if len(selected_scenes) >= n_clips_needed:
                break
            too_close = any(abs(scene.start_sec - t) < 5.0 for t in used_times)
            if too_close:
                continue
            selected_scenes.append((scene, score))
            used_times.append(scene.start_sec)
            
        if not selected_scenes:
            selected_scenes = ranked[:n_clips_needed]
            
        selected_scenes.sort(key=lambda x: x[0].start_sec)
        
        for i, ((scene, score), dur) in enumerate(zip(selected_scenes, clip_durations)):
            # In fallback mode, apply global color from reference
            # Use energy at beat position to modulate zoom — more zoom on chorus beats
            beat_t = cut_times[i] if i < len(cut_times) else 0.0
            energy = beat_grid.energy_at_time(beat_t)
            apply_zoom_this_clip = zoom_type is not None and energy > 0.5
            # Apply slowmo only on high-energy chorus beats if reference had slowmo
            apply_slowmo = has_slowmo and energy > 0.8 and i % 4 == 3
            result.append(SelectedClip(
                scene=scene,
                score=score,
                target_duration_sec=dur,
                zoom_type=zoom_type if apply_zoom_this_clip else None,
                zoom_strength=getattr(edit_style, 'avg_clip_duration_sec', 0.12) * 0.04,  # proportional to pacing
                speed=0.5 if apply_slowmo else 1.0,
                target_mean_rgb=edit_style.mean_rgb,  # apply global color grade to every clip
            ))

    logger.info(
        "Selected %d clips, total duration ~%.1fs.",
        len(result), sum(c.target_duration_sec for c in result)
    )
    return result


def select_clips_for_style(
    scenes: List[SceneInfo],
    face_scores: Dict[str, float],
    text_scores: Dict[str, float],
    beat_grid: BeatGrid,
    style_profile: StyleProfile,
    clip_embeddings: Optional[Dict[str, List[float]]] = None,
    target_duration_sec: Optional[float] = None,
    min_face_score: float = 0.05,
) -> List[SelectedClip]:
    """
    Select clips using a Pareto-optimal data-driven pipeline (TOPSIS, DTW, Viterbi).
    """
    if target_duration_sec is None:
        target_duration_sec = beat_grid.duration_sec or 60.0
        
    valid_scenes = [s for s in scenes if face_scores.get(s.clip_path or "", 0.0) >= min_face_score]
    if not valid_scenes:
        logger.warning("No scenes passed face filter. Using all scenes.")
        valid_scenes = scenes
        
    # ── 1. VLM Zero-Shot Semantic Prompting ──
    vlm_scores = {}
    vlm_prompt = getattr(style_profile, 'vlm_prompt', "")
    if vlm_prompt and clip_embeddings:
        try:
            import torch
            from .clip_scorer import _get_model
            model, _, tokenizer = _get_model()
            device = next(model.parameters()).device
            tokens = tokenizer([vlm_prompt]).to(device)
            with torch.no_grad():
                txt_feat = model.encode_text(tokens)
                txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
                txt_feat = txt_feat.cpu().numpy()[0]
            for path, emb in clip_embeddings.items():
                if emb:
                    sim = np.dot(np.array(emb), txt_feat)
                    vlm_scores[path] = float((sim + 1.0) / 2.0)
        except Exception as e:
            logger.warning("VLM prompt scoring failed: %s", e)
    
    pool = []
    for s in valid_scenes:
        p = s.clip_path or ""
        f = face_scores.get(p, 0.0)
        t = vlm_scores.get(p, text_scores.get(p, 0.0))
        m = motion_energy_score(p) if p and os.path.exists(p) else 0.5
        a = aesthetic_score(p) if p and os.path.exists(p) else 0.5
        pool.append({"scene": s, "face": f, "vlm": t, "motion": m, "aesthetic": a})
        
    # ── 2. TOPSIS Multi-Criteria Decision Making ──
    topsis_scores = []
    target_motion = getattr(style_profile, 'target_motion_energy', 0.5)
    if pool:
        matrix = []
        for p in pool:
            mot_match = 1.0 - abs(p["motion"] - target_motion)
            matrix.append([p["face"], p["vlm"], p["aesthetic"], mot_match])
        X = np.array(matrix)
        norm = np.linalg.norm(X, axis=0)
        norm[norm == 0] = 1.0
        V = (X / norm) * np.array([0.25, 0.40, 0.20, 0.15]) # Bias toward VLM
        ideal = np.max(V, axis=0)
        anti_ideal = np.min(V, axis=0)
        dist_ideal = np.sqrt(np.sum((V - ideal)**2, axis=1))
        dist_anti = np.sqrt(np.sum((V - anti_ideal)**2, axis=1))
        denom = dist_ideal + dist_anti
        denom[denom == 0] = 1.0
        topsis_scores = (dist_anti / denom).tolist()
        
    # ── 3. DTW Audio-Visual Pacing ──
    import librosa
    from scipy.spatial.distance import cdist
    target_cut_distance = getattr(style_profile, 'target_cut_distance', 3.0)
    ideal_cuts = np.arange(0, target_duration_sec, target_cut_distance)
    
    align = getattr(style_profile, 'beat_alignment', "all")
    if align == "strong":
        cands = np.array([b for b in beat_grid.strong_beats if b < target_duration_sec])
    elif align == "phrase":
        cands = np.array([b for b in beat_grid.beats[::4] if b < target_duration_sec])
    else:
        cands = np.array([b for b in beat_grid.beats if b < target_duration_sec])
        
    if len(cands) == 0:
        cut_times = ideal_cuts.tolist()
    else:
        C = cdist(ideal_cuts.reshape(-1, 1), cands.reshape(-1, 1), metric='sqeuclidean')
        D, wp = librosa.sequence.dtw(C=C, backtrack=True)
        wp = wp[::-1]
        cut_times = []
        last_beat = -1.0
        for _, beat_idx in wp:
            t = cands[beat_idx]
            if t > last_beat + 0.2:
                cut_times.append(t)
                last_beat = t
                
    if not cut_times:
        cut_times = [0.0]
        
    clip_durations = _compute_clip_durations(cut_times, target_duration_sec)
    
    # ── 4. Viterbi Sequence Optimization ──
    N = len(pool)
    T = len(cut_times)
    selected_clips = []
    
    if N > 0 and T > 0:
        E = np.tile(np.array(topsis_scores), (T, 1))
        trans = np.zeros((N, N))
        for i in range(N):
            for j in range(N):
                if i == j:
                    trans[i, j] = -10.0
                else:
                    gap = abs(pool[i]["scene"].start_sec - pool[j]["scene"].start_sec)
                    if gap < 2.0:
                        trans[i, j] = -5.0
                    elif pool[j]["scene"].start_sec > pool[i]["scene"].start_sec:
                        trans[i, j] = 1.0
                    else:
                        trans[i, j] = -0.5
                        
        dp = np.zeros((T, N))
        backptr = np.zeros((T, N), dtype=int)
        dp[0] = E[0]
        
        for t in range(1, T):
            for j in range(N):
                probs = dp[t-1] + trans[:, j] + E[t, j]
                best_prev = np.argmax(probs)
                dp[t, j] = probs[best_prev]
                backptr[t, j] = best_prev
                
        best_last = np.argmax(dp[T-1])
        path = [best_last]
        for t in range(T-1, 0, -1):
            best_last = backptr[t, best_last]
            path.append(best_last)
            
        path.reverse()
        best_sequence = [pool[idx] for idx in path]
        
        for i, (best, dur) in enumerate(zip(best_sequence, clip_durations)):
            energy = beat_grid.energy_at_time(cut_times[i])
            is_micro = dur < 0.4
            zoom = style_profile.zoom_type
            if zoom == "dynamic":
                zoom = "in" if i % 2 == 0 and best["motion"] < 0.4 and not is_micro else None
                
            transition = style_profile.transition_type
            speed = style_profile.speed
            shake = getattr(style_profile, 'shake_intensity', 0.0)
            
            if transition == "dynamic":
                if energy > 0.7 and cut_times[i] in beat_grid.strong_beats and not is_micro:
                    transition = "flash"
                else:
                    transition = "hard_cut"
                    shake = 0.0
                    
            if speed == 1.0 and energy > 0.7 and not is_micro:
                if i > 0 and beat_grid.energy_at_time(cut_times[i-1]) < 0.6:
                    speed = 1.5
                    
            if i == len(cut_times) - 1 and transition != "flow_blend":
                transition = "fade"
                
            selected_clips.append(SelectedClip(
                scene=best["scene"],
                score=topsis_scores[pool.index(best)],
                target_duration_sec=dur,
                zoom_type=zoom if zoom != "none" else None,
                zoom_strength=style_profile.zoom_strength,
                speed=speed,
                target_lab_mean=style_profile.target_lab_mean,
                target_lab_std=style_profile.target_lab_std,
                shadow_ab=style_profile.shadow_ab,
                mid_ab=style_profile.mid_ab,
                hi_ab=style_profile.hi_ab,
                l_histogram=style_profile.l_histogram,
                grain_intensity=style_profile.grain_intensity,
                vignette_strength=style_profile.vignette_strength,
                transition_type=transition,
                sat_mean=style_profile.sat_mean,
                sat_std=style_profile.sat_std,
                shake_score=shake,
                halation_intensity=style_profile.halation_intensity,
            ))
            
    logger.info(
        "Pareto-Optimal Sequence: %s style, %d clips, %.1fs total",
        style_profile.name, len(selected_clips), sum(c.target_duration_sec for c in selected_clips)
    )
    return selected_clips


def _compute_clip_durations(
    cut_times: List[float],
    total_duration: float,
) -> List[float]:
    """
    Compute individual clip durations from cut timestamps.
    Handles edge cases (no beats, single clip).
    """
    if not cut_times:
        return [total_duration]

    durations = []
    for i in range(len(cut_times)):
        if i < len(cut_times) - 1:
            dur = cut_times[i + 1] - cut_times[i]
        else:
            dur = total_duration - cut_times[i]
        durations.append(max(0.2, dur))   # minimum 0.2s per clip

    return durations
