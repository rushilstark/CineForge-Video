"""
CineForge — AI Video Editor
════════════════════════════
Upload a movie + character photo + reference edit + text prompt.
Get a finished edit, synced to music, with the same style as the reference.

Usage:
    python app.py
    → opens at http://127.0.0.1:7860
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("cineforge")

# ── Project imports ────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from core.scene_detector import detect_scenes, extract_clip, SceneInfo
from core.face_matcher   import batch_score_clips as face_score_clips
from core.clip_scorer    import batch_score_clips as text_score_clips
from core.beat_analyzer  import analyze_beats, extract_audio
from core.edit_analyzer  import analyze_reference, EditStyle, assess_source_quality, QualityReport
from core.clip_selector  import select_clips, compute_combined_scores, SelectedClip
from core.orchestrator import orchestrate_edit
from core.effects        import TextConfig, apply_text_overlays, apply_color_grade
from core.editor         import assemble_edit, apply_refinements
from core.instruction_parser import parse_instructions
from core.style_profiles import get_all_styles, get_style_by_name, StyleProfile

import gradio as gr
import hashlib

# Configure logging to write to file for the UI
file_handler = logging.FileHandler("cineforge.log")
file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s: %(message)s", "%H:%M:%S"))
logging.getLogger().addHandler(file_handler)
logging.getLogger().setLevel(logging.INFO)

# ── Constants ──────────────────────────────────────────────────────────────────
WORK_DIR = Path("cineforge_work")
WORK_DIR.mkdir(exist_ok=True)

# ── CSS ────────────────────────────────────────────────────────────────────────
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

* { box-sizing: border-box; margin: 0; padding: 0; }

:root {
    --bg: #0a0a0f;
    --surface: #12121a;
    --surface2: #1a1a26;
    --border: #2a2a3a;
    --accent: #7c3aed;
    --accent2: #06b6d4;
    --text: #e2e2f0;
    --text-muted: #8888aa;
    --success: #10b981;
    --warning: #f59e0b;
    --danger: #ef4444;
}

body, .gradio-container {
    background: var(--bg) !important;
    font-family: 'Inter', sans-serif !important;
    color: var(--text) !important;
}

.gradio-container { max-width: 1200px !important; margin: 0 auto; padding: 24px; }

/* ── Header ── */
.cf-header {
    text-align: center;
    padding: 48px 24px 36px;
    background: linear-gradient(135deg, #0a0a0f 0%, #12071e 50%, #07101e 100%);
    border-radius: 20px;
    border: 1px solid var(--border);
    margin-bottom: 32px;
    position: relative;
    overflow: hidden;
}
.cf-header::before {
    content: '';
    position: absolute;
    inset: 0;
    background: radial-gradient(ellipse at 30% 50%, rgba(124,58,237,0.15) 0%, transparent 60%),
                radial-gradient(ellipse at 70% 50%, rgba(6,182,212,0.10) 0%, transparent 60%);
    pointer-events: none;
}
.cf-header h1 {
    font-size: 3.2rem;
    font-weight: 700;
    background: linear-gradient(135deg, #c084fc, #7c3aed, #06b6d4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -1px;
    margin-bottom: 10px;
}
.cf-header p {
    color: var(--text-muted);
    font-size: 1.05rem;
    font-weight: 400;
    max-width: 560px;
    margin: 0 auto;
    line-height: 1.6;
}

/* ── Stage pill labels ── */
.stage-label {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--accent);
    background: rgba(124,58,237,0.1);
    border: 1px solid rgba(124,58,237,0.3);
    border-radius: 100px;
    padding: 4px 14px;
    margin-bottom: 12px;
}

/* ── Cards ── */
.cf-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 28px;
    margin-bottom: 20px;
    transition: border-color 0.2s;
}

/* ── Buttons ── */
.btn-primary {
    background: linear-gradient(135deg, #7c3aed, #6d28d9) !important;
    border: none !important;
    color: white !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    border-radius: 12px !important;
    padding: 14px 32px !important;
    cursor: pointer !important;
    transition: all 0.2s !important;
    box-shadow: 0 4px 24px rgba(124,58,237,0.35) !important;
}
.btn-primary:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 32px rgba(124,58,237,0.5) !important;
}
.btn-secondary {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    font-weight: 500 !important;
    border-radius: 10px !important;
    transition: all 0.2s !important;
}
.btn-secondary:hover {
    border-color: var(--accent) !important;
    color: var(--accent) !important;
}

/* ── Status badge ── */
.status-ok { color: var(--success); }
.status-err { color: var(--danger); }
.status-info { color: var(--accent2); }

/* ── Refine box ── */
.refine-box {
    background: var(--surface2);
    border: 1px solid rgba(124,58,237,0.3);
    border-radius: 14px;
    padding: 24px;
    margin-top: 20px;
}
.refine-box h3 {
    color: var(--accent2);
    font-size: 0.95rem;
    font-weight: 600;
    margin-bottom: 10px;
}
"""

HEADER_HTML = """
<div class="cf-header">
  <h1>🎬 CineForge</h1>
  <p>Upload a movie and music. Optionally add a reference edit for style replication.<br>
     Describe what you want — and get a finished edit.</p>
</div>
"""

HINTS_HTML = """
<div class="hint-grid" style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:10px;">
  <div class="hint-item" style="background:#1a1a26;border:1px solid #2a2a3a;border-radius:10px;padding:12px;font-size:0.8rem;color:#8888aa;font-style:italic;">💬 "make a cute edit of the heroine"</div>
  <div class="hint-item" style="background:#1a1a26;border:1px solid #2a2a3a;border-radius:10px;padding:12px;font-size:0.8rem;color:#8888aa;font-style:italic;">⚡ "action edit with fast cuts and dynamic effects"</div>
</div>
"""

def _progress_html(stage: str, pct: float) -> str:
    bar_pct = int(pct * 100)
    return f"""
<div style="background:#1a1a26;border:1px solid #2a2a3a;border-radius:12px;padding:20px;margin:16px 0;">
  <div style="font-size:0.85rem;color:#8888aa;font-weight:500">{stage}</div>
  <div style="height:6px;background:#2a2a3a;border-radius:100px;overflow:hidden;margin:10px 0 6px;">
    <div style="height:100%;width:{bar_pct}%;background:linear-gradient(90deg, #7c3aed, #06b6d4);border-radius:100px;transition:width 0.4s;"></div>
  </div>
  <div style="font-size:0.75rem;color:#8888aa;text-align:right">{bar_pct}%</div>
</div>
"""

# ── Phase 1: Analyze & Score ───────────────────────────────────────────────────

def phase_1_analyze(
    movie_path: str,
    reference_path: Optional[str],
    char_photo_path: str,
    prompt: str,
    music_source: str,
    custom_music_path: Optional[str],
    gr_progress: gr.Progress,
) -> tuple:
    """Runs all ML analysis, scene detection, and returns top candidates."""
    
    movie_name = os.path.basename(movie_path)
    movie_size = os.stat(movie_path).st_size
    movie_hash = hashlib.md5(f"{movie_name}:{movie_size}".encode()).hexdigest()[:8]
    session_id = f"session_{movie_hash}"
    work = WORK_DIR / session_id
    work.mkdir(parents=True, exist_ok=True)
    clips_dir = work / "clips"
    clips_dir.mkdir(exist_ok=True)
    
    cache_file = work / "scores_cache.json"

    def _upd(stage: str, pct: float):
        gr_progress(pct, desc=stage)
        logger.info(f"Progress: {stage} ({int(pct*100)}%)")

    try:
        # Determine if we're using reference or style path
        use_reference = reference_path and os.path.exists(reference_path)
        
        # Load cache if exists
        cached_data = {}
        if cache_file.exists():
            with open(cache_file, "r") as f:
                cached_data = json.load(f)
                logger.info("Loaded previous AI scores from cache!")

        # 1. Scene detection
        _upd("Detecting scenes", 0.05)
        scenes = detect_scenes(movie_path, threshold=27.0, downscale=2)
        if not scenes:
            return None, [], [], [], "<span class='status-err'>❌ No scenes detected in movie.</span>"

        # Always extract clips with muted audio to prevent native noise from bleeding into the music
        mute_audio = True
        _upd("Extracting clips for scoring", 0.15)
        for sc in scenes:
            sc.clip_path = extract_clip(sc, str(clips_dir), mute_audio=mute_audio) or ""

        clip_paths = [sc.clip_path for sc in scenes if sc.clip_path and os.path.exists(sc.clip_path)]

        # 2. Face scoring
        _upd("Scoring character presence", 0.30)
        if "face_scores" in cached_data:
            face_scores = cached_data["face_scores"]
        else:
            if char_photo_path and os.path.exists(char_photo_path):
                face_scores = face_score_clips(clip_paths, char_photo_path)
            else:
                face_scores = {p: 0.5 for p in clip_paths}

        # 3. Music analysis
        _upd("Analyzing music", 0.40)
        if music_source == "Upload my own MP3" and custom_music_path:
            music_path = custom_music_path
        elif use_reference:
            extracted_audio = str(work / "ref_audio.wav")
            music_path = extract_audio(reference_path, extracted_audio) or reference_path
        else:
            # No reference, no custom music - need to handle this case
            if not custom_music_path:
                return None, [], [], [], "<span class='status-err'>❌ You MUST upload an MP3 file if you are not using a Reference Edit.</span>"
            music_path = custom_music_path
            
        beat_grid = analyze_beats(music_path)

        # 4. Reference analysis (if provided) or skip for style path
        edit_style = None
        quality_report = None
        
        if use_reference:
            _upd("Analyzing reference edit", 0.45)
            edit_style = analyze_reference(reference_path)
        else:
            # Create a default EditStyle for style path
            edit_style = EditStyle()
            edit_style.total_duration_sec = beat_grid.duration_sec or 60.0

        # 5. CLIP text & vibe scoring
        _upd("Scoring clips vs prompt & vibe (CLIP)", 0.60)
        prompt_key = prompt or "beautiful cinematic shot"
        
        if "text_scores" in cached_data and "clip_embeddings" in cached_data and cached_data.get("prompt") == prompt_key:
            text_scores = cached_data["text_scores"]
            clip_embeddings = cached_data["clip_embeddings"]
            logger.info("Using cached CLIP text and clip embeddings.")
        else:
            text_scores, clip_embeddings = text_score_clips(clip_paths, prompt_key, n_keyframes=3)
            # Save to cache
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            with open(cache_file, "w") as f:
                json.dump({"prompt": prompt_key, "face_scores": face_scores, "text_scores": text_scores, "clip_embeddings": clip_embeddings}, f)
                logger.info("Saved AI scores to cache!")

        # 6. Quality assessment for reference path
        if use_reference:
            _upd("Assessing source quality", 0.70)
            quality_report = assess_source_quality(
                scenes, face_scores, text_scores, edit_style, clip_embeddings
            )
        
        # 7. Get top candidates (Phase 1 stops here)
        _upd("Ranking candidates", 0.90)
        min_face = 0.05 if (char_photo_path and os.path.exists(char_photo_path)) else 0.0
        valid_scenes = [s for s in scenes if face_scores.get(s.clip_path or "", 0.0) >= min_face]
        if not valid_scenes: valid_scenes = scenes
            
        ranked = compute_combined_scores(valid_scenes, face_scores, text_scores, None)
        top_candidates = ranked[:20]  # Take top 20 candidates
        
        # Format candidates for UI
        candidate_thumbs = []
        candidate_choices = []
        for idx, (scene, score) in enumerate(top_candidates):
            candidate_thumbs.append((scene.thumbnail_path, f"Clip {idx+1}"))
            candidate_choices.append(f"Clip {idx+1} (Score: {score:.2f})")
            
        # Create State dict
        state = {
            "work_dir": str(work),
            "scenes": [s.to_dict() for s in scenes],
            "face_scores": face_scores,
            "text_scores": text_scores,
            "clip_embeddings": clip_embeddings,
            "beat_grid": beat_grid.to_dict(),
            "edit_style": edit_style.to_dict(),
            "music_path": music_path,
            "top_candidates": [(s.to_dict(), score) for s, score in top_candidates],
            "use_reference": use_reference,
            "quality_report": quality_report.to_dict() if quality_report else None,
        }
        
        # In One-Click mode, we'll need to call select_clips in Phase 2
        _upd("Analysis complete!", 1.0)
        return state, candidate_thumbs, candidate_choices, candidate_choices[:10], _progress_html("Phase 1 Complete", 1.0)
        
    except Exception as e:
        logger.exception("Phase 1 failed")
        return None, [], [], [], f"<span class='status-err'>❌ Error: {e}</span>"


# ── Phase 2: Assemble ──────────────────────────────────────────────────────────

def phase_2_assemble(
    state: dict,
    selected_choice_strings: List[str],
    gr_progress: gr.Progress,
    use_auto_selector: bool = False,
) -> tuple:
    """Takes selected clips and assembles the final edit."""
    
    if not state:
        return None, None, [], "<span class='status-err'>❌ Missing analysis state.</span>"
        
    try:
        def _upd(stage: str, pct: float):
            gr_progress(pct, desc=stage)

        _upd("Preparing selection", 0.1)
        
        # Reconstruct objects
        scenes = [SceneInfo.from_dict(s) for s in state["scenes"]]
        raw_beat = state["beat_grid"]
        # Reconstruct BeatGrid from dict (Gradio JSON-encodes all state between calls)
        from core.beat_analyzer import BeatGrid as _BeatGrid
        beat_grid = _BeatGrid.from_dict(raw_beat) if isinstance(raw_beat, dict) else raw_beat
        # Reconstruct EditStyle from serialized dict
        raw_style = state["edit_style"]
        edit_style = EditStyle.from_dict(raw_style) if isinstance(raw_style, dict) else raw_style
        music_path = state["music_path"]
        use_reference = state.get("use_reference", False)
        out_dir = str(Path(state["work_dir"]) / "output")
        Path(out_dir).mkdir(parents=True, exist_ok=True)  # ensure output dir exists
        
        # Map user choices back to scenes
        selected_scenes_scored = []
        for choice in selected_choice_strings:
            # choice is like "Clip 1 (Score: 0.85)"
            idx = int(choice.split(" ")[1]) - 1
            scene_dict, score = state["top_candidates"][idx]
            selected_scenes_scored.append((SceneInfo.from_dict(scene_dict), score))
            
        if not use_auto_selector and not selected_scenes_scored:
            return None, None, [], "<span class='status-err'>❌ No clips selected.</span>"

        # Apply clip selector logic to format them into SelectedClip
        # (Usually clip_selector picks and maps to beats. Since we picked them, we map to beats directly)
        selected_scenes_scored.sort(key=lambda x: x[0].start_sec) # sort chronologically
        
        target_duration = beat_grid.duration_sec or 60.0
        from core.clip_selector import _compute_clip_durations, select_clips
        from core.beat_analyzer import beats_for_n_clips
        
        if use_auto_selector:
            if use_reference:
                _upd("Sequence-to-Sequence Vibe Matching", 0.15)
                selected_clips = select_clips(
                    scenes=scenes,
                    face_scores=state["face_scores"],
                    text_scores=state["text_scores"],
                    beat_grid=beat_grid,
                    edit_style=edit_style,
                    clip_embeddings=state["clip_embeddings"],
                    target_duration_sec=target_duration,
                )
            else:
                # Style path - use default style (hype)
                _upd("Style-based selection", 0.15)
                default_style = get_style_by_name("hype")
                selected_clips = orchestrate_edit(
                    scenes=scenes,
                    face_scores=state["face_scores"],
                    text_scores=state["text_scores"],
                    beat_grid=beat_grid,
                    style_profile=default_style,
                    clip_embeddings=state["clip_embeddings"],
                )
        else:
            cut_times = beats_for_n_clips(beat_grid, len(selected_scenes_scored))
            clip_durations = _compute_clip_durations(cut_times, target_duration)
            
            zoom_type = edit_style.dominant_zoom if edit_style.has_zoom else None
            has_slowmo = edit_style.has_slowmo
    
            selected_clips = []
            for i, ((scene, score), dur) in enumerate(zip(selected_scenes_scored, clip_durations)):
                speed = 0.5 if (has_slowmo and i % 3 == 2) else 1.0
                selected_clips.append(SelectedClip(
                    scene=scene, score=score, target_duration_sec=dur,
                    zoom_type=zoom_type, zoom_strength=0.25, speed=speed,
                ))
            
        # Assemble
        def asm_progress(stage_name: str, frac: float):
            _upd(stage_name, 0.2 + 0.7 * frac)

        # Convert text events from reference into TextConfigs
        auto_text_configs = []
        if edit_style.text_events:
            for t in edit_style.text_events:
                auto_text_configs.append(TextConfig(
                    text=t.text,
                    time_sec=t.time_sec,
                    duration_sec=t.duration_sec,
                    position=t.position if hasattr(t, "position") else "center",
                    x_frac=t.x_frac if hasattr(t, "x_frac") else 0.5,
                    y_frac=t.y_frac if hasattr(t, "y_frac") else 0.5,
                    color=t.color_hex if hasattr(t, "color_hex") else "#FFFFFF",
                    font_size=t.font_size_px if hasattr(t, "font_size_px") else 72,
                    outline=t.has_stroke if hasattr(t, "has_stroke") else True,
                ))

        final_path = assemble_edit(
            selected_clips=selected_clips,
            beat_grid=beat_grid,
            edit_style=edit_style,
            music_path=music_path,
            output_dir=out_dir,
            output_name="edit.mp4",
            text_configs=auto_text_configs if auto_text_configs else None,
            apply_grade=bool(edit_style.color_profile or edit_style.mean_rgb),
            progress_callback=asm_progress,
        )

        base_path = str(Path(out_dir) / "base_with_audio.mp4")
        if not os.path.exists(base_path): base_path = final_path

        thumbs = [sc.scene.thumbnail_path for sc in selected_clips if os.path.exists(sc.scene.thumbnail_path)][:12]

        status_html = f"""
<div style='padding:16px;background:#0d1a0d;border:1px solid #10b981;border-radius:10px;margin-top:12px'>
  <div style='color:#10b981;font-weight:600;font-size:0.95rem'>✅ Edit complete!</div>
  <div style='color:#8888aa;font-size:0.82rem;margin-top:6px'>
    {len(selected_clips)} clips · {target_duration:.0f}s · {edit_style.cuts_per_minute:.0f} cuts/min
  </div>
</div>"""

        _upd("Done", 1.0)
        return final_path, base_path, thumbs, status_html

    except Exception as e:
        logger.exception("Phase 2 failed")
        return None, None, [], f"<span class='status-err'>❌ Error: {e}</span>"


def generate_style_edits(
    state: dict,
    gr_progress: gr.Progress,
) -> tuple:
    """
    Generate 4 edits using different style profiles (style-based path).
    
    Returns: (dict of style_name -> video_path, status_html)
    """
    if not state:
        return {}, "<span class='status-err'>❌ Missing analysis state.</span>"
    
    try:
        def _upd(stage: str, pct: float):
            gr_progress(pct, desc=stage)
        
        # Reconstruct objects
        scenes = [SceneInfo.from_dict(s) for s in state["scenes"]]
        raw_beat = state["beat_grid"]
        from core.beat_analyzer import BeatGrid as _BeatGrid
        beat_grid = _BeatGrid.from_dict(raw_beat) if isinstance(raw_beat, dict) else raw_beat
        music_path = state["music_path"]
        out_dir = str(Path(state["work_dir"]) / "output")
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        
        # Get all style profiles
        styles = get_all_styles()
        style_videos = {}
        
        total_styles = len(styles)
        for i, style in enumerate(styles):
            _upd(f"Generating {style.emoji} {style.name} edit", i / total_styles)
            
            # Select clips for this style
            selected_clips = orchestrate_edit(
                scenes=scenes,
                face_scores=state["face_scores"],
                text_scores=state["text_scores"],
                beat_grid=beat_grid,
                style_profile=style,
                clip_embeddings=state["clip_embeddings"],
            )
            
            # Create a minimal EditStyle for assembly (use style's color params)
            from core.edit_analyzer import EditStyle
            edit_style = EditStyle()
            edit_style.mean_rgb = None  # StyleProfile handles color via LAB
            edit_style.letterbox_ratio = style.letterbox_ratio
            edit_style.resolution = style.resolution
            
            # Assemble this style's edit
            def asm_progress(stage_name: str, frac: float):
                _upd(f"{style.emoji} {style.name}: {stage_name}", (i + frac) / total_styles)
            
            output_name = f"edit_{style.name}.mp4"
            final_path = assemble_edit(
                selected_clips=selected_clips,
                beat_grid=beat_grid,
                edit_style=edit_style,
                music_path=music_path,
                output_dir=out_dir,
                output_name=output_name,
                text_configs=None,
                apply_grade=True,
                progress_callback=asm_progress,
            )
            
            style_videos[style.name] = final_path
        
        status_html = f"""
<div style='padding:16px;background:#0d1a0d;border:1px solid #10b981;border-radius:10px;margin-top:12px'>
  <div style='color:#10b981;font-weight:600;font-size:0.95rem'>✅ Generated {len(style_videos)} style edits!</div>
  <div style='color:#8888aa;font-size:0.82rem;margin-top:6px'>
    Each edit uses deterministic rules for cuts, effects, and color.
  </div>
</div>"""
        
        _upd("Done", 1.0)
        return style_videos, status_html
        
    except Exception as e:
        logger.exception("Style generation failed")
        return {}, f"<span class='status-err'>❌ Error: {e}</span>"


# ── Refinements ────────────────────────────────────────────────────────────────

def apply_text_from_instructions(
    instructions_text: str,
    base_video_path: str,
    output_dir: str,
) -> tuple:
    if not base_video_path or not os.path.exists(base_video_path):
        return None, "<span class='status-err'>❌ No base video found.</span>"

    ops = parse_instructions(instructions_text)
    text_configs = []
    color_adj = {}

    for op in ops:
        if op.op_type in ("add_text", "update_text"):
            text_configs.append(TextConfig(
                text=op.params.get("text", ""),
                time_sec=float(op.params.get("time_sec", 0.0)),
                duration_sec=float(op.params.get("duration_sec", 3.0)),
                position=op.params.get("position", "center"),
            ))
        elif op.op_type == "adjust_color":
            prop = op.params.get("property", "brightness")
            direction = op.params.get("direction", "increase")
            delta = 0.1 if direction == "increase" else -0.1
            if prop == "brightness": color_adj["brightness"] = color_adj.get("brightness", 0) + delta
            elif prop == "warmth": color_adj["warmth"] = color_adj.get("warmth", 0) + delta * 0.5
            elif prop == "saturation": color_adj["saturation"] = color_adj.get("saturation", 1.0) + delta * 0.5

    if not text_configs and not color_adj:
        return base_video_path, "<span class='status-info'>ℹ️ No supported operations found.</span>"

    out_path = os.path.join(output_dir, f"refined_{int(time.time())}.mp4")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    try:
        result = apply_refinements(
            base_video_path=base_video_path,
            text_configs=text_configs,
            color_adjustments=color_adj if color_adj else None,
            output_path=out_path,
        )
        status = f"""
<div style='padding:12px 16px;background:#0a0f1a;border:1px solid #06b6d4;border-radius:10px;margin-top:12px'>
  <div style='color:#06b6d4;font-weight:600'>✅ Re-rendered in seconds</div>
</div>"""
        return result, status
    except Exception as e:
        logger.exception("Refinement failed")
        return base_video_path, f"<span class='status-err'>❌ Refinement error: {e}</span>"


# ── Gradio App ─────────────────────────────────────────────────────────────────

def build_app() -> gr.Blocks:
    with gr.Blocks(title="CineForge — AI Video Editor", css=CSS) as demo:
        
        # States
        state_dict = gr.State(None)
        base_video_state = gr.State(None)
        work_dir_state = gr.State(str(WORK_DIR))
        mode_state = gr.State("One-Click Magic")

        gr.HTML(HEADER_HTML)

        # ── 1. Upload ──
        with gr.Group():
            gr.HTML('<div class="stage-label">① Upload</div>')
            with gr.Row():
                with gr.Column(scale=3): movie_input = gr.Video(label="🎬 Full Movie (any size)", height=200)
                with gr.Column(scale=3): reference_input = gr.Video(label="🎞️ Reference Edit (optional)", height=200)
                with gr.Column(scale=2): char_photo = gr.Image(label="👤 Character Photo (optional)", type="filepath", height=200)

            with gr.Row():
                with gr.Column(scale=2):
                    workflow_mode = gr.Radio(["One-Click Magic", "Review Clips First"], value="One-Click Magic", label="Workflow Mode")
                    music_source_radio = gr.Radio(["From reference edit", "Upload my own MP3"], value="Upload my own MP3", label="🎵 Music Source")
                    custom_music = gr.File(label="Upload MP3", file_types=[".mp3", ".wav", ".m4a", ".aac"], visible=True)
                with gr.Column(scale=4):
                    prompt_input = gr.Textbox(label="📝 Describe what you want", placeholder='e.g. "cute romantic edit of the heroine"', lines=4)

        gr.HTML(HINTS_HTML)
        generate_btn = gr.Button("✨ Start Generation", variant="primary", size="lg", elem_classes=["btn-primary"])
        gen_status_1 = gr.HTML()
        
        def read_logs():
            if os.path.exists("cineforge.log"):
                try:
                    with open("cineforge.log", "r") as f:
                        lines = f.readlines()
                        return "".join(lines[-15:])
                except Exception:
                    pass
            return "Waiting for logs..."

        live_logs = gr.Code(label="Terminal Logs", language="shell", lines=10, every=1, value=read_logs)

        # ── 2. Review (Conditional) ──
        with gr.Group(visible=False) as review_group:
            gr.HTML('<div class="stage-label">② Review & Select Clips</div>')
            candidate_gallery = gr.Gallery(label="Top Candidate Clips", columns=5, height=300, allow_preview=False)
            candidate_checkboxes = gr.CheckboxGroup(label="Select clips to include in the final edit")
            assemble_btn = gr.Button("Confirm & Assemble Edit", variant="primary")
            gen_status_2 = gr.HTML()

        # ── 3. Output ──
        with gr.Group(visible=False) as output_group:
            gr.HTML('<div class="stage-label">③ Your Edit</div>')
            
            # Single video output (reference path)
            with gr.Row():
                with gr.Column(scale=5): output_video = gr.Video(label="Generated Edit", height=400)
                with gr.Column(scale=3):
                    gen_status_3 = gr.HTML()
                    clip_gallery = gr.Gallery(label="Selected Clips", columns=3, height=250, allow_preview=False)
            
            # 2x2 grid for style outputs (style path)
            style_videos_state = gr.State({})
            with gr.Row(visible=False) as style_grid:
                with gr.Column(): hype_video = gr.Video(label="⚡ Hype", height=200)
                with gr.Column(): cinematic_video = gr.Video(label="🎬 Cinematic", height=200)
            with gr.Row(visible=False) as style_grid_2:
                with gr.Column(): dreamy_video = gr.Video(label="🌀 Dreamy", height=200)
                with gr.Column(): chaotic_video = gr.Video(label="🧨 Chaotic", height=200)

        # ── 4. Refine ──
        with gr.Group(visible=False) as refine_group:
            gr.HTML("""<div class="refine-box"><h3>⚡ Refine your edit</h3></div>""")
            refine_input = gr.Textbox(label="Instructions (one per line)", placeholder='add text "She was different" at 0:02\nmake it warmer', lines=4)
            with gr.Row():
                refine_btn = gr.Button("Apply Changes", variant="secondary")
                download_btn = gr.DownloadButton("⬇ Download Edit")
            refine_status = gr.HTML()

        # Listeners
        music_source_radio.change(lambda x: gr.update(visible=(x == "Upload my own MP3")), inputs=[music_source_radio], outputs=[custom_music])
        workflow_mode.change(lambda x: x, inputs=[workflow_mode], outputs=[mode_state])

        def on_generate_start(movie, ref, char, prompt, music_src, custom_music_f, mode, progress=gr.Progress(track_tqdm=True)):
            if not movie:
                yield (gr.update(), gr.update(), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False),
                       None, [], [], [], "<span class='status-err'>❌ Upload movie.</span>", None, None, None, None, 
                       gr.update(visible=False), gr.update(visible=False), None, None, None, None)
                return
            
            # Check music requirement
            if not ref and not custom_music_f:
                yield (gr.update(), gr.update(), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False),
                       None, [], [], [], "<span class='status-err'>❌ You MUST upload an MP3 file if you are not using a Reference Edit.</span>", None, None, None, None,
                       gr.update(visible=False), gr.update(visible=False), None, None, None, None)
                return
                
            yield (gr.update(interactive=False, value="⏳ Analyzing..."), gr.update(value="<span class='status-info'>Analyzing inputs...</span>"),
                   gr.update(visible=False), gr.update(visible=False), gr.update(visible=False),
                   None, [], [], [], "", None, None, None, None,
                   gr.update(visible=False), gr.update(visible=False), None, None, None, None)
                   
            # Phase 1
            state, thumbs, choices, default_choices, status = phase_1_analyze(movie, ref, char, prompt, music_src, custom_music_f, progress)
            
            if not state:
                yield (gr.update(interactive=True, value="✨ Start Generation"), gr.update(value=status),
                       gr.update(visible=False), gr.update(visible=False), gr.update(visible=False),
                       None, [], [], [], "", None, None, None, None,
                       gr.update(visible=False), gr.update(visible=False), None, None, None, None)
                return

            # Check if using reference or style path
            use_reference = state.get("use_reference", False)

            if mode == "Review Clips First":
                yield (gr.update(interactive=True, value="✨ Start Generation"), gr.update(value=""),
                       gr.update(visible=True), gr.update(visible=False), gr.update(visible=False),
                       state, thumbs, gr.update(choices=choices, value=default_choices), choices, "", None, None, None, None,
                       gr.update(visible=False), gr.update(visible=False), None, None, None, None)
            else:
                # One Click Magic: Proceed directly to phase 2
                if use_reference:
                    # Reference path: single edit
                    yield (gr.update(interactive=False, value="⏳ Assembling..."), gr.update(value="<span class='status-info'>Assembling edit...</span>"),
                           gr.update(visible=False), gr.update(visible=False), gr.update(visible=False),
                           state, thumbs, gr.update(choices=choices, value=default_choices), choices, "", None, None, None, None,
                           gr.update(visible=False), gr.update(visible=False), None, None, None, None)
                           
                    final_path, base_path, out_thumbs, out_status = phase_2_assemble(state, [], progress, use_auto_selector=True)
                    
                    yield (gr.update(interactive=True, value="✨ Start Generation"), gr.update(value=""),
                           gr.update(visible=False), gr.update(visible=True), gr.update(visible=True),
                           state, thumbs, gr.update(choices=choices, value=default_choices), choices, 
                           out_status, final_path, base_path, None, None,
                           gr.update(visible=False), gr.update(visible=False), None, None, None, None)
                else:
                    # Style path: generate 4 edits
                    yield (gr.update(interactive=False, value="⏳ Generating 4 styles..."), gr.update(value="<span class='status-info'>Generating style edits...</span>"),
                           gr.update(visible=False), gr.update(visible=False), gr.update(visible=False),
                           state, thumbs, gr.update(choices=choices, value=default_choices), choices, "", None, None, None, None,
                           gr.update(visible=False), gr.update(visible=False), None, None, None, None)
                           
                    style_videos, style_status = generate_style_edits(state, progress)
                    
                    # Populate style videos
                    hype_path = style_videos.get("hype")
                    cinematic_path = style_videos.get("cinematic")
                    dreamy_path = style_videos.get("dreamy")
                    chaotic_path = style_videos.get("chaotic")
                    
                    yield (gr.update(interactive=True, value="✨ Start Generation"), gr.update(value=""),
                           gr.update(visible=False), gr.update(visible=True), gr.update(visible=True),
                           state, thumbs, gr.update(choices=choices, value=default_choices), choices, 
                           style_status, None, None, style_videos, None,
                           gr.update(visible=True), gr.update(visible=True), hype_path, cinematic_path, dreamy_path, chaotic_path)

        generate_btn.click(
            on_generate_start,
            inputs=[movie_input, reference_input, char_photo, prompt_input, music_source_radio, custom_music, mode_state],
            outputs=[generate_btn, gen_status_1, review_group, output_group, refine_group,
                     state_dict, candidate_gallery, candidate_checkboxes, gr.State([]), gen_status_3, output_video, base_video_state, style_videos_state, gr.State(), style_grid, style_grid_2, hype_video, cinematic_video, dreamy_video, chaotic_video]
        )
        
        def on_assemble(state, selection, progress=gr.Progress(track_tqdm=True)):
            yield (gr.update(interactive=False), gr.update(value="<span class='status-info'>Assembling...</span>"),
                   gr.update(visible=False), gr.update(visible=False),
                   "", None, None, [])
                   
            final_path, base_path, out_thumbs, out_status = phase_2_assemble(state, selection, progress)
            
            yield (gr.update(interactive=True), gr.update(value=""),
                   gr.update(visible=True), gr.update(visible=True),
                   out_status, final_path, base_path, out_thumbs)

        assemble_btn.click(
            on_assemble,
            inputs=[state_dict, candidate_checkboxes],
            outputs=[assemble_btn, gen_status_2, output_group, refine_group, gen_status_3, output_video, base_video_state, clip_gallery]
        )

        def on_refine(instructions, base_path, work_dir):
            if not instructions.strip():
                yield gr.update(), "<span class='status-info'>ℹ️ No instructions provided.</span>"
                return
            yield gr.update(value=None), "<span class='status-info'>⏳ Re-rendering...</span>"
            result_path, status_html = apply_text_from_instructions(instructions, base_path, os.path.join(work_dir, "refined"))
            yield gr.update(value=result_path), status_html

        refine_btn.click(on_refine, inputs=[refine_input, base_video_state, work_dir_state], outputs=[output_video, refine_status])

    return demo

if __name__ == "__main__":
    import subprocess as _sp
    import sys as _sys

    # Prevent macOS from sleeping while CineForge is processing.
    # caffeinate -i keeps the system awake for the lifetime of this process.
    _caff = None
    try:
        _caff = _sp.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
        logger.info("caffeinate started — laptop will not sleep during processing.")
    except FileNotFoundError:
        logger.warning("caffeinate not found — laptop may sleep during long runs.")

    try:
        demo = build_app()
        demo.launch(server_name="0.0.0.0", server_port=7860, show_error=True)
    finally:
        if _caff:
            _caff.terminate()
