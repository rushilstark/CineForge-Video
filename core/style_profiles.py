"""
style_profiles.py
─────────────────
Deterministic cinematic style profiles for the style-based editing path.

Each style has clear, rule-based parameters for:
- Scoring weights (what clips to prioritize)
- Pacing rules (cut frequency, beat alignment)
- Effects (zoom, speed, color, grain, etc.)
- Transitions (hard cuts, fades, flashes)

No randomness - every decision has a logical reason.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class StyleProfile:
    """
    Complete configuration for a deterministic cinematic editing style.
    
    All parameters have explicit reasons - no magic numbers.
    """
    # ── Identity ────────────────────────────────────────────────────────────────
    name: str
    description: str
    emoji: str
    
    # ── VLM Zero-Shot Semantic Prompting ──────────────────────────────────────
    # Replaces hardcoded scoring weights. Evaluated via CLIP cosine similarity.
    vlm_prompt: str = ""
    
    # Motion energy preference: 0=static, 1=high action
    target_motion_energy: float = 0.5
    
    # ── Pacing Rules ────────────────────────────────────────────────────────────
    # Target cut distance (approximate seconds between cuts)
    # This guides the Dynamic Time Warping (DTW) sequence alignment.
    target_cut_distance: float = 3.0
    
    # Beat alignment: which beats to cut on
    # "strong" = beats 1 and 3 (downbeats)
    # "all" = every beat
    # "phrase" = every 4 or 8 beats (musical phrases)
    beat_alignment: str = "strong"
    
    # Minimum and maximum clip duration (seconds)
    min_clip_duration: float = 0.5
    max_clip_duration: float = 5.0
    
    # ── Effects Configuration ───────────────────────────────────────────────────
    # Zoom: "in", "out", "none", or "dynamic" (varies by clip)
    zoom_type: str = "none"
    zoom_strength: float = 0.12  # 0.05=subtle, 0.3=strong
    
    # Speed: 1.0=normal, 0.5=slow-mo, 1.5=fast, "dynamic"
    speed: float = 1.0
    
    # Transition type: "hard_cut", "fade", "flash", "dynamic"
    transition_type: str = "hard_cut"
    
    # ── Color Grading ────────────────────────────────────────────────────────────
    # Target color profile (LAB space)
    target_lab_mean: Optional[List[float]] = None
    target_lab_std: Optional[List[float]] = None
    
    # Split-toning: separate color casts for shadows/midtones/highlights
    shadow_ab: Optional[List[float]] = None   # [A, B] for L<85
    mid_ab: Optional[List[float]] = None     # [A, B] for 85<=L<=170
    hi_ab: Optional[List[float]] = None      # [A, B] for L>170
    
    # L-channel histogram for tone curve matching
    l_histogram: Optional[List[float]] = None
    
    # HSV saturation targets
    sat_mean: float = 0.5
    sat_std: float = 0.2
    
    # Color strength (0.0=none, 1.0=full)
    color_strength: float = 0.9
    
    # ── Film Effects ────────────────────────────────────────────────────────────
    # Film grain intensity (0-1)
    grain_intensity: float = 0.0
    
    # Vignette strength (0-1)
    vignette_strength: float = 0.0
    
    # Camera shake (0-1)
    shake_intensity: float = 0.0
    
    # Film halation/glow on highlights (0-1)
    halation_intensity: float = 0.0
    
    # ── Cinematic Parameters ────────────────────────────────────────────────────
    # Letterbox ratio (0=none, 0.12=2.35:1 bars)
    letterbox_ratio: float = 0.0
    
    # Target resolution
    resolution: Tuple[int, int] = (1920, 1080)
    
    # ── Audio ───────────────────────────────────────────────────────────────────
    # Hard-mute source clips (true for style path, false for reference path)
    mute_source_audio: bool = True
    
    def to_dict(self) -> dict:
        """Serialize for storage/transmission."""
        from dataclasses import asdict
        return asdict(self)
    
    @staticmethod
    def from_dict(d: dict) -> "StyleProfile":
        """Reconstruct from dict."""
        return StyleProfile(**d)


# ── PRESET STYLE PROFILES ───────────────────────────────────────────────────────

def get_hype_style() -> StyleProfile:
    """
    ⚡ Hype Edit (Action / High Energy)
    
    Reasoning: Built for maximum impact and fast pacing.
    
    Rules:
    - Pacing: High cuts per minute. Strict alignment to song's downbeats (beats 1 and 3).
    - Selection: Heavily prioritizes clips with high motion energy.
    - Effects: Flash cuts on major chorus drops. Fast speed ramps (1.5x) on verses to build tension.
    - Color: High contrast, heavy saturation, slight cool tone (teal/orange). Heavy film grain.
    """
    return StyleProfile(
        name="hype",
        description="High-energy action edit with fast cuts and dynamic effects",
        emoji="⚡",
        
        # VLM Prompt for Zero-Shot Alignment
        vlm_prompt="High-energy, fast-paced action, intense movement, dynamic lighting",
        target_motion_energy=0.8,  # want high motion
        
        # Pacing: fast cuts on strong beats (target distance guides DTW)
        target_cut_distance=1.7, # approx 35 CPM
        beat_alignment="strong",
        min_clip_duration=0.3,
        max_clip_duration=2.5,
        
        # Effects: dynamic zoom, speed ramps, flash transitions
        zoom_type="dynamic",
        zoom_strength=0.20,
        speed=1.0,  # will be modulated dynamically (1.5x on verses)
        transition_type="flash",
        
        # Color: teal/orange, high contrast, heavy saturation
        target_lab_mean=[110.0, 135.0, 145.0],  # cool midtone
        target_lab_std=[25.0, 12.0, 15.0],
        shadow_ab=[130.0, 140.0],  # teal shadows
        mid_ab=[135.0, 145.0],    # teal-orange midtones
        hi_ab=[145.0, 150.0],     # orange highlights
        sat_mean=0.7,
        sat_std=0.15,
        color_strength=0.95,
        
        # Film effects: heavy grain, subtle vignette
        grain_intensity=0.6,
        vignette_strength=0.3,
        shake_intensity=0.2,
        halation_intensity=0.0,
        
        # No letterbox (full frame for impact)
        letterbox_ratio=0.0,
        
        # Mute source audio
        mute_source_audio=True,
    )


def get_cinematic_style() -> StyleProfile:
    """
    🎬 Cinematic Edit (Story / Drama)
    
    Reasoning: Built for narrative and emotion.
    
    Rules:
    - Pacing: Slow, deliberate cuts. Aligned to musical phrases (every 4 or 8 beats).
    - Selection: Prioritizes perfectly framed shots (high aesthetic composition score).
    - Effects: Subtle, slow Ken Burns "push-in" zoom on every clip to create intimacy.
    - Color: Film emulation (Kodak 2383 style), deep crushed shadows, warm midtones, wide 2.35:1 letterbox bars.
    """
    return StyleProfile(
        name="cinematic",
        description="Slow, emotional narrative edit with film emulation",
        emoji="🎬",
        
        # VLM Prompt for Zero-Shot Alignment
        vlm_prompt="Professional cinematography, 35mm film, dramatic lighting, rule of thirds, deep focus",
        target_motion_energy=0.2,  # want low motion
        
        # Pacing: slow cuts on musical phrases (guides DTW)
        target_cut_distance=5.0, # approx 12 CPM
        beat_alignment="phrase",
        min_clip_duration=2.0,
        max_clip_duration=6.0,
        
        # Effects: subtle push-in zoom, hard cuts
        zoom_type="in",
        zoom_strength=0.08,  # very subtle
        speed=1.0,
        transition_type="hard_cut",
        
        # Color: Kodak 2383 emulation - warm, film-like
        target_lab_mean=[115.0, 128.0, 132.0],  # warm midtone
        target_lab_std=[22.0, 10.0, 12.0],
        shadow_ab=[125.0, 130.0],  # warm shadows
        mid_ab=[128.0, 132.0],    # warm midtones
        hi_ab=[130.0, 135.0],     # slightly warm highlights
        sat_mean=0.55,
        sat_std=0.18,
        color_strength=0.85,
        
        # Film effects: subtle grain, no vignette
        grain_intensity=0.25,
        vignette_strength=0.0,
        shake_intensity=0.0,
        halation_intensity=0.1,  # subtle film glow
        
        # 2.35:1 letterbox for cinematic look
        letterbox_ratio=0.12,
        
        # Mute source audio
        mute_source_audio=True,
    )


def get_dreamy_style() -> StyleProfile:
    """
    🌀 Dreamy Edit (Soft / Nostalgic)
    
    Reasoning: Built for romance, memory, or ethereal vibes.
    
    Rules:
    - Pacing: Very slow cuts. Uses crossfades/dissolves instead of hard cuts.
    - Selection: Prioritizes low motion energy and close-up face shots.
    - Effects: 0.5x Slow-motion applied consistently.
    - Color: Low contrast, faded blacks, heavy halation (film glow) on highlights, warm vintage tint.
    """
    return StyleProfile(
        name="dreamy",
        description="Soft, nostalgic edit with slow-motion and crossfades",
        emoji="🌀",
        
        # VLM Prompt for Zero-Shot Alignment
        vlm_prompt="Ethereal, surreal, abstract composition, soft focus, dreamlike atmosphere, lingering gaze",
        target_motion_energy=0.15,  # want very low motion
        
        # Pacing: very slow cuts with fades (guides DTW)
        target_cut_distance=7.5, # approx 8 CPM
        beat_alignment="phrase",
        min_clip_duration=3.0,
        max_clip_duration=8.0,
        
        # Effects: no zoom, slow-mo, flow blend transitions
        zoom_type="none",
        zoom_strength=0.0,
        speed=0.5,  # consistent slow-mo
        transition_type="flow_blend",
        
        # Color: low contrast, faded, warm vintage
        target_lab_mean=[125.0, 130.0, 135.0],  # bright/warm
        target_lab_std=[15.0, 8.0, 10.0],  # low contrast
        shadow_ab=[128.0, 132.0],  # neutral shadows
        mid_ab=[130.0, 135.0],    # warm midtones
        hi_ab=[135.0, 140.0],     # warm highlights
        sat_mean=0.4,  # desaturated
        sat_std=0.15,
        color_strength=0.7,
        
        # Film effects: no grain, halation glow
        grain_intensity=0.0,
        vignette_strength=0.15,
        shake_intensity=0.0,
        halation_intensity=0.6,  # HIGH: film glow
        
        # No letterbox
        letterbox_ratio=0.0,
        
        # Mute source audio
        mute_source_audio=True,
    )


def get_chaotic_style() -> StyleProfile:
    """
    🧨 Chaotic Edit (Glitch / Modern)
    
    Reasoning: Built for modern TikTok/Reels style fast-consumption.
    
    Rules:
    - Pacing: Ultra-fast (flash cuts). Cuts on every beat, including off-beats.
    - Selection: High diversity—forces jumps between vastly different looking scenes.
    - Effects: Camera shake effects on downbeats. Rapid zoom ins and outs.
    - Color: Aggressive vignette, high saturation.
    """
    return StyleProfile(
        name="chaotic",
        description="Ultra-fast modern edit with glitch effects and rapid cuts",
        emoji="🧨",
        
        # VLM Prompt for Zero-Shot Alignment
        vlm_prompt="Frantic camera movement, disjointed action, raw unpolished footage, high adrenaline",
        target_motion_energy=0.7,  # want high motion
        
        # Pacing: ultra-fast cuts on every beat (guides DTW)
        target_cut_distance=1.2, # approx 50 CPM
        beat_alignment="all",  # cut on every beat
        min_clip_duration=0.2,
        max_clip_duration=1.5,
        
        # Effects: dynamic zoom, camera shake, flash cuts
        zoom_type="dynamic",
        zoom_strength=0.25,
        speed=1.0,
        transition_type="flash",
        
        # Color: high saturation, aggressive vignette
        target_lab_mean=[115.0, 140.0, 150.0],  # vibrant
        target_lab_std=[30.0, 15.0, 18.0],  # high contrast
        shadow_ab=[135.0, 145.0],
        mid_ab=[140.0, 150.0],
        hi_ab=[145.0, 155.0],
        sat_mean=0.8,  # HIGH saturation
        sat_std=0.2,
        color_strength=1.0,
        
        # Film effects: shake, aggressive vignette
        grain_intensity=0.3,
        vignette_strength=0.7,  # HIGH
        shake_intensity=0.6,  # HIGH: camera shake
        halation_intensity=0.0,
        
        # No letterbox
        letterbox_ratio=0.0,
        
        # Mute source audio
        mute_source_audio=True,
    )


# ── STYLE REGISTRY ───────────────────────────────────────────────────────────────

STYLE_PROFILES: Dict[str, StyleProfile] = {
    "hype": get_hype_style(),
    "cinematic": get_cinematic_style(),
    "dreamy": get_dreamy_style(),
    "chaotic": get_chaotic_style(),
}


def get_all_styles() -> List[StyleProfile]:
    """Return all available style profiles."""
    return list(STYLE_PROFILES.values())


def get_style_by_name(name: str) -> Optional[StyleProfile]:
    """Get a style profile by name."""
    return STYLE_PROFILES.get(name.lower())
