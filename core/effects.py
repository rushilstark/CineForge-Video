"""
effects.py
──────────
Applies video effects to individual clips using FFmpeg.

Supported effects:
  - Zoom/pan (FFmpeg zoompan filter)
  - Speed change (FFmpeg setpts filter + moviepy fl_time for ramps)
  - Text overlay (FFmpeg drawtext filter)
  - Color grade (from StyleMatch color_transfer)
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
from typing import List

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Zoom / Pan
# ─────────────────────────────────────────────────────────────────────────────

def apply_zoom(
    input_path: str,
    output_path: str,
    direction: str = "in",
    strength: float = 0.12,
) -> str:
    """
    Apply a slow zoom effect using FFmpeg zoompan filter.

    Args:
        input_path:  Source clip.
        output_path: Output clip.
        direction:   'in' (zoom towards center) or 'out' (zoom away).
        strength:    How much to zoom (0.05 = subtle, 0.3 = strong).

    Returns:
        output_path
    """
    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    step = strength / max(1, n_frames)   # zoom rate per frame

    if direction == "in":
        z_expr  = f"min(zoom+{step:.6f},1+{strength:.3f})"
        x_expr  = "iw/2-(iw/zoom/2)"
        y_expr  = "ih/2-(ih/zoom/2)"
    else:  # zoom out
        z_expr  = f"max(zoom-{step:.6f},1)"
        x_expr  = "iw/2-(iw/zoom/2)"
        y_expr  = "ih/2-(ih/zoom/2)"

    vf = f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d=1:s={w}x{h}:fps={fps:.2f}"

    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-vf", vf,
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",
        "-c:a", "copy",
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, timeout=300)
    if result.returncode != 0:
        logger.error("Zoom effect failed: %s", result.stderr.decode()[:300])
        shutil.copy(input_path, output_path)
    return output_path


# ─────────────────────────────────────────────────────────────────────────────
# Speed Change
# ─────────────────────────────────────────────────────────────────────────────

def apply_speed(
    input_path: str,
    output_path: str,
    speed: float = 1.0,
) -> str:
    """
    Change playback speed of a clip.

    Args:
        input_path:  Source clip.
        output_path: Output clip.
        speed:       Playback speed multiplier.
                     0.5 = half speed (slow-mo), 2.0 = double speed.

    Returns:
        output_path
    """
    if abs(speed - 1.0) < 0.01:
        shutil.copy(input_path, output_path)
        return output_path

    pts_factor = 1.0 / speed   # PTS scaling: higher = slower

    # FFmpeg atempo range is 0.5–2.0 per stage — chain stages for extreme speeds
    def _build_atempo(spd: float) -> str:
        """Build a chained atempo filter that stays within [0.5, 2.0] per stage."""
        filters = []
        remaining = max(0.01, spd)  # prevent division by zero
        while remaining < 0.5:
            filters.append("atempo=0.5")
            remaining /= 0.5
        while remaining > 2.0:
            filters.append("atempo=2.0")
            remaining /= 2.0
        filters.append(f"atempo={remaining:.4f}")
        return ",".join(filters)

    audio_filter = _build_atempo(speed)

    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-filter_complex",
        f"[0:v]setpts={pts_factor:.4f}*PTS[v];"
        f"[0:a]{audio_filter}[a]",
        "-map", "[v]",
        "-map", "[a]",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, timeout=300)
    if result.returncode != 0:
        # Retry without audio (clip may have no audio)
        cmd_no_audio = [
            "ffmpeg", "-y",
            "-i", input_path,
            "-vf", f"setpts={pts_factor:.4f}*PTS",
            "-an",
            "-c:v", "libx264",
            "-preset", "fast",
            output_path,
        ]
        result2 = subprocess.run(cmd_no_audio, capture_output=True, timeout=300)
        if result2.returncode != 0:
            logger.error("Speed change failed: %s", result2.stderr.decode()[:200])
            shutil.copy(input_path, output_path)
    return output_path


# ─────────────────────────────────────────────────────────────────────────────
# Text Overlays
# ─────────────────────────────────────────────────────────────────────────────

def _find_system_font() -> str:
    """Find a usable system font for FFmpeg drawtext."""
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
        "/Library/Fonts/Arial.ttf",
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return ""   # FFmpeg will use its default


class TextConfig:
    """Configuration for a single text overlay."""
    def __init__(
        self,
        text: str,
        time_sec: float = 0.0,
        duration_sec: float = 3.0,
        position: str = "center",   # 'center' | 'bottom' | 'top'
        font_size: int = 120,
        color: str = "white",
        outline: bool = True,
        fade_sec: float = 0.3,
        x_frac: float = 0.5,
        y_frac: float = 0.5,
    ):
        self.text = text
        self.time_sec = time_sec
        self.duration_sec = duration_sec
        self.position = position
        self.font_size = font_size
        self.color = color
        self.outline = outline
        self.fade_sec = fade_sec
        self.x_frac = x_frac
        self.y_frac = y_frac


def _create_text_image(cfg: TextConfig, width: int, height: int, output_path: str):
    from PIL import Image, ImageDraw, ImageFont
    
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    
    font_path = _find_system_font()
    try:
        if font_path:
            font = ImageFont.truetype(font_path, cfg.font_size)
        else:
            font = ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()
        
    try:
        bbox = draw.textbbox((0, 0), cfg.text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
    except AttributeError:
        # Fallback for older Pillow
        tw, th = draw.textsize(cfg.text, font=font)
    
    # Use exact fractional position if not default center
    has_exact = hasattr(cfg, 'x_frac') and hasattr(cfg, 'y_frac')
    if has_exact and not (cfg.x_frac == 0.5 and cfg.y_frac == 0.5 and cfg.position == "center"):
        x = cfg.x_frac * width - tw / 2
        y = cfg.y_frac * height - th / 2
        # Clamp to screen
        x = max(10, min(width - tw - 10, x))
        y = max(10, min(height - th - 10, y))
    elif cfg.position == "bottom":
        x = (width - tw) / 2
        y = height - th - 60
    elif cfg.position == "top":
        x = (width - tw) / 2
        y = 60
    else:
        x = (width - tw) / 2
        y = (height - th) / 2
        
    if cfg.outline:
        stroke_w = max(1, cfg.font_size // 25)
        for offset in [(-stroke_w,-stroke_w), (stroke_w,-stroke_w), (-stroke_w,stroke_w), (stroke_w,stroke_w), 
                       (-stroke_w,0), (stroke_w,0), (0,-stroke_w), (0,stroke_w)]:
            draw.text((x + offset[0], y + offset[1]), cfg.text, font=font, fill="black")
            
    draw.text((x, y), cfg.text, font=font, fill=cfg.color)
    img.save(output_path)


def apply_text_overlays(
    input_path: str,
    output_path: str,
    text_configs: List[TextConfig],
    letterbox_ratio: float = 0.0,
    cut_times: List[float] = None,
    target_w: int = 1920,
    target_h: int = 1080,
) -> str:
    """
    Apply text overlays using Pillow and FFmpeg overlay. Also injects white flashes at cuts.
    """
    if not text_configs and letterbox_ratio <= 0.0 and not cut_times:
        shutil.copy(input_path, output_path)
        return output_path

    cap = cv2.VideoCapture(input_path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if w == 0 or h == 0:
        # Fallback: probe with ffprobe for robustness
        try:
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "stream=width,height", "-of", "csv=p=0", input_path],
                capture_output=True, text=True, timeout=10
            )
            parts = probe.stdout.strip().split(",")
            if len(parts) == 2:
                w, h = int(parts[0]) or target_w, int(parts[1]) or target_h
            else:
                w, h = target_w, target_h
        except Exception:
            w, h = target_w, target_h
        
    import tempfile
    temp_dir = tempfile.mkdtemp()
    
    cmd = ["ffmpeg", "-y", "-i", input_path]
    filter_complex = ""
    
    for i, cfg in enumerate(text_configs):
        png_path = os.path.join(temp_dir, f"text_{i}.png")
        _create_text_image(cfg, w, h, png_path)
        cmd.extend(["-loop", "1", "-t", str(cfg.duration_sec + 2), "-i", png_path])

    if cut_times:
        flash_path = os.path.join(temp_dir, "flash.png")
        from PIL import Image
        Image.new("RGBA", (w, h), (255, 255, 255, 255)).save(flash_path)
        for _ in cut_times:
            cmd.extend(["-loop", "1", "-t", "0.5", "-i", flash_path])
        
    last_v = "0:v"
    
    for i, cfg in enumerate(text_configs):
        t_start = cfg.time_sec
        t_end = cfg.time_sec + cfg.duration_sec
        fade = cfg.fade_sec
        
        fade_in = f"fade=t=in:st=0:d={fade}:alpha=1"
        fade_out = f"fade=t=out:st={cfg.duration_sec-fade}:d={fade}:alpha=1"
        
        filter_complex += f"[{i+1}:v]format=rgba,{fade_in},{fade_out},setpts=PTS+{t_start}/TB[t{i}];"
        filter_complex += f"[{last_v}][t{i}]overlay=x=0:y=0:enable='between(t,{t_start},{t_end})'[v{i+1}];"
        last_v = f"v{i+1}"
        
    if cut_times:
        for c, t_cut in enumerate(cut_times):
            # Flash index is after text configs
            flash_idx = len(text_configs) + 1 + c
            fade_out = "fade=t=out:st=0:d=0.2:alpha=1"
            filter_complex += f"[{flash_idx}:v]format=rgba,{fade_out},setpts=PTS+{t_cut}/TB[f{c}];"
            filter_complex += f"[{last_v}][f{c}]overlay=x=0:y=0:enable='between(t,{t_cut},{t_cut+0.2})'[v_f{c}];"
            last_v = f"v_f{c}"
        
    if letterbox_ratio > 0.0:
        box1 = f"drawbox=x=0:y=0:w=iw:h=ih*{letterbox_ratio:.3f}:color=black:t=fill"
        box2 = f"drawbox=x=0:y=ih-ih*{letterbox_ratio:.3f}:w=iw:h=ih*{letterbox_ratio:.3f}:color=black:t=fill"
        if not text_configs:
            filter_complex += f"[0:v]{box1},{box2}[v_final];"
        else:
            filter_complex += f"[{last_v}]{box1},{box2}[v_final];"
        last_v = "v_final"
        
    if filter_complex.endswith(";"):
        filter_complex = filter_complex[:-1]
        
    cmd.extend([
        "-filter_complex", filter_complex,
        "-map", f"[{last_v}]",
        "-map", "0:a?",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "17",
        "-c:a", "copy",
        output_path
    ])
    
    result = subprocess.run(cmd, capture_output=True, timeout=600)
    shutil.rmtree(temp_dir, ignore_errors=True)
    
    if result.returncode != 0:
        logger.error("Text overlay failed: %s", result.stderr.decode()[-1000:])
        shutil.copy(input_path, output_path)
    return output_path


# ─────────────────────────────────────────────────────────────────────────────
# Color Grade (Split-Toning LAB Transfer via 3D LUT)
# ─────────────────────────────────────────────────────────────────────────────

def _build_l_transfer_curve(
    src_frame: np.ndarray,
    ref_l_histogram: List[float],
) -> np.ndarray:
    """
    Build an L-channel transfer curve via histogram specification.
    Maps source L values to match the reference L distribution.
    Returns a 256-entry lookup table.
    """
    # Source L histogram
    src_lab = cv2.cvtColor(src_frame, cv2.COLOR_BGR2LAB)
    src_l = src_lab[:,:,0].ravel()
    src_hist, _ = np.histogram(src_l, bins=256, range=(0, 256))
    src_hist = src_hist.astype(np.float64) / (src_hist.sum() + 1e-10)

    ref_hist = np.array(ref_l_histogram, dtype=np.float64)
    if len(ref_hist) != 256:
        return np.arange(256, dtype=np.uint8)  # identity

    # Compute CDFs
    src_cdf = np.cumsum(src_hist)
    ref_cdf = np.cumsum(ref_hist)

    # Build mapping: for each source L, find the ref L with closest CDF value
    lut = np.zeros(256, dtype=np.uint8)
    for src_val in range(256):
        closest = np.argmin(np.abs(ref_cdf - src_cdf[src_val]))
        lut[src_val] = closest

    return lut


def _generate_split_tone_lut(
    source_frame: np.ndarray,
    ref_lab_mean: List[float],
    ref_lab_std: List[float],
    shadow_ab: List[float],
    mid_ab: List[float],
    hi_ab: List[float],
    ref_l_histogram: List[float],
    lut_path: str,
    lut_size: int = 33,
    strength: float = 0.9,
    ref_sat_mean: float = 0.5,
    ref_sat_std: float = 0.2,
) -> str:
    """
    Generate a 3D LUT with split-toning color transfer.
    
    Separate color adjustments for shadows, midtones, and highlights:
    - L channel: histogram specification (tone curve matching)
    - A/B channels: per-tonal-range Reinhard transfer
    """
    # Source frame analysis
    src_lab = cv2.cvtColor(source_frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    src_L = src_lab[:,:,0]

    # Source split-toning stats
    s_masks = {
        'shadow': src_L < 85,
        'mid': (src_L >= 85) & (src_L <= 170),
        'hi': src_L > 170,
    }
    src_ab = {}
    for name, mask in s_masks.items():
        if mask.sum() > 100:
            src_ab[name] = [float(src_lab[:,:,1][mask].mean()), float(src_lab[:,:,2][mask].mean())]
        else:
            src_ab[name] = [128.0, 128.0]

    # L-channel transfer curve (histogram specification)
    l_curve = _build_l_transfer_curve(source_frame, ref_l_histogram) if ref_l_histogram else np.arange(256, dtype=np.uint8)

    # Overall LAB stats for fallback Reinhard on A/B
    s_mean = [float(src_lab[:,:,c].mean()) for c in range(3)]
    s_std = [float(src_lab[:,:,c].std()) + 1e-6 for c in range(3)]
    r_std = [max(s + 1e-6, 0.1) for s in ref_lab_std]

    # Generate all RGB sample points (.cube format: R fastest, then G, then B)
    n = lut_size
    steps = np.linspace(0, 255, n).astype(np.uint8)
    r_grid = np.tile(steps, n * n)
    g_grid = np.tile(np.repeat(steps, n), n)
    b_grid = np.repeat(steps, n * n)
    bgr_array = np.stack([b_grid, g_grid, r_grid], axis=1).reshape(-1, 1, 3)

    # Convert to LAB
    lab_array = cv2.cvtColor(bgr_array, cv2.COLOR_BGR2LAB).astype(np.float32)
    L_vals = lab_array[:, 0, 0]
    A_vals = lab_array[:, 0, 1]
    B_vals = lab_array[:, 0, 2]

    # --- L channel: apply histogram specification curve ---
    L_new = np.array([l_curve[min(255, max(0, int(v)))] for v in L_vals], dtype=np.float32)
    L_blended = L_vals * (1.0 - strength) + L_new * strength

    # --- A/B channels: split-toning transfer ---
    # Smooth blend weights based on luminance
    # shadow_w = 1 when L<60, fades to 0 by L=110
    # mid_w = 1 when L=128, fades at edges
    # hi_w = 1 when L>195, fades to 0 by L=145
    shadow_w = np.clip((110 - L_vals) / 50.0, 0, 1)
    hi_w = np.clip((L_vals - 145) / 50.0, 0, 1)
    mid_w = 1.0 - shadow_w - hi_w
    mid_w = np.clip(mid_w, 0, 1)

    # Target A/B per pixel = weighted blend of shadow/mid/hi targets
    target_A = (shadow_w * shadow_ab[0] + mid_w * mid_ab[0] + hi_w * hi_ab[0])
    target_B = (shadow_w * shadow_ab[1] + mid_w * mid_ab[1] + hi_w * hi_ab[1])

    # Source A/B per pixel = weighted blend of source shadow/mid/hi
    src_target_A = (shadow_w * src_ab['shadow'][0] + mid_w * src_ab['mid'][0] + hi_w * src_ab['hi'][0])
    src_target_B = (shadow_w * src_ab['shadow'][1] + mid_w * src_ab['mid'][1] + hi_w * src_ab['hi'][1])

    # Apply shift
    A_shift = target_A - src_target_A
    B_shift = target_B - src_target_B
    A_new = A_vals + A_shift * strength
    B_new = B_vals + B_shift * strength

    # Also apply overall Reinhard scaling for contrast in A/B
    A_new = (A_new - s_mean[1]) * (r_std[1] / s_std[1]) * strength + A_new * (1 - strength * 0.3)
    B_new = (B_new - s_mean[2]) * (r_std[2] / s_std[2]) * strength + B_new * (1 - strength * 0.3)

    lab_array[:, 0, 0] = np.clip(L_blended, 0, 255)
    lab_array[:, 0, 1] = np.clip(A_new, 0, 255)
    lab_array[:, 0, 2] = np.clip(B_new, 0, 255)
    lab_array = lab_array.astype(np.uint8)

    # Convert back to BGR
    result_bgr = cv2.cvtColor(lab_array, cv2.COLOR_LAB2BGR)

    # --- FIX 4: Saturation matching in HSV space ---
    # Source saturation stats (from source frame)
    src_hsv = cv2.cvtColor(source_frame, cv2.COLOR_BGR2HSV).astype(np.float32)
    src_sat_mean = float(src_hsv[:,:,1].mean()) / 255.0 + 1e-6
    src_sat_std  = float(src_hsv[:,:,1].std())  / 255.0 + 1e-6

    # Apply saturation scaling to result
    result_hsv = cv2.cvtColor(result_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    S = result_hsv[:, 0, 1] / 255.0
    # Reinhard on S channel: normalize source range → target range
    sat_scale = (ref_sat_std / src_sat_std) * strength + (1.0 - strength)
    sat_shift = (ref_sat_mean - src_sat_mean) * strength
    S_new = S * sat_scale + sat_shift
    result_hsv[:, 0, 1] = np.clip(S_new * 255.0, 0, 255)
    result_bgr = cv2.cvtColor(result_hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # Write .cube LUT file
    with open(lut_path, 'w') as f:
        f.write(f"# Split-Toning LAB Color Transfer LUT\n")
        f.write(f"LUT_3D_SIZE {lut_size}\n")
        for i in range(len(result_bgr)):
            b, g, r = result_bgr[i, 0]
            f.write(f"{r/255.0:.6f} {g/255.0:.6f} {b/255.0:.6f}\n")

    return lut_path


def apply_color_grade(
    input_path: str,
    output_path: str,
    color_profile: dict = None,
    mean_rgb: List[float] = None,
    lab_mean: List[float] = None,
    lab_std: List[float] = None,
    shadow_ab: List[float] = None,
    mid_ab: List[float] = None,
    hi_ab: List[float] = None,
    l_histogram: List[float] = None,
    strength: float = 0.9,
) -> str:
    """
    Apply color grade using split-toning LAB transfer via 3D LUT.
    """
    if not lab_mean or not lab_std:
        if not mean_rgb:
            shutil.copy(input_path, output_path)
            return output_path
        rgb_pixel = np.array([[[int(mean_rgb[2]), int(mean_rgb[1]), int(mean_rgb[0])]]], dtype=np.uint8)
        lab_pixel = cv2.cvtColor(rgb_pixel, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_mean = [float(lab_pixel[0,0,c]) for c in range(3)]
        lab_std = [25.0, 10.0, 10.0]

    if not shadow_ab:
        shadow_ab = [lab_mean[1], lab_mean[2]]
    if not mid_ab:
        mid_ab = [lab_mean[1], lab_mean[2]]
    if not hi_ab:
        hi_ab = [lab_mean[1], lab_mean[2]]

    cap = cv2.VideoCapture(input_path)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        shutil.copy(input_path, output_path)
        return output_path

    import tempfile
    lut_fd, lut_path = tempfile.mkstemp(suffix=".cube")
    os.close(lut_fd)

    try:
        _generate_split_tone_lut(
            frame, lab_mean, lab_std,
            shadow_ab, mid_ab, hi_ab,
            l_histogram or [],
            lut_path, strength=strength
        )
        cmd = [
            "ffmpeg", "-y", "-i", input_path,
            "-vf", f"lut3d='{lut_path}'",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-c:a", "copy", output_path,
        ]
        result = subprocess.run(cmd, capture_output=True, timeout=300)
        if result.returncode != 0:
            logger.error("Color grade failed: %s", result.stderr.decode()[-500:])
            shutil.copy(input_path, output_path)
    finally:
        if os.path.exists(lut_path):
            os.remove(lut_path)
    return output_path


# ─────────────────────────────────────────────────────────────────────────────
# MKL Color Transfer
# ─────────────────────────────────────────────────────────────────────────────

def _generate_mkl_lut(
    source_frame: np.ndarray,
    ref_frame_path: str,
    lut_path: str,
    lut_size: int = 33,
    strength: float = 0.9,
):
    from color_matcher import ColorMatcher
    from sklearn.preprocessing import PolynomialFeatures
    from sklearn.linear_model import LinearRegression

    ref_frame = cv2.imread(ref_frame_path)
    if ref_frame is None:
        raise ValueError("Cannot read reference frame for MKL.")
        
    src_small = cv2.resize(source_frame, (320, 180))
    ref_small = cv2.resize(ref_frame, (320, 180))
    
    src_rgb = cv2.cvtColor(src_small, cv2.COLOR_BGR2RGB)
    ref_rgb = cv2.cvtColor(ref_small, cv2.COLOR_BGR2RGB)
    
    cm = ColorMatcher()
    dst_rgb = cm.transfer(src=src_rgb, ref=ref_rgb, method='mkl')
    
    # Blend with original for strength
    dst_rgb = (src_rgb * (1.0 - strength) + dst_rgb * strength).astype(np.uint8)
    
    # Subsample for regression (every 4th pixel)
    src_flat = src_rgb[::4, ::4].reshape(-1, 3).astype(np.float32) / 255.0
    dst_flat = dst_rgb[::4, ::4].reshape(-1, 3).astype(np.float32) / 255.0
    
    # Fit degree-2 polynomial color transform
    poly = PolynomialFeatures(degree=2)
    src_poly = poly.fit_transform(src_flat)
    models = []
    for ch in range(3):
        reg = LinearRegression().fit(src_poly, dst_flat[:, ch])
        models.append(reg)
        
    # Evaluate on LUT grid
    steps = np.linspace(0, 1.0, lut_size).astype(np.float32)
    r_grid = np.tile(steps, lut_size * lut_size)
    g_grid = np.tile(np.repeat(steps, lut_size), lut_size)
    b_grid = np.repeat(steps, lut_size * lut_size)
    rgb_grid = np.stack([r_grid, g_grid, b_grid], axis=1)
    
    grid_poly = poly.transform(rgb_grid)
    out_rgb = np.stack([m.predict(grid_poly) for m in models], axis=1)
    out_rgb = np.clip(out_rgb, 0, 1.0)
    
    with open(lut_path, 'w') as f:
        f.write(f"LUT_3D_SIZE {lut_size}\n")
        for r, g, b in out_rgb:
            f.write(f"{r:.6f} {g:.6f} {b:.6f}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Single-Pass Effects Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def apply_all_effects(
    input_path: str,
    output_path: str,
    duration_sec: float = None,
    speed: float = 1.0,
    zoom_type: str = None,
    zoom_strength: float = 0.12,
    lab_mean: List[float] = None,
    lab_std: List[float] = None,
    mean_rgb: List[float] = None,
    shadow_ab: List[float] = None,
    mid_ab: List[float] = None,
    hi_ab: List[float] = None,
    l_histogram: List[float] = None,
    grain_intensity: float = 0.0,
    vignette_strength: float = 0.0,
    color_strength: float = 0.9,
    ref_sat_mean: float = 0.5,
    ref_sat_std: float = 0.2,
    shake_score: float = 0.0,
    halation_intensity: float = 0.0,
    reference_frame_path: str = "",
    target_w: int = 1920,
    target_h: int = 1080,
) -> str:
    """
    Apply ALL effects in a SINGLE FFmpeg pass:
    trim → speed → zoom → color LUT → grain → vignette
    
    One re-encode instead of six. Faster AND better quality.
    """
    import math, tempfile

    # --- Generate LUT if color data available ---
    lut_path = None
    has_color = lab_mean and lab_std
    if not has_color and mean_rgb:
        rgb_pixel = np.array([[[int(mean_rgb[2]), int(mean_rgb[1]), int(mean_rgb[0])]]], dtype=np.uint8)
        lab_pixel = cv2.cvtColor(rgb_pixel, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_mean = [float(lab_pixel[0,0,c]) for c in range(3)]
        lab_std = [25.0, 10.0, 10.0]
        has_color = True

    cap = cv2.VideoCapture(input_path)
    iw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    ih = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or int((duration_sec or 3) * fps)
    
    frame = None
    if has_color:
        mid = total_frames // 2
        frame_idx = 0
        while True:
            ret, f = cap.read()
            if not ret:
                break
            frame = f
            if frame_idx >= mid:
                break
            frame_idx += 1
    cap.release()

    if has_color and frame is not None:
            lut_fd, lut_path = tempfile.mkstemp(suffix=".cube")
            os.close(lut_fd)
            mkl_success = False
            if reference_frame_path and os.path.exists(reference_frame_path):
                try:
                    _generate_mkl_lut(frame, reference_frame_path, lut_path, strength=color_strength)
                    mkl_success = True
                except Exception as e:
                    logger.warning("MKL transfer failed: %s. Falling back to split-toning.", e)
            
            if not mkl_success:
                _generate_split_tone_lut(
                    frame, lab_mean, lab_std,
                    shadow_ab or [lab_mean[1], lab_mean[2]],
                    mid_ab or [lab_mean[1], lab_mean[2]],
                    hi_ab or [lab_mean[1], lab_mean[2]],
                    l_histogram or [],
                    lut_path, strength=color_strength,
                    ref_sat_mean=ref_sat_mean,
                    ref_sat_std=ref_sat_std,
                )

    # --- Determine if we need trim-via-filter (when speed != 1) ---
    # -t before -i truncates INPUT duration. When speed != 1.0, setpts changes PTS,
    # so we must trim AFTER speed with a filter, not before with -t.
    apply_trim_filter = bool(duration_sec and abs(speed - 1.0) > 0.05)

    # --- Build filtergraph ---
    filters = []

    # Auto-Reframe (Center Crop + Scale) to match target resolution perfectly
    # Calculate aspect ratios to determine how to crop
    # Aspect ratio calculations using the cached dimensions from above

    target_ar = target_w / target_h
    source_ar = iw / ih

    if abs(target_ar - source_ar) > 0.01:
        if source_ar > target_ar:
            # Source is wider than target (e.g. 16:9 to 9:16). Crop sides.
            crop_w = int(ih * target_ar)
            filters.append(f"crop={crop_w}:{ih}")
        else:
            # Source is taller than target (e.g. 9:16 to 16:9). Crop top/bottom.
            crop_h = int(iw / target_ar)
            filters.append(f"crop={iw}:{crop_h}")
    
    # Scale to exact target resolution
    filters.append(f"scale={target_w}:{target_h}")

    # Zoom — animated Ken Burns: scale up and translate over clip duration
    # For 'in': start at outer edge, slowly zoom toward center
    # For 'out': start at center zoom, slowly pull back
    if zoom_type in ("in", "out"):
        zoom_factor = 1.0 + zoom_strength          # e.g. 1.12 = 12% zoom
        scaled_w = int(target_w * zoom_factor)
        scaled_h = int(target_h * zoom_factor)
        # Remove previous scale filter since we redo it here
        filters = [f for f in filters if not f.startswith("scale=")]
        # Scale up to give room to pan
        filters.append(f"scale={scaled_w}:{scaled_h}")
        # Animated crop: move from edge to center (zoom in) or center to edge (zoom out)
        # x/y are the top-left corner of the crop window, animated with PTS
        # For zoom-in: start at (0,0) edge, end at center → x goes from 0 to margin/2
        margin_x = scaled_w - target_w   # pixels of extra width
        margin_y = scaled_h - target_h
        if zoom_type == "in":
            # zoom in: start offset at margin (wide view from outside), end at center
            crop_x = f"(iw-ow)*(1-(t/{max(0.1, total_frames/fps)}))"
            crop_y = f"(ih-oh)*(1-(t/{max(0.1, total_frames/fps)}))"
        else:
            # zoom out: start at center, expand offset toward edge
            crop_x = f"(iw-ow)*(t/{max(0.1, total_frames/fps)})"
            crop_y = f"(ih-oh)*(t/{max(0.1, total_frames/fps)})"
        filters.append(f"crop={target_w}:{target_h}:{crop_x}:{crop_y}")

    # Speed (setpts changes PTS — must come before trim so output duration is correct)
    if abs(speed - 1.0) > 0.05:
        filters.append(f"setpts={1.0/speed:.4f}*PTS")

    # Trim to target duration AFTER speed is applied (only needed when speed != 1)
    if apply_trim_filter:
        filters.append(f"trim=duration={duration_sec}")
        filters.append("setpts=PTS-STARTPTS")  # reset timestamps after trim

    # Color LUT
    if lut_path:
        filters.append(f"lut3d='{lut_path}'")

    # Film grain
    if grain_intensity > 0.05:
        noise_str = int(5 + grain_intensity * 35)
        filters.append(f"noise=alls={noise_str}:allf=t+u")

    # Vignette
    if vignette_strength > 0.05:
        angle = math.pi / 5 + vignette_strength * (math.pi / 2 - math.pi / 5)
        filters.append(f"vignette=angle={angle:.4f}:mode=forward")

    # Camera Shake
    if shake_score > 0.1:
        freq = 10 + shake_score * 15
        mag = 5 + shake_score * 20
        # Crop in by 10% to give room for the shake translation
        filters.append(f"crop=iw*0.9:ih*0.9:(iw-ow)/2+{mag}*sin(t*{freq}):(ih-oh)/2+{mag}*cos(t*{freq*1.1})")
        # Scale back up to target resolution
        filters.append(f"scale={target_w}:{target_h}")

    # --- Build FFmpeg command ---
    cmd = ["ffmpeg", "-y"]
    # Only use -t as INPUT option when speed == 1.0 (trim filter handles the other case)
    if duration_sec and not apply_trim_filter:
        cmd.extend(["-t", str(duration_sec)])
    cmd.extend(["-i", input_path])

    if filters or halation_intensity > 0.05:
        if halation_intensity > 0.05:
            # Halation needs named pads (split) — MUST use -filter_complex, not -vf
            lin = ",".join(filters)
            if lin:
                lin += ","
            glow_blur = int(10 + halation_intensity * 20)
            red = 1.0 + halation_intensity * 1.5
            graph = (
                f"{lin}split[a][b];"
                f"[b]lutyuv=y='val*min(1,max(0,(val-200)/55))',boxblur={glow_blur},"
                f"colorchannelmixer=rr={red}:gg=0.4:bb=0.2[glow];"
                f"[a][glow]blend=all_mode=screen[out]"
            )
            cmd.extend(["-filter_complex", graph, "-map", "[out]", "-map", "0:a?"])
        else:
            cmd.extend(["-vf", ",".join(filters)])

    cmd.extend([
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
        "-c:a", "copy", output_path,
    ])

    # Smart timeout: 30s base + 10s per second of video (color grading is slow)
    clip_duration = duration_sec or 5.0
    timeout_sec = max(120, int(30 + clip_duration * 15))

    try:
        result = subprocess.run(cmd, capture_output=True, timeout=timeout_sec)
        if result.returncode != 0:
            logger.error("Single-pass effects failed: %s", result.stderr.decode()[-500:])
            # Fallback: just copy
            shutil.copy(input_path, output_path)
    finally:
        if lut_path and os.path.exists(lut_path):
            os.remove(lut_path)

    return output_path


# Keep individual functions as fallbacks
def apply_film_grain(input_path, output_path, intensity=0.3):
    if intensity < 0.05:
        shutil.copy(input_path, output_path)
        return output_path
    noise_str = int(5 + intensity * 35)
    cmd = ["ffmpeg", "-y", "-i", input_path, "-vf", f"noise=alls={noise_str}:allf=t+u",
           "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-c:a", "copy", output_path]
    result = subprocess.run(cmd, capture_output=True, timeout=300)
    if result.returncode != 0:
        shutil.copy(input_path, output_path)
    return output_path

def apply_vignette(input_path, output_path, strength=0.3):
    import math
    if strength < 0.05:
        shutil.copy(input_path, output_path)
        return output_path
    angle = math.pi / 5 + strength * (math.pi / 2 - math.pi / 5)
    cmd = ["ffmpeg", "-y", "-i", input_path, "-vf", f"vignette=angle={angle:.4f}:mode=forward",
           "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-c:a", "copy", output_path]
    result = subprocess.run(cmd, capture_output=True, timeout=300)
    if result.returncode != 0:
        shutil.copy(input_path, output_path)
    return output_path

