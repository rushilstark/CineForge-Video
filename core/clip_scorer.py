"""
clip_scorer.py
──────────────
Scores video clips against a text prompt using OpenCLIP.
Runs on Apple Silicon M-series GPU via PyTorch MPS backend.

Key insight: If your text says 'cute romantic close-up of girl',
CLIP finds the clips that visually match that description best.
"""
from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)

# ── Device selection: MPS (Apple Silicon GPU) > CPU ──────────────────────────
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

DEVICE = (
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)
MODEL_NAME     = "ViT-B-32"
MODEL_PRETRAIN = "laion2b_s34b_b79k"

_model_cache: dict = {}


def _get_model():
    """
    Load and cache the OpenCLIP model.
    Returns (model, preprocess, tokenizer).
    """
    global _model_cache
    if _model_cache:
        return _model_cache["model"], _model_cache["preprocess"], _model_cache["tokenizer"]

    import open_clip
    logger.info("Loading CLIP model %s on %s...", MODEL_NAME, DEVICE)
    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_NAME,
        pretrained=MODEL_PRETRAIN,
        device=DEVICE,
    )
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    model.eval()

    _model_cache = {"model": model, "preprocess": preprocess, "tokenizer": tokenizer}
    logger.info("CLIP model loaded.")
    return model, preprocess, tokenizer


def extract_keyframes(
    video_path: str,
    n_frames: int = 3,
) -> List[np.ndarray]:
    """
    Extract N evenly-spaced RGB frames from a clip for CLIP scoring.

    Args:
        video_path: Path to the video clip.
        n_frames:   Number of frames to extract.

    Returns:
        List of RGB numpy arrays.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    # 1. Count actual frames (CAP_PROP_FRAME_COUNT is unreliable for stream-copied clips)
    total_frames = 0
    while True:
        ret = cap.grab()
        if not ret:
            break
        total_frames += 1
    
    if total_frames == 0:
        cap.release()
        return []

    # 2. Determine target indices
    n = min(n_frames, total_frames)
    target_indices = set(np.linspace(0, total_frames - 1, n, dtype=int))

    # 3. Read again and only decode/store the required frames
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    
    frames = []
    current_idx = 0
    while True:
        if current_idx in target_indices:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            target_indices.remove(current_idx)
            if not target_indices:
                break
        else:
            ret = cap.grab()  # Faster than read(), just decodes headers
            if not ret:
                break
        current_idx += 1

    cap.release()
    return frames


def score_image_for_text(
    image: np.ndarray,
    text_prompt: str,
    model=None,
    preprocess=None,
    tokenizer=None,
) -> float:
    """
    Compute CLIP similarity between one RGB image and a text prompt.

    Args:
        image:       RGB numpy array (H, W, 3).
        text_prompt: Text description to score against.
        model, preprocess, tokenizer: Pre-loaded CLIP model (or None to auto-load).

    Returns:
        Similarity score in [0, 1].
    """
    if model is None:
        model, preprocess, tokenizer = _get_model()

    pil_img = Image.fromarray(image)
    img_tensor = preprocess(pil_img).unsqueeze(0).to(DEVICE)
    text_tokens = tokenizer([text_prompt]).to(DEVICE)

    with torch.no_grad():
        img_feat  = model.encode_image(img_tensor)
        txt_feat  = model.encode_text(text_tokens)
        img_feat  = img_feat  / img_feat.norm(dim=-1, keepdim=True)
        txt_feat  = txt_feat  / txt_feat.norm(dim=-1, keepdim=True)
        similarity = (img_feat @ txt_feat.T).squeeze().item()

    # Similarity is in roughly [-1, 1]; normalize to [0, 1]
    return float((similarity + 1.0) / 2.0)


def score_clip_for_text(
    video_path: str,
    text_prompt: str,
    n_keyframes: int = 4,
    vibe_embeddings: Optional[List[List[float]]] = None,
    model=None,
    preprocess=None,
    tokenizer=None,
) -> Tuple[float, float]:
    """
    Score a video clip against a text prompt using CLIP.

    Extracts N keyframes, scores each against text, and returns the max text score
    along with the average visual embedding of the clip.

    Args:
        video_path:   Path to the video clip.
        text_prompt:  Text description.
        n_keyframes:  Number of frames to sample.

    Returns:
        Tuple of (text_score, clip_embedding).
    """
    if model is None:
        model, preprocess, tokenizer = _get_model()

    frames = extract_keyframes(video_path, n_frames=n_keyframes)
    if not frames:
        return 0.0, []

    txt_scores = []
    clip_embeddings = []

    text_tokens = tokenizer([text_prompt]).to(DEVICE)
    with torch.no_grad():
        txt_feat = model.encode_text(text_tokens)
        txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)

        for f in frames:
            pil_img = Image.fromarray(f)
            img_tensor = preprocess(pil_img).unsqueeze(0).to(DEVICE)
            img_feat = model.encode_image(img_tensor)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            clip_embeddings.append(img_feat)
            
            # Text score
            sim = (img_feat @ txt_feat.T).squeeze().item()
            txt_scores.append(float((sim + 1.0) / 2.0))

    final_txt = float(max(txt_scores)) if txt_scores else 0.0
    
    if clip_embeddings:
        avg_emb = torch.mean(torch.cat(clip_embeddings, dim=0), dim=0, keepdim=True)
        avg_emb = avg_emb / avg_emb.norm(dim=-1, keepdim=True)
        final_emb = avg_emb.cpu().numpy()[0].tolist()
    else:
        final_emb = []
        
    return final_txt, final_emb


def batch_score_clips(
    clip_paths: List[str],
    text_prompt: str,
    n_keyframes: int = 4,
    progress_callback=None,
) -> Tuple[Dict[str, float], Dict[str, List[float]]]:
    """
    Score multiple clips against a text prompt AND extract their embeddings.

    Args:
        clip_paths:        List of clip video paths.
        text_prompt:       Text description to match.
        n_keyframes:       Frames to sample per clip.
        progress_callback: Called with (current, total) after each clip.

    Returns:
        Tuple of (text_scores_dict, clip_embeddings_dict).
    """
    model, preprocess, tokenizer = _get_model()
    text_scores: Dict[str, float] = {}
    clip_embeddings: Dict[str, List[float]] = {}
    total = len(clip_paths)

    for i, path in enumerate(clip_paths):
        try:
            txt, emb = score_clip_for_text(
                path, text_prompt, n_keyframes,
                model=model, preprocess=preprocess, tokenizer=tokenizer
            )
        except Exception as e:
            logger.warning("CLIP scoring failed for %s: %s", path, e)
            txt, emb = 0.0, []

        text_scores[path] = txt
        clip_embeddings[path] = emb
        logger.debug("CLIP text=%.3f for %s", txt, os.path.basename(path))

        if progress_callback:
            progress_callback(i + 1, total)

    return text_scores, clip_embeddings


# ─────────────────────────────────────────────────────────────────────────────
# FIX 5: Aesthetic + Composition + Motion Energy Scoring
# ─────────────────────────────────────────────────────────────────────────────

def aesthetic_score(clip_path: str) -> float:
    """
    Score a clip's visual aesthetic quality (0-1) using:
    - Contrast (LAB L-channel std)
    - Saturation (HSV S-channel mean)
    - Sharpness (Laplacian variance)
    - Exposure (L mean — penalize too dark or too bright)

    Higher = more visually interesting/cinematic.
    """
    frames = extract_keyframes(clip_path, n_frames=4)
    if not frames:
        return 0.5

    scores = []
    for f in frames:
        bgr = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)

        # Contrast: LAB L std
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        contrast = float(lab[:,:,0].std()) / 80.0  # normalize

        # Saturation: HSV S mean
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        saturation = float(hsv[:,:,1].mean()) / 255.0

        # Sharpness: Laplacian variance
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        sharpness = min(1.0, sharpness / 500.0)

        # Exposure: penalize extremes (too dark < 40 or too bright > 215)
        l_mean = float(lab[:,:,0].mean())
        exposure = 1.0 - abs(l_mean - 128.0) / 128.0  # peaks at L=128

        score = (contrast * 0.3 + saturation * 0.3 + sharpness * 0.25 + exposure * 0.15)
        scores.append(min(1.0, max(0.0, score)))

    return float(np.mean(scores))


def motion_energy_score(clip_path: str) -> float:
    """
    Score a clip's motion energy (0-1) using optical flow magnitude.
    0 = completely static, 1 = very high motion.
    Uses sequential frame reading (not random seek) to handle stream-copied MP4s.
    """
    cap = cv2.VideoCapture(clip_path)
    if not cap.isOpened():
        return 0.0

    all_frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # Downsample for speed
        small = cv2.resize(frame, (160, 90))
        all_frames.append(small)
    cap.release()

    if len(all_frames) < 4:
        return 0.0

    mid = len(all_frames) // 2
    # Take up to 6 consecutive frames around the middle
    frames_to_check = all_frames[max(0, mid-3):min(len(all_frames), mid+3)]
    
    flow_mags = []
    prev_gray = None
    for f in frames_to_check:
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        if prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            mag = float(np.mean(np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)))
            flow_mags.append(mag)
        prev_gray = gray

    if not flow_mags:
        return 0.0
    # Normalize: ~8 px/frame = max action
    return min(1.0, float(np.mean(flow_mags)) / 8.0)


def score_clips_with_aesthetics(
    clip_paths: List[str],
    text_prompt: str,
    ref_motion_energy: float = 0.5,
    n_keyframes: int = 4,
    progress_callback=None,
) -> Tuple[Dict[str, float], Dict[str, List[float]]]:
    """
    Enhanced scoring: CLIP text score + aesthetic bonus + motion energy match.
    
    Final score = 0.55 * text_clip_score
                + 0.20 * aesthetic_score
                + 0.25 * motion_match_score
    """
    model, preprocess, tokenizer = _get_model()
    text_scores: Dict[str, float] = {}
    clip_embeddings: Dict[str, List[float]] = {}
    total = len(clip_paths)

    for i, path in enumerate(clip_paths):
        txt, emb, aes, motion_match, final = 0.0, [], 0.5, 0.5, 0.0
        try:
            txt, emb = score_clip_for_text(
                path, text_prompt, n_keyframes,
                model=model, preprocess=preprocess, tokenizer=tokenizer
            )
            aes = aesthetic_score(path)
            motion = motion_energy_score(path)
            # Motion match: penalize clips whose energy is very different from reference
            motion_match = 1.0 - abs(motion - ref_motion_energy)
            final = 0.55 * txt + 0.20 * aes + 0.25 * motion_match
        except Exception as e:
            logger.warning("Enhanced scoring failed for %s: %s", path, e)

        text_scores[path] = final
        clip_embeddings[path] = emb
        logger.debug("Enhanced score=%.3f (txt=%.3f, aes=%.3f, motion_match=%.3f) for %s",
                     final, txt, aes, motion_match, os.path.basename(path))

        if progress_callback:
            progress_callback(i + 1, total)

    return text_scores, clip_embeddings
