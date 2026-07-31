"""
instruction_parser.py
─────────────────────
Parses natural language text instructions into structured EditOperations.

Supports:
  - Text overlays: 'add text "Hello" at 0:02'
  - Speed changes: 'make clip 3 slow motion', 'speed up'
  - Zoom changes: 'more zoom', 'add zoom on her face'
  - Color changes: 'make it warmer', 'darker'
  - Duration: 'make it shorter', 'add more clips'
  - Refinements: 'change text to "New text"'
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class EditOperation:
    """A single parsed edit operation."""
    op_type: str                          # operation type string
    params: Dict[str, Any] = field(default_factory=dict)
    raw_text: str = ""

    # ── op_type values ─────────────────────────────────
    # 'add_text'        → params: {text, time_sec, duration_sec, position}
    # 'update_text'     → params: {text, index}  (update existing text)
    # 'remove_text'     → params: {index}
    # 'slow_motion'     → params: {clip_index, speed}  (speed < 1)
    # 'speed_up'        → params: {clip_index, speed}  (speed > 1)
    # 'freeze_frame'    → params: {clip_index, duration_sec}
    # 'add_zoom'        → params: {direction, strength, clip_index}
    # 'remove_zoom'     → params: {clip_index}
    # 'adjust_color'    → params: {property, direction}  e.g. {warmer, brighter}
    # 'add_clips'       → params: {count}
    # 'remove_clip'     → params: {clip_index}
    # 'shorten'         → params: {}
    # 'lengthen'        → params: {}
    # 'unknown'         → params: {raw}


def _parse_time(s: str) -> float:
    """
    Parse a time string like '0:02', '1:30', '45s', '45' into seconds.
    """
    s = s.strip()
    if ":" in s:
        parts = s.split(":")
        try:
            if len(parts) == 2:
                return int(parts[0]) * 60 + float(parts[1])
            elif len(parts) == 3:
                return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        except ValueError:
            pass
    s = s.rstrip("s").strip()
    try:
        return float(s)
    except ValueError:
        return 0.0


def _parse_clip_index(s: Optional[str]) -> Optional[int]:
    """Parse '3', 'third', 'last' etc. to 0-based index."""
    if s is None:
        return None
    ordinals = {
        "first": 0, "second": 1, "third": 2, "fourth": 3,
        "fifth": 4, "sixth": 5, "seventh": 6, "eighth": 7,
        "last": -1,
    }
    s = s.strip().lower()
    if s in ordinals:
        return ordinals[s]
    try:
        return int(s) - 1   # user says "clip 3" → index 2
    except ValueError:
        return None


# ── Rule patterns (regex → parser function) ──────────────────────────────────

def _try_add_text(text: str) -> Optional[EditOperation]:
    patterns = [
        r"add(?:ing)? text ['\"](.+?)['\"](?:\s+at\s+(\S+))?",
        r"(?:put|place|insert) text ['\"](.+?)['\"](?:\s+at\s+(\S+))?",
        r"show text ['\"](.+?)['\"](?:\s+at\s+(\S+))?",
        r"text ['\"](.+?)['\"] at (\S+)",
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            content = m.group(1)
            time_str = m.group(2) if m.lastindex >= 2 and m.group(2) else "0"
            return EditOperation(
                op_type="add_text",
                params={
                    "text": content,
                    "time_sec": _parse_time(time_str),
                    "duration_sec": 3.0,
                    "position": "center",
                },
                raw_text=text,
            )
    return None


def _try_update_text(text: str) -> Optional[EditOperation]:
    patterns = [
        r"change (?:the )?text to ['\"](.+?)['\"]?",
        r"update (?:the )?text to ['\"](.+?)['\"]?",
        r"replace (?:the )?text (?:with|to) ['\"](.+?)['\"]?",
        r"text should (?:say|be) ['\"](.+?)['\"]?",
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return EditOperation(
                op_type="update_text",
                params={"text": m.group(1), "index": 0},
                raw_text=text,
            )
    return None


def _try_slow_motion(text: str) -> Optional[EditOperation]:
    patterns = [
        r"(?:make|set)(?:\s+clip\s+(\S+))? (?:in )?slow.?mo(?:tion)?",
        r"slow.?mo(?:tion)?(?:\s+(?:clip|on clip)\s+(\S+))?",
        r"slow(?:\s+down)?(?:\s+clip\s+(\S+))?",
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            # Try to extract speed multiplier
            speed_m = re.search(r"(\d+(?:\.\d+)?)\s*x", text, re.IGNORECASE)
            speed = float(speed_m.group(1)) if speed_m else 0.4
            speed = max(0.1, speed)  # guard against speed=0 division-by-zero
            if speed > 1.0:
                speed = 1.0 / speed   # '2x slow' means 0.5 speed

            clip_str = m.group(1) if (m.lastindex is not None and m.lastindex >= 1) else None
            return EditOperation(
                op_type="slow_motion",
                params={
                    "clip_index": _parse_clip_index(clip_str),
                    "speed": speed,
                },
                raw_text=text,
            )
    return None


def _try_speed_up(text: str) -> Optional[EditOperation]:
    patterns = [
        r"speed\s+up(?:\s+clip\s+(\S+))?",
        r"faster(?:\s+clip\s+(\S+))?",
        r"(\d+(?:\.\d+)?)x\s+speed(?:\s+clip\s+(\S+))?",
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            speed_m = re.search(r"(\d+(?:\.\d+)?)\s*x", text, re.IGNORECASE)
            speed = float(speed_m.group(1)) if speed_m else 2.0
            clip_m = re.search(r"clip\s+(\S+)", text, re.IGNORECASE)
            return EditOperation(
                op_type="speed_up",
                params={
                    "clip_index": _parse_clip_index(
                        clip_m.group(1) if clip_m else None
                    ),
                    "speed": speed,
                },
                raw_text=text,
            )
    return None


def _try_zoom(text: str) -> Optional[EditOperation]:
    if re.search(r"(?:more|add|increase|bigger)\s+zoom", text, re.IGNORECASE):
        return EditOperation(
            op_type="add_zoom",
            params={"direction": "in", "strength": 0.2, "clip_index": None},
            raw_text=text,
        )
    if re.search(r"(?:less|remove|no|decrease)\s+zoom", text, re.IGNORECASE):
        return EditOperation(
            op_type="remove_zoom",
            params={"clip_index": None},
            raw_text=text,
        )
    m = re.search(r"zoom\s+(in|out)(?:\s+on\s+(.+))?", text, re.IGNORECASE)
    if m:
        return EditOperation(
            op_type="add_zoom",
            params={
                "direction": m.group(1).lower(),
                "strength": 0.15,
                "target": m.group(2) if m.lastindex >= 2 else None,
                "clip_index": None,
            },
            raw_text=text,
        )
    return None


def _try_color(text: str) -> Optional[EditOperation]:
    mapping = {
        r"warm(?:er)?": ("warmth", "increase"),
        r"cool(?:er)?":  ("warmth", "decrease"),
        r"bright(?:er)?": ("brightness", "increase"),
        r"dark(?:er)?":   ("brightness", "decrease"),
        r"more\s+saturat": ("saturation", "increase"),
        r"less\s+saturat":  ("saturation", "decrease"),
        r"more\s+contrast": ("contrast", "increase"),
        r"less\s+contrast":  ("contrast", "decrease"),
    }
    for pat, (prop, direction) in mapping.items():
        if re.search(pat, text, re.IGNORECASE):
            return EditOperation(
                op_type="adjust_color",
                params={"property": prop, "direction": direction},
                raw_text=text,
            )
    return None


def _try_duration(text: str) -> Optional[EditOperation]:
    if re.search(r"(?:make|more|add)(?:\s+it)?(?:\s+more)?\s+(?:clip|longer|more clips|extend)", text, re.IGNORECASE):
        return EditOperation(op_type="lengthen", params={}, raw_text=text)
    if re.search(r"(?:make)?(?:\s+it)?\s+shorter|fewer clips|remove clips|trim", text, re.IGNORECASE):
        return EditOperation(op_type="shorten", params={}, raw_text=text)
    return None


def _try_remove_clip(text: str) -> Optional[EditOperation]:
    m = re.search(r"remove\s+clip\s+(\S+)", text, re.IGNORECASE)
    if m:
        return EditOperation(
            op_type="remove_clip",
            params={"clip_index": _parse_clip_index(m.group(1))},
            raw_text=text,
        )
    return None


_PARSERS = [
    _try_add_text,
    _try_update_text,
    _try_slow_motion,
    _try_speed_up,
    _try_zoom,
    _try_color,
    _try_duration,
    _try_remove_clip,
]


def parse_instructions(text: str) -> List[EditOperation]:
    """
    Parse a block of natural language instructions into EditOperations.

    Each line is parsed independently. Lines that match no pattern
    return an 'unknown' operation (preserved for logging).

    Args:
        text: Multi-line instruction string from the user.

    Returns:
        List of EditOperation objects.
    """
    ops: List[EditOperation] = []
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]

    for line in lines:
        matched = False
        for parser_fn in _PARSERS:
            try:
                op = parser_fn(line)
            except Exception as e:
                logger.warning("Parser %s failed on line %r: %s", parser_fn.__name__, line, e)
                op = None
            if op is not None:
                ops.append(op)
                matched = True
                break
        if not matched:
            ops.append(EditOperation(
                op_type="unknown",
                params={"raw": line},
                raw_text=line,
            ))

    return ops
