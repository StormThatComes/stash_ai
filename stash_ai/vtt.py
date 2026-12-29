"""WebVTT sprite cue parsing helpers."""
from __future__ import annotations

import re

from stash_ai.domain import Cue


TIMESTAMP_RE = re.compile(r"(?:(\d{2,}):)?(\d{2}):(\d{2})[.,](\d{3})")
RECT_RE = re.compile(r"(.*?)#xywh=(?:pixel:)?(\d+),(\d+),(\d+),(\d+)")


def timestamp_seconds(value: str) -> float:
    match = TIMESTAMP_RE.fullmatch(value)
    if not match:
        raise ValueError(f"Invalid VTT timestamp: {value!r}")
    hours, minutes, seconds, milliseconds = match.groups()
    if int(minutes) >= 60 or int(seconds) >= 60:
        raise ValueError(f"Invalid VTT timestamp: {value!r}")
    return int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds) + int(milliseconds) / 1000

def format_time(seconds: float) -> str:
    milliseconds = round(seconds * 1000)
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    whole_seconds, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d}.{milliseconds:03d}"

def parse_vtt_cues(vtt_text: str) -> list[Cue]:
    """Keep timing and image identity, including reused rectangles at new times."""
    text = vtt_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    cues: list[Cue] = []
    seen: set[Cue] = set()
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines or re.match(r"^NOTE(?:\s|$)", lines[0]) or lines[0] in ('STYLE', 'REGION'):
            continue
        timing_lines = [i for i, line in enumerate(lines) if "-->" in line]
        if not timing_lines:
            # Headers, metadata and comments can appear among valid cues. A
            # thumbnail or broken timing line is never safe to ignore as metadata.
            start_line = 1 if re.match(r"^WEBVTT(?:\s|$)", lines[0]) else 0
            if any('#xywh=' in line or TIMESTAMP_RE.match(line) for line in lines[start_line:]):
                raise ValueError("Malformed VTT: sprite cue has no valid timing line.")
            continue
        if len(timing_lines) != 1:
            raise ValueError("Malformed VTT: expected one timing line per cue.")
        i = timing_lines[0]
        if i > 1 and any('#xywh=' in line or TIMESTAMP_RE.match(line) for line in lines[:i]):
            raise ValueError("Malformed VTT: unexpected sprite data before cue timing.")
        timing = re.fullmatch(r"(\S+)\s+-->\s+(\S+)(?:\s+.*)?", lines[i])
        if not timing:
            raise ValueError("Malformed VTT cue timing.")
        start, end = map(timestamp_seconds, timing.groups())
        if end <= start:
            raise ValueError("VTT cue end must be after its start.")
        # Do not filter away malformed thumbnail lines next to a valid one.
        # A partial parse would silently renumber every subsequent observation.
        payload = lines[i + 1] if i + 2 == len(lines) else ''
        match = RECT_RE.fullmatch(payload) if payload.count('#xywh=') == 1 else None
        if not match:
            raise ValueError("VTT cue is missing a single valid sprite rectangle.")
        image, *coordinates = match.groups()
        if not image.strip():
            raise ValueError('VTT thumbnail requires a nonempty sprite image reference; regenerate Stash sprites.')
        rect = tuple(map(int, coordinates))
        if rect[2] == 0 or rect[3] == 0:
            raise ValueError("VTT contains a zero-sized thumbnail.")
        cue = Cue(start, end, image, rect)
        if cue not in seen:
            cues.append(cue)
            seen.add(cue)
    cues.sort(key=lambda cue: (cue.start, cue.end, cue.image, cue.rect))
    if not cues:
        raise ValueError("No timestamped sprite thumbnails in VTT; generate Stash sprites first.")
    if any(b.start < a.end - 0.001 for a, b in zip(cues, cues[1:])):
        raise ValueError("Overlapping VTT thumbnail cues are ambiguous; regenerate the sprite.")
    return cues
