"""Timestamp formatting helpers."""

from __future__ import annotations


def format_hms(seconds: float) -> str:
    """``hh:mm:ss`` (truncated to the second, hours may exceed 99)."""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_srt(seconds: float) -> str:
    """SRT timestamp ``hh:mm:ss,mmm`` (rounded to the millisecond)."""
    millis = max(0, round(seconds * 1000))
    hours, rem = divmod(millis, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def format_elapsed(seconds: float) -> str:
    """Compact human duration such as ``1h02m`` or ``4m05s`` or ``12s``."""
    total = max(0, round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"
