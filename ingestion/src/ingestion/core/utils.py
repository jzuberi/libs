"""Shared pure helpers, duplicated across YT / Web / Earnings.

Only the pure ones live here. download_stream / download_mp3
differ between YT and Web (YouTube detection, yt-dlp flags)
and stay in their own files until that difference is settled.
"""
import re


def url_id(url: str) -> str:
    """Stable 16-char id for a URL (sha256 hexdigest[:16]).
    Same as dense16 in logs.py; kept under this name because
    the subclasses already call it url_id.
    """
    import hashlib
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]


def sanitize_filename(name: str) -> str:
    """Make a safe deterministic filename."""
    return re.sub(r"[^\w\-]+", "_", name).strip("_")
