"""H.264 output of the render tools for whichever encoder this ffmpeg was built with."""

from __future__ import annotations

import subprocess


def h264_args(crf: int | None = None, encoders: str | None = None) -> list[str]:
    """ffmpeg's encoder arguments: libx264 (quality ``crf``), else OpenH264 (conda's and other LGPL builds have no
    libx264), which has no crf and gets a fixed bitrate."""
    if encoders is None:
        encoders = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    names = {f[1] for f in (ln.split() for ln in encoders.splitlines()) if len(f) > 1}
    if "libx264" not in names and "libopenh264" in names:
        return ["-vcodec", "libopenh264", "-b:v", "6M"]
    return ["-vcodec", "libx264"] + ([] if crf is None else ["-crf", str(crf)])
