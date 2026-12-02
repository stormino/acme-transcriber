"""Audio decoding through ffmpeg, streamed over a pipe (no temporary files)."""

from __future__ import annotations

import shutil
import subprocess
import threading
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

SAMPLE_RATE = 16_000

#: Applied only to the audio fed to Whisper when ``--clean`` is used: removes rumble
#: and hiss, denoises and normalises loudness. Diarization always gets the original.
CLEAN_FILTER = "highpass=f=80,lowpass=f=8000,afftdn=nf=-25,loudnorm"

_CHUNK = 1 << 20  # 1 MiB


class AudioError(RuntimeError):
    pass


def ffmpeg_command(
    path: Path, sample_rate: int = SAMPLE_RATE, filters: str | None = None
) -> list[str]:
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
    ]
    if filters:
        cmd += ["-af", filters]
    cmd += ["-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"]
    return cmd


def decode(path: Path, sample_rate: int = SAMPLE_RATE, filters: str | None = None) -> np.ndarray:
    """Decode any ffmpeg-readable audio/video file to mono float32 PCM.

    The PCM stream is read from ffmpeg's stdout into a growable buffer; the
    returned array is writable (``torch.from_numpy`` can use it without copying).
    """
    import numpy as np

    if shutil.which("ffmpeg") is None:
        raise AudioError("ffmpeg not found in PATH: install it (e.g. 'apt install ffmpeg').")
    if not path.is_file():
        raise AudioError(f"input file not found: {path}")

    proc = subprocess.Popen(
        ffmpeg_command(path, sample_rate, filters),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None and proc.stderr is not None

    # Drain stderr concurrently so ffmpeg can never block on a full pipe.
    stderr_chunks: list[bytes] = []
    stderr_reader = threading.Thread(
        target=lambda: stderr_chunks.append(proc.stderr.read()),  # type: ignore[union-attr]
        daemon=True,
    )
    stderr_reader.start()

    buffer = bytearray()
    while chunk := proc.stdout.read(_CHUNK):
        buffer += chunk
    returncode = proc.wait()
    stderr_reader.join()

    if returncode != 0:
        detail = b"".join(stderr_chunks).decode(errors="replace").strip()
        raise AudioError(f"ffmpeg failed on {path} (exit {returncode}): {detail}")

    usable = len(buffer) - len(buffer) % 4
    if usable == 0:
        raise AudioError(f"no audio stream decoded from {path}")
    del buffer[usable:]
    return np.frombuffer(buffer, dtype=np.float32)


def duration_of(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> float:
    return len(audio) / sample_rate
