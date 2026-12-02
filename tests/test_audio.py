import shutil
import subprocess

import numpy as np
import pytest

from trascrivi.audio import CLEAN_FILTER, AudioError, decode, duration_of, ffmpeg_command

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def test_ffmpeg_command_streams_to_stdout(tmp_path):
    cmd = ffmpeg_command(tmp_path / "a.mp3", filters=CLEAN_FILTER)
    assert cmd[-1] == "pipe:1"
    assert cmd[cmd.index("-af") + 1] == CLEAN_FILTER
    assert "-af" not in ffmpeg_command(tmp_path / "a.mp3")


def test_missing_file(tmp_path):
    with pytest.raises(AudioError):
        decode(tmp_path / "missing.wav")


@needs_ffmpeg
@pytest.mark.parametrize("filters", [None, CLEAN_FILTER])
def test_decode_stereo_44k_to_mono_16k(tmp_path, filters):
    src = tmp_path / "tone.ogg"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2",
            "-ac",
            "2",
            "-ar",
            "44100",
            str(src),
        ],
        check=True,
    )
    audio = decode(src, filters=filters)
    assert audio.dtype == np.float32
    assert audio.flags.writeable
    assert duration_of(audio) == pytest.approx(2.0, abs=0.05)
    assert 0.05 < float(np.abs(audio).max()) <= 1.5


@needs_ffmpeg
def test_decode_garbage_raises(tmp_path):
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not audio at all")
    with pytest.raises(AudioError):
        decode(bad)
