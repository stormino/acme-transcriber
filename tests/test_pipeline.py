import json
from dataclasses import replace

import numpy as np
import pytest

from trascrivi.asr import AsrOptions
from trascrivi.audio import CLEAN_FILTER
from trascrivi.diarization import DiarizationOptions
from trascrivi.models import Turn, Word
from trascrivi.pipeline import Config, process_file


class FakeEngines:
    def __init__(self):
        self.asr_calls = 0
        self.diar_calls = 0

    def transcribe(self, audio):
        self.asr_calls += 1
        return [
            Word(0.0, 0.5, " Buongiorno."),
            Word(5.0, 5.5, " Salve."),
            Word(6.0, 6.4, " Ciao."),
        ], "it"

    def diarize(self, audio):
        self.diar_calls += 1
        return [Turn(0, 1, "SPEAKER_01"), Turn(4.8, 5.8, "SPEAKER_00"), Turn(5.9, 7, "SPEAKER_01")]


class FakeDecode:
    def __init__(self):
        self.calls = []

    def __call__(self, path, filters=None):
        self.calls.append(filters)
        return np.zeros(16000 * 8, dtype=np.float32)


@pytest.fixture
def audio_file(tmp_path):
    f = tmp_path / "in" / "meeting.m4a"
    f.parent.mkdir()
    f.write_bytes(b"fake audio")
    return f


def run(audio_file, cfg, engines, decode=None):
    return process_file(audio_file, cfg, engines, decode=decode or FakeDecode())


def test_full_run_writes_outputs_and_cache(audio_file, tmp_path):
    cfg = Config(output_dir=tmp_path / "out", formats=("txt", "json"), names=["Anna", "Bruno"])
    engines = FakeEngines()
    written = run(audio_file, cfg, engines)
    assert [p.name for p in written] == ["meeting.txt", "meeting.json"]
    txt = (tmp_path / "out" / "meeting.txt").read_text()
    assert "[00:00:00] Anna\nBuongiorno." in txt
    assert "[00:00:05] Bruno\nSalve." in txt
    assert "[00:00:06] Anna\nCiao." in txt
    assert (tmp_path / "out" / "meeting.trascrivi.json").is_file()


def test_single_decode_without_clean(audio_file, tmp_path):
    decode = FakeDecode()
    run(audio_file, Config(output_dir=tmp_path, formats=("txt",)), FakeEngines(), decode)
    assert decode.calls == [None]


def test_clean_only_for_whisper(audio_file, tmp_path):
    decode = FakeDecode()
    run(
        audio_file, Config(output_dir=tmp_path, formats=("txt",), clean=True), FakeEngines(), decode
    )
    assert decode.calls == [CLEAN_FILTER, None]


def test_cache_reuse_and_selective_invalidation(audio_file, tmp_path):
    cfg = Config(output_dir=tmp_path, formats=("txt",))
    engines = FakeEngines()
    run(audio_file, cfg, engines)
    assert (engines.asr_calls, engines.diar_calls) == (1, 1)

    # Presentation-only changes: nothing recomputed, no decoding at all.
    decode = FakeDecode()
    run(audio_file, replace(cfg, names=["X"], max_gap=0.1, title="T"), engines, decode)
    assert (engines.asr_calls, engines.diar_calls) == (1, 1)
    assert decode.calls == []
    assert "[00:00:00] X" in (tmp_path / "meeting.txt").read_text()

    # ASR option changed: only Whisper re-runs.
    run(audio_file, replace(cfg, asr=AsrOptions(initial_prompt="ACME")), engines)
    assert (engines.asr_calls, engines.diar_calls) == (2, 1)

    # Diarization option changed: only pyannote re-runs (on the cached ASR).
    cfg2 = replace(
        cfg, asr=AsrOptions(initial_prompt="ACME"), diarization=DiarizationOptions(num_speakers=2)
    )
    run(audio_file, cfg2, engines)
    assert (engines.asr_calls, engines.diar_calls) == (2, 2)

    # --force recomputes everything.
    run(audio_file, replace(cfg2, force=True), engines)
    assert (engines.asr_calls, engines.diar_calls) == (3, 3)


def test_input_change_invalidates_cache(audio_file, tmp_path):
    cfg = Config(output_dir=tmp_path, formats=("txt",))
    engines = FakeEngines()
    run(audio_file, cfg, engines)
    audio_file.write_bytes(b"different, longer audio content")
    run(audio_file, cfg, engines)
    assert engines.asr_calls == 2


def test_no_diarize(audio_file, tmp_path):
    engines = FakeEngines()
    run(audio_file, Config(output_dir=tmp_path, formats=("json",), diarization=None), engines)
    assert engines.diar_calls == 0
    data = json.loads((tmp_path / "meeting.json").read_text())
    assert data["speakers"] == []
    assert all(p["speaker"] is None for p in data["paragraphs"])


def test_outputs_default_next_to_input(audio_file):
    written = run(audio_file, Config(formats=("srt",)), FakeEngines())
    assert written == [audio_file.with_suffix(".srt")]
