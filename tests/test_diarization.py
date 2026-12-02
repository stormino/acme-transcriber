from types import SimpleNamespace

from trascrivi.diarization import (
    DiarizationOptions,
    annotation_to_turns,
    gated_help,
    gated_models,
    token_kwargs,
)


class FakeAnnotation:
    def __init__(self, tracks):
        self.tracks = tracks

    def itertracks(self, yield_label=False):
        for start, end, label in self.tracks:
            yield SimpleNamespace(start=start, end=end), "_", label


TRACKS = [(5.0, 9.0, "SPEAKER_01"), (0.0, 4.5, "SPEAKER_00")]


def test_turns_from_pyannote3_annotation():
    turns = annotation_to_turns(FakeAnnotation(TRACKS))
    assert [(t.start, t.speaker) for t in turns] == [(0.0, "SPEAKER_00"), (5.0, "SPEAKER_01")]


def test_turns_from_pyannote4_output():
    output = SimpleNamespace(speaker_diarization=FakeAnnotation(TRACKS))
    assert len(annotation_to_turns(output)) == 2


def test_token_kwargs_by_version():
    assert token_kwargs("t", 3) == {"use_auth_token": "t"}
    assert token_kwargs("t", 4) == {"token": "t"}


def test_call_kwargs_skip_none():
    assert DiarizationOptions(min_speakers=2).call_kwargs() == {"min_speakers": 2}


def test_gated_models_by_version():
    default = "pyannote/speaker-diarization-3.1"
    assert gated_models(default, 3) == [default, "pyannote/segmentation-3.0"]
    assert gated_models(default, 4) == [
        default,
        "pyannote/segmentation-3.0",
        "pyannote/speaker-diarization-community-1",
    ]
    community = "pyannote/speaker-diarization-community-1"
    assert gated_models(community, 4) == [community]
    assert "speaker-diarization-community-1" in gated_help(default, 4)
