from types import SimpleNamespace

import numpy as np

from trascrivi.asr import AsrOptions, compute_type_for, transcribe


class FakeModel:
    def __init__(self):
        self.kwargs = None

    def transcribe(self, audio, **kwargs):
        self.kwargs = kwargs
        w = lambda s, e, t: SimpleNamespace(start=s, end=e, word=t)  # noqa: E731
        segments = [
            SimpleNamespace(end=2.0, words=[w(0.0, 0.5, " Buongiorno"), w(0.6, 1.0, " a")]),
            SimpleNamespace(end=4.0, words=[w(1.1, 1.8, " tutti.")]),
        ]
        info = SimpleNamespace(language="it", language_probability=0.99, duration=4.0)
        return iter(segments), info


def test_transcribe_passes_options_and_collects_words():
    model = FakeModel()
    opts = AsrOptions(initial_prompt="Riunione ACME", hotwords="ACME", language=None)
    words, lang = transcribe(model, np.zeros(16000 * 4, dtype=np.float32), opts)
    assert lang == "it"
    assert [w.text for w in words] == [" Buongiorno", " a", " tutti."]
    assert model.kwargs["word_timestamps"] is True
    assert model.kwargs["vad_filter"] is True
    assert model.kwargs["condition_on_previous_text"] is False
    assert model.kwargs["initial_prompt"] == "Riunione ACME"
    assert model.kwargs["hotwords"] == "ACME"


def test_compute_type():
    assert compute_type_for("cuda") == "float16"
    assert compute_type_for("cpu") == "int8"
