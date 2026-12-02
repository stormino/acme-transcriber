"""Speaker diarization with pyannote.audio (imported lazily).

Supports both pyannote 3.x and 4.x:

* 3.x: ``Pipeline.from_pretrained(..., use_auth_token=...)`` returns an ``Annotation``;
* 4.x: ``Pipeline.from_pretrained(..., token=...)`` returns a ``DiarizeOutput`` whose
  ``.speaker_diarization`` attribute is the ``Annotation``.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

from trascrivi.audio import SAMPLE_RATE
from trascrivi.models import Turn

if TYPE_CHECKING:
    import numpy as np

log = logging.getLogger(__name__)

DEFAULT_DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"

#: pyannote 4.x always loads the PLDA weights from this repository, even when the
#: requested pipeline is speaker-diarization-3.1, so its conditions must be accepted too.
PYANNOTE4_SHARED_MODEL = "pyannote/speaker-diarization-community-1"

GATED_HELP = """\
Could not load the diarization pipeline '{model}'.
pyannote models are gated on Hugging Face. To use them:
  1. create a free account on https://huggingface.co and a read token at
     https://huggingface.co/settings/tokens
  2. open these pages and accept the conditions (form at the top of each model page,
     "Agree and access repository"):
{pages}
  3. pass the token with --hf-token or the HF_TOKEN environment variable
Or run with --no-diarize to skip speaker recognition."""


def gated_models(model: str, major: int) -> list[str]:
    """Hugging Face repositories whose conditions must be accepted for ``model``."""
    models = [model]
    if model == DEFAULT_DIARIZATION_MODEL:
        models.append("pyannote/segmentation-3.0")
    if major >= 4 and PYANNOTE4_SHARED_MODEL not in models:
        models.append(PYANNOTE4_SHARED_MODEL)
    return models


def gated_help(model: str, major: int) -> str:
    pages = "\n".join(f"     - https://huggingface.co/{m}" for m in gated_models(model, major))
    return GATED_HELP.format(model=model, pages=pages)


class DiarizationError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class DiarizationOptions:
    model: str = DEFAULT_DIARIZATION_MODEL
    num_speakers: int | None = None
    min_speakers: int | None = None
    max_speakers: int | None = None

    def cache_key(self) -> dict[str, Any]:
        return asdict(self)

    def call_kwargs(self) -> dict[str, int]:
        keys = ("num_speakers", "min_speakers", "max_speakers")
        return {k: v for k in keys if (v := getattr(self, k)) is not None}


def pyannote_major_version() -> int:
    try:
        return int(version("pyannote.audio").split(".")[0])
    except (PackageNotFoundError, ValueError):
        return 4


def token_kwargs(token: str | None, major: int) -> dict[str, str | None]:
    return {"token": token} if major >= 4 else {"use_auth_token": token}


def load_pipeline(model: str, token: str | None, device: str) -> Any:
    try:
        from pyannote.audio import Pipeline
    except ImportError as exc:  # pragma: no cover
        raise DiarizationError("pyannote.audio is not installed") from exc

    major = pyannote_major_version()
    log.info("Loading diarization pipeline '%s' (pyannote %d.x)", model, major)
    try:
        try:
            pipeline = Pipeline.from_pretrained(model, **token_kwargs(token, major))
        except TypeError:  # version detection fooled: try the other spelling
            pipeline = Pipeline.from_pretrained(
                model, **token_kwargs(token, 3 if major >= 4 else 4)
            )
    except Exception as exc:
        raise DiarizationError(f"{gated_help(model, major)}\n\nCause: {exc}") from exc
    if pipeline is None:
        raise DiarizationError(gated_help(model, major))

    import torch

    if device == "cuda" and not torch.cuda.is_available():
        log.warning("CUDA requested but torch cannot see a GPU: diarization runs on CPU")
        device = "cpu"
    pipeline.to(torch.device(device))
    return pipeline


class _LogHook:
    """pyannote progress hook → log lines (step changes and every 25% of batches)."""

    def __init__(self) -> None:
        self._step: str | None = None
        self._last_quarter = -1

    def __call__(
        self, step_name: str, step_artifact: Any = None, *args: Any, **kwargs: Any
    ) -> None:
        total, completed = kwargs.get("total"), kwargs.get("completed")
        if step_name != self._step:
            self._step, self._last_quarter = step_name, -1
            log.info("Diarization: %s", step_name.replace("_", " "))
        if total and completed is not None:
            quarter = int(completed / total * 4)
            if quarter > self._last_quarter:
                self._last_quarter = quarter
                log.info("Diarization: %s %d%%", step_name, int(completed / total * 100))


def annotation_to_turns(output: Any) -> list[Turn]:
    """Extract sorted turns from a pyannote 3.x ``Annotation`` or 4.x ``DiarizeOutput``."""
    annotation = getattr(output, "speaker_diarization", output)
    turns = [
        Turn(float(segment.start), float(segment.end), str(label))
        for segment, _, label in annotation.itertracks(yield_label=True)
    ]
    turns.sort(key=lambda t: (t.start, t.end))
    return turns


def diarize(pipeline: Any, audio: np.ndarray, opts: DiarizationOptions) -> list[Turn]:
    import torch

    waveform = torch.from_numpy(audio).unsqueeze(0)  # (channel=1, time)
    output = pipeline(
        {"waveform": waveform, "sample_rate": SAMPLE_RATE},
        hook=_LogHook(),
        **opts.call_kwargs(),
    )
    turns = annotation_to_turns(output)
    log.info("Diarization done: %d turns, %d speakers", len(turns), len({t.speaker for t in turns}))
    return turns
