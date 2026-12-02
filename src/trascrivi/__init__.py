"""trascrivi: local transcription with speaker diarization and PDF output."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("trascrivi")
except PackageNotFoundError:  # running from a source tree without installation
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
