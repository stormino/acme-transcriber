"""Command line interface.

Only the standard library and lightweight project modules are imported at module
level: torch, faster-whisper and pyannote are loaded lazily, so ``--help`` is
instant.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path

from trascrivi import __version__
from trascrivi.asr import CPU_SUGGESTED_MODEL, DEFAULT_MODEL, AsrOptions
from trascrivi.diarization import DEFAULT_DIARIZATION_MODEL, DiarizationOptions
from trascrivi.exporters import FORMATS
from trascrivi.layout import DEFAULT_MAX_GAP
from trascrivi.pipeline import Config, LocalEngines, output_dir_for, process_file

log = logging.getLogger("trascrivi")

EPILOG = f"""\
examples:
  trascrivi meeting.m4a
  trascrivi interview.mp4 --speakers 2 --names "Anna,Marco" --formats pdf,srt
  trascrivi lecture.mp3 --model {CPU_SUGGESTED_MODEL} --no-diarize --prompt-file glossary.txt

Re-running on the same file reuses the cached transcription
(<name>.trascrivi.json): changing only --names, --title, --max-gap or --formats
regenerates the outputs in seconds. Use --force to start over.
"""


def _positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return n


def _non_negative_float(value: str) -> float:
    x = float(value)
    if x < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return x


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="trascrivi",
        description="Transcribe long recordings locally with speaker diarization, "
        "timestamps and PDF output. Audio never leaves your machine.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        metavar="FILE",
        help="audio or video files (any format ffmpeg can read)",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")

    t = p.add_argument_group("transcription")
    t.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Whisper model name or path (default: {DEFAULT_MODEL}; "
        f"on CPU consider {CPU_SUGGESTED_MODEL})",
    )
    t.add_argument(
        "--language", default="it", help="language code, or 'auto' to detect it (default: it)"
    )
    t.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="compute device; float16 on cuda, int8 on cpu (default: auto)",
    )
    t.add_argument(
        "--beam-size", type=_positive_int, default=5, help="beam search width (default: 5)"
    )
    prompt = t.add_mutually_exclusive_group()
    prompt.add_argument(
        "--prompt", help="context for Whisper: topic, names, acronyms spelled correctly"
    )
    prompt.add_argument("--prompt-file", type=Path, help="read --prompt from a UTF-8 file")
    t.add_argument("--hotwords", help="words/phrases Whisper should favour (faster-whisper)")
    t.add_argument(
        "--clean",
        action="store_true",
        help="denoise/normalise the audio fed to Whisper (diarization uses the original)",
    )
    t.add_argument(
        "--context",
        action="store_true",
        help="condition each window on the previous text (off by default: it can "
        "cause repetition loops on long recordings)",
    )

    d = p.add_argument_group("speaker diarization")
    d.add_argument("--no-diarize", action="store_true", help="skip speaker recognition")
    d.add_argument("--speakers", type=_positive_int, help="exact number of speakers")
    d.add_argument("--min-speakers", type=_positive_int, help="minimum number of speakers")
    d.add_argument("--max-speakers", type=_positive_int, help="maximum number of speakers")
    d.add_argument("--hf-token", help="Hugging Face token (default: $HF_TOKEN)")
    d.add_argument(
        "--diarization-model",
        default=DEFAULT_DIARIZATION_MODEL,
        help=f"pyannote pipeline (default: {DEFAULT_DIARIZATION_MODEL})",
    )

    o = p.add_argument_group("output")
    o.add_argument(
        "--names",
        help="comma-separated speaker names in order of first appearance, "
        'e.g. "Anna,Marco" (default: Speaker 1, Speaker 2, ...)',
    )
    o.add_argument(
        "--max-gap",
        type=_non_negative_float,
        default=DEFAULT_MAX_GAP,
        help=f"pause in seconds that starts a new paragraph (default: {DEFAULT_MAX_GAP:g})",
    )
    o.add_argument("--title", help="document title (default: file name)")
    o.add_argument(
        "-o", "--output-dir", type=Path, help="output directory (default: next to each input file)"
    )
    o.add_argument(
        "--formats",
        default="pdf",
        help=f"comma-separated output formats among {','.join(FORMATS)} (default: pdf)",
    )
    o.add_argument(
        "--force", action="store_true", help="ignore the cache and run Whisper and pyannote again"
    )
    return p


def parse_formats(value: str) -> list[str]:
    formats: list[str] = []
    for item in value.split(","):
        fmt = item.strip().lower()
        if not fmt:
            continue
        if fmt not in FORMATS:
            raise ValueError(f"unknown format '{fmt}' (choose among {', '.join(FORMATS)})")
        if fmt not in formats:
            formats.append(fmt)
    if not formats:
        raise ValueError("no output format selected")
    return formats


def parse_names(value: str | None) -> list[str]:
    return [n.strip() for n in value.split(",")] if value else []


def config_from_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> Config:
    if args.speakers and (args.min_speakers or args.max_speakers):
        parser.error("--speakers cannot be combined with --min-speakers/--max-speakers")
    if args.min_speakers and args.max_speakers and args.min_speakers > args.max_speakers:
        parser.error("--min-speakers must not exceed --max-speakers")
    try:
        formats = parse_formats(args.formats)
    except ValueError as exc:
        parser.error(str(exc))

    initial_prompt = args.prompt
    if args.prompt_file:
        try:
            initial_prompt = args.prompt_file.read_text(encoding="utf-8").strip()
        except OSError as exc:
            parser.error(f"cannot read --prompt-file: {exc}")
    language = args.language.strip().lower()

    asr = AsrOptions(
        model=args.model,
        language=None if language == "auto" else language,
        beam_size=args.beam_size,
        initial_prompt=initial_prompt or None,
        hotwords=args.hotwords or None,
        condition_on_previous_text=args.context,
    )
    diarization = None
    if not args.no_diarize:
        diarization = DiarizationOptions(
            model=args.diarization_model,
            num_speakers=args.speakers,
            min_speakers=args.min_speakers,
            max_speakers=args.max_speakers,
        )
    return Config(
        asr=asr,
        diarization=diarization,
        clean=args.clean,
        device=args.device,
        hf_token=args.hf_token
        or os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN"),
        names=parse_names(args.names),
        max_gap=args.max_gap,
        title=args.title,
        output_dir=args.output_dir,
        formats=formats,
        force=args.force,
    )


def setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    if not verbose:
        for noisy in (
            "faster_whisper",
            "pyannote",
            "speechbrain",
            "lightning",
            "httpx",
            "urllib3",
            "huggingface_hub",
            "matplotlib",
        ):
            logging.getLogger(noisy).setLevel(logging.WARNING)
        # torch/pyannote emit many harmless deprecation warnings
        warnings.filterwarnings("ignore", category=UserWarning)
        warnings.filterwarnings("ignore", category=FutureWarning)
        warnings.filterwarnings("ignore", category=DeprecationWarning)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(args.verbose)
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    cfg = config_from_args(args, parser)

    inputs: list[Path] = args.inputs
    missing = [str(p) for p in inputs if not p.is_file()]
    if missing:
        parser.error(f"file not found: {', '.join(missing)}")
    targets = [(output_dir_for(p, cfg).resolve(), p.stem) for p in inputs]
    if len(set(targets)) != len(targets):
        parser.error(
            "two inputs would write the same output files (same name and "
            "output directory): rename them or use different --output-dir"
        )

    engines = LocalEngines(cfg)
    failures = 0
    for i, path in enumerate(inputs, start=1):
        log.info("[%d/%d] %s", i, len(inputs), path)
        try:
            process_file(path, cfg, engines)
        except KeyboardInterrupt:
            log.error("Interrupted")
            return 130
        except Exception as exc:
            failures += 1
            if args.verbose:
                log.exception("Failed: %s", path)
            else:
                log.error("Failed: %s\n%s", path, exc)
    if failures:
        log.error("%d of %d file(s) failed", failures, len(inputs))
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
