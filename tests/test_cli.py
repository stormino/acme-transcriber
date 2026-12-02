import subprocess
import sys

import pytest

from trascrivi.cli import build_parser, config_from_args, main, parse_formats, parse_names


def cfg(*argv):
    parser = build_parser()
    return config_from_args(parser.parse_args(["x.wav", *argv]), parser)


def test_defaults(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    c = cfg()
    assert c.asr.model == "large-v3"
    assert c.asr.language == "it"
    assert c.asr.condition_on_previous_text is False
    assert c.diarization.model == "pyannote/speaker-diarization-3.1"
    assert c.formats == ["pdf"]
    assert c.hf_token is None


def test_options_mapping(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_env")
    prompt = tmp_path / "p.txt"
    prompt.write_text("Glossario: ACME, Rossi.\n", encoding="utf-8")
    c = cfg(
        "--language",
        "auto",
        "--prompt-file",
        str(prompt),
        "--hotwords",
        "ACME",
        "--context",
        "--clean",
        "--speakers",
        "3",
        "--names",
        "Anna, Bruno",
        "--formats",
        "pdf,SRT,pdf",
        "--no-diarize",
    )
    assert c.asr.language is None
    assert c.asr.initial_prompt == "Glossario: ACME, Rossi."
    assert c.asr.hotwords == "ACME"
    assert c.asr.condition_on_previous_text is True
    assert c.clean is True
    assert c.diarization is None
    assert c.names == ["Anna", "Bruno"]
    assert c.formats == ["pdf", "srt"]
    assert c.hf_token == "hf_env"
    assert cfg("--hf-token", "hf_cli").hf_token == "hf_cli"


@pytest.mark.parametrize(
    "argv",
    [
        ["--speakers", "2", "--min-speakers", "1"],
        ["--min-speakers", "3", "--max-speakers", "2"],
        ["--formats", "docx"],
        ["--speakers", "0"],
        ["--prompt", "a", "--prompt-file", "b"],
    ],
)
def test_invalid_combinations(argv):
    with pytest.raises(SystemExit) as exc:
        cfg(*argv)
    assert exc.value.code == 2


def test_parse_helpers():
    assert parse_formats(" txt , json ") == ["txt", "json"]
    assert parse_names(None) == []


def test_missing_input_file(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main([str(tmp_path / "nope.wav")])
    assert exc.value.code == 2


def test_duplicate_output_names_rejected(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    for d in ("a", "b"):
        (tmp_path / d / "rec.wav").write_bytes(b"x")
    with pytest.raises(SystemExit):
        main(
            [
                str(tmp_path / "a" / "rec.wav"),
                str(tmp_path / "b" / "rec.wav"),
                "-o",
                str(tmp_path / "out"),
            ]
        )


def test_help_does_not_import_heavy_modules():
    code = (
        "import sys, contextlib, io\n"
        "from trascrivi.cli import main\n"
        "with contextlib.redirect_stdout(io.StringIO()), contextlib.suppress(SystemExit):\n"
        "    main(['--help'])\n"
        "heavy = {'torch', 'faster_whisper', 'pyannote', 'ctranslate2', 'numpy', 'reportlab'}\n"
        "loaded = heavy & {m.split('.')[0] for m in sys.modules}\n"
        "assert not loaded, loaded\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
