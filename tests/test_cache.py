from trascrivi.cache import (
    AsrResult,
    CacheEntry,
    DiarizationResult,
    file_fingerprint,
    load_cache,
    options_hash,
    save_cache,
)
from trascrivi.models import Turn, Word


def test_options_hash_is_stable_and_sensitive():
    a = options_hash({"model": "large-v3", "prompt": "ACME", "beam": 5})
    assert a == options_hash({"beam": 5, "prompt": "ACME", "model": "large-v3"})
    assert a != options_hash({"beam": 5, "prompt": "Acme", "model": "large-v3"})


def test_roundtrip(tmp_path):
    path = tmp_path / "x.trascrivi.json"
    entry = CacheEntry(
        asr=AsrResult("h1", "it", 12.5, [Word(0.1234, 0.5, " ciao"), Word(0.6, 1.0, " è")]),
        diarization=DiarizationResult("h2", [Turn(0, 1.0, "SPEAKER_00")]),
    )
    save_cache(path, entry, "x.wav")
    loaded = load_cache(path)
    assert loaded.asr.hash == "h1"
    assert loaded.asr.words[0] == Word(0.123, 0.5, " ciao")
    assert loaded.asr.words[1].text == " è"
    assert loaded.diarization.turns == [Turn(0, 1.0, "SPEAKER_00")]
    assert not list(tmp_path.glob("*.tmp"))


def test_partial_and_invalid(tmp_path):
    path = tmp_path / "c.json"
    assert load_cache(path) == CacheEntry()
    save_cache(path, CacheEntry(asr=AsrResult("h", None, 1.0, [])), "c.wav")
    assert load_cache(path).diarization is None
    path.write_text("{not json")
    assert load_cache(path) == CacheEntry()
    path.write_text('{"version": 999}')
    assert load_cache(path) == CacheEntry()


def test_fingerprint_changes_with_content(tmp_path):
    f = tmp_path / "a.wav"
    f.write_bytes(b"1")
    before = file_fingerprint(f)
    f.write_bytes(b"12")
    assert file_fingerprint(f) != before
