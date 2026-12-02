from trascrivi.progress import ProgressLogger


def test_progress_logs_once_per_step_with_eta():
    now = [0.0]
    lines: list[str] = []
    p = ProgressLogger("ASR", total=100.0, step=25, clock=lambda: now[0], emit=lines.append)
    for pos in (1, 10, 26, 27, 51):
        now[0] = pos
        p.update(pos)
    assert len(lines) == 3  # 0%, 25%, 50%
    assert lines[1].startswith("ASR:  26%")
    assert "ETA" in lines[2]
    now[0] = 99
    p.finish()
    assert lines[-1].startswith("ASR: 100%")
    assert "ETA" not in lines[-1]


def test_progress_with_zero_total_is_silent():
    lines: list[str] = []
    p = ProgressLogger("x", total=0, emit=lines.append)
    p.update(5)
    p.finish()
    assert lines == []
