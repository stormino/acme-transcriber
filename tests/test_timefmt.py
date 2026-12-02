import pytest

from trascrivi.timefmt import format_elapsed, format_hms, format_srt


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0, "00:00:00"),
        (59.99, "00:00:59"),
        (61, "00:01:01"),
        (3723.4, "01:02:03"),
        (-3, "00:00:00"),
        (100 * 3600, "100:00:00"),
    ],
)
def test_format_hms(seconds, expected):
    assert format_hms(seconds) == expected


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0, "00:00:00,000"),
        (1.2345, "00:00:01,234"),
        (59.9996, "00:01:00,000"),
        (3723.5, "01:02:03,500"),
    ],
)
def test_format_srt(seconds, expected):
    assert format_srt(seconds) == expected


def test_format_elapsed():
    assert format_elapsed(12) == "12s"
    assert format_elapsed(245) == "4m05s"
    assert format_elapsed(3720) == "1h02m"
