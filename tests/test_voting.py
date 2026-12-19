import pytest

from anpr.ocr.voting import PlateRead, vote


def read(text: str, conf: float) -> PlateRead:
    return PlateRead(text, [conf] * len(text))


def test_no_reads() -> None:
    voted = vote([])
    assert (voted.text, voted.confidence, voted.reads_used) == ("", 0.0, 0)


def test_empty_reads_are_ignored() -> None:
    voted = vote([read("", 0.0), read("MH12AB1234", 0.9)])
    assert voted.text == "MH12AB1234"
    assert (voted.reads_total, voted.reads_used) == (2, 1)


def test_single_read_wins_outright() -> None:
    voted = vote([read("MH12AB1234", 0.8)])
    assert voted.text == "MH12AB1234"
    assert voted.confidence == pytest.approx(1.0)


def test_majority_beats_one_off_error() -> None:
    voted = vote([read("MH12AB1234", 0.9), read("MH12A81234", 0.9), read("MH12AB1234", 0.9)])
    assert voted.text == "MH12AB1234"
    assert voted.confidence == pytest.approx((9 + 2 / 3) / 10)


def test_confidence_outweighs_count() -> None:
    reads = [
        PlateRead("AB", [0.9, 0.95]),
        PlateRead("A8", [0.9, 0.30]),
        PlateRead("A8", [0.9, 0.30]),
    ]
    assert vote(reads).text == "AB"


def test_length_is_voted_first() -> None:
    voted = vote([read("KA05MN4321", 0.9), read("KA05MN432", 0.4), read("KA05MN4321", 0.8)])
    assert voted.text == "KA05MN4321"
    assert (voted.reads_total, voted.reads_used) == (3, 2)


def test_length_tie_goes_to_longer_text() -> None:
    assert vote([read("KA05MN432", 0.5), read("KA05MN4321", 0.5)]).text == "KA05MN4321"


def test_zero_confidence_reads() -> None:
    voted = vote([read("AB", 0.0)])
    assert (voted.text, voted.confidence) == ("AB", 0.0)


def test_mismatched_confidences_are_rejected() -> None:
    with pytest.raises(ValueError, match="confidences"):
        PlateRead("MH12", [0.9])
