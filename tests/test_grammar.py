import pytest

from anpr.decode.rto import RtoTable
from anpr.ocr.grammar import correct

STATES = RtoTable.load().state_codes


@pytest.mark.parametrize(
    ("read", "expected", "changes"),
    [
        ("TS09AB1234", "TS09AB1234", 0),
        ("T5 O9 AB 1234", "TS09AB1234", 2),
        ("MH12AB12E4", "MH12AB12E4", 0),  # E has no look-alike digit: left as read
        ("MHI2AB1Z34", "MH12AB1234", 2),
        ("MH12A81234", "MH12AB1234", 1),
        ("KA0SMN4321", "KA05MN4321", 1),
        ("DL3CAB1234", "DL3CAB1234", 0),
        ("0L3CAB1234", "0L3CAB1234", 0),  # 0 -> O gives OL, not a state: left as read
        ("22BH1234AB", "22BH1234AB", 0),
        ("ZZ8H1234A8", "22BH1234AB", 4),
        ("228H1234AB", "22BH1234AB", 1),
        ("2ZBH12E4AB", "2ZBH12E4AB", 0),
        ("INDMH12AB1234", "MH12AB1234", 0),
    ],
)
def test_correct(read: str, expected: str, changes: int) -> None:
    result = correct(read, STATES)
    if result.valid:
        assert (result.text, result.changes) == (expected, changes)
    else:
        assert result.changes == 0
        assert result.text == read.replace(" ", "")


def test_state_code_is_protected() -> None:
    result = correct("T5O9AB1234", STATES)
    assert result.valid
    assert result.text[:4] == "TS09"


def test_valid_flag() -> None:
    assert correct("MH12AB1234", STATES).valid
    assert correct("22BH1234AB", STATES).valid
    assert not correct("XX99ZZ9999", STATES).valid
    assert not correct("HELLO", STATES).valid
    assert not correct("", STATES).valid


def test_fewest_swaps_wins_for_delhi() -> None:
    assert correct("DL12A1234", STATES).text == "DL12A1234"
    assert correct("DL1CA1234", STATES).text == "DL1CA1234"
