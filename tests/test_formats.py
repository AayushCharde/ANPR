import pytest

from anpr.decode.formats import normalise, parse_plate


def test_normalise_strips_separators_and_case() -> None:
    assert normalise(" mh-12 ab.1234\n") == "MH12AB1234"


@pytest.mark.parametrize(
    ("text", "state", "rto", "series", "number", "formatted"),
    [
        ("MH 12 AB 1234", "MH", "12", "AB", "1234", "MH 12 AB 1234"),
        ("ka05mn4321", "KA", "05", "MN", "4321", "KA 05 MN 4321"),
        ("TN 09 A 7", "TN", "09", "A", "7", "TN 09 A 7"),
        ("GJ 01 1234", "GJ", "01", "", "1234", "GJ 01 1234"),
        ("KL 07 ABC 1234", "KL", "07", "ABC", "1234", "KL 07 ABC 1234"),
    ],
)
def test_standard_plate(
    text: str, state: str, rto: str, series: str, number: str, formatted: str
) -> None:
    parsed = parse_plate(text)
    assert parsed is not None
    assert parsed.kind == "standard"
    assert (parsed.state_code, parsed.rto_code, parsed.series, parsed.number) == (
        state,
        rto,
        series,
        number,
    )
    assert parsed.formatted == formatted


@pytest.mark.parametrize(
    ("text", "rto", "series"),
    [
        ("DL 3C AB 1234", "03", "CAB"),
        ("DL 8 S A 1234", "08", "SA"),
        ("DL 12 C AB 1234", "12", "CAB"),
        ("DL 01 AB 1234", "01", "AB"),
    ],
)
def test_delhi_plate(text: str, rto: str, series: str) -> None:
    parsed = parse_plate(text)
    assert parsed is not None
    assert (parsed.state_code, parsed.rto_code, parsed.series) == ("DL", rto, series)


def test_delhi_plate_keeps_rto_digits_as_written() -> None:
    parsed = parse_plate("DL 3C AB 1234")
    assert parsed is not None
    assert parsed.formatted == "DL 3 CAB 1234"


def test_bharat_series() -> None:
    parsed = parse_plate("22 BH 1234 AB")
    assert parsed is not None
    assert parsed.kind == "bharat"
    assert parsed.state_code is None and parsed.rto_code is None
    assert (parsed.year, parsed.number, parsed.series) == ("22", "1234", "AB")
    assert parsed.formatted == "22 BH 1234 AB"


def test_country_code_is_not_plate_text() -> None:
    parsed = parse_plate("IND MH 12 AB 1234")
    assert parsed is not None
    assert parsed.text == "MH12AB1234"


@pytest.mark.parametrize("text", ["", "IND", "HELLO", "MH 1 AB 1234", "1234", "MH 12 AB 12345"])
def test_unparseable(text: str) -> None:
    assert parse_plate(text) is None
