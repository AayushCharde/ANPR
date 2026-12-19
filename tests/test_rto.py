from pathlib import Path

import pytest

from anpr.decode.rto import (
    DATA_DIR_ENV,
    RTO_CSV,
    STATE_CSV,
    RtoEntry,
    RtoTable,
    StateEntry,
    default_data_dir,
    default_table,
)

TABLE = RtoTable.load()


@pytest.mark.parametrize("entry", TABLE.rto_entries, ids=lambda e: f"{e.state_code}{e.rto_code}")
def test_every_rto_row_decodes(entry: RtoEntry) -> None:
    decoded = TABLE.decode(f"{entry.state_code} {entry.rto_code} AB 1234")
    assert decoded.kind == "standard"
    assert decoded.state_code == entry.state_code
    assert decoded.state == entry.state_name
    assert decoded.rto_code == entry.rto_code
    assert decoded.rto_office == entry.rto_office
    assert decoded.district == entry.district
    assert entry.rto_office and entry.district and entry.state_name
    assert len(entry.rto_code) == 2 and entry.rto_code.isdigit()


def test_standard_plate() -> None:
    decoded = TABLE.decode("MH 12 AB 1234")
    assert (decoded.state, decoded.district, decoded.status) == ("Maharashtra", "Pune", "current")
    assert decoded.plate_text == "MH12AB1234"
    assert decoded.formatted == "MH 12 AB 1234"


def test_renamed_state_code_maps_to_same_state() -> None:
    ts, tg = TABLE.decode("TS 09 AB 1234"), TABLE.decode("TG 09 AB 1234")
    assert ts.state == tg.state == "Telangana"
    assert ts.district == tg.district == "Hyderabad"
    assert (ts.status, tg.status) == ("legacy", "current")


def test_reorganised_state_is_legacy() -> None:
    decoded = TABLE.decode("AP 09 CD 5678")
    assert (decoded.state, decoded.district, decoded.status) == ("Telangana", "Hyderabad", "legacy")
    assert "June 2014" in decoded.notes


def test_bharat_series_has_no_state() -> None:
    decoded = TABLE.decode("22 BH 1234 AB")
    assert decoded.kind == "bharat"
    assert decoded.state is None and decoded.district is None
    assert decoded.formatted == "22 BH 1234 AB"


def test_delhi_single_digit_rto() -> None:
    decoded = TABLE.decode("DL 3C AB 1234")
    assert (decoded.state, decoded.rto_code, decoded.rto_office) == ("Delhi", "03", "Sheikh Sarai")


def test_unknown_state_code_is_unrecognised_with_raw_text_kept() -> None:
    decoded = TABLE.decode("XX 99 ZZ 9999")
    assert decoded.kind == "unrecognised"
    assert decoded.raw_text == "XX 99 ZZ 9999"
    assert decoded.plate_text == "XX99ZZ9999"
    assert decoded.state is None


def test_garbage_is_unrecognised() -> None:
    assert TABLE.decode("not a plate").kind == "unrecognised"
    assert TABLE.decode("").kind == "unrecognised"


def test_known_state_with_unknown_rto_keeps_the_state() -> None:
    decoded = TABLE.decode("MH 99 AB 1234")
    assert decoded.kind == "standard"
    assert decoded.state == "Maharashtra"
    assert decoded.district is None
    assert "not in the table" in decoded.notes


def test_state_table_covers_every_rto_state_and_statuses_are_valid() -> None:
    assert {e.state_code for e in TABLE.rto_entries} <= TABLE.state_codes
    assert {"TS", "TG", "AP", "DL", "MH"} <= TABLE.state_codes


def test_data_dir_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(DATA_DIR_ENV, str(tmp_path))
    assert default_data_dir() == tmp_path


def test_default_table_is_cached() -> None:
    assert default_table() is default_table()


def _write(tmp_path: Path, states: str, rtos: str) -> Path:
    (tmp_path / STATE_CSV).write_text(states, encoding="utf-8")
    (tmp_path / RTO_CSV).write_text(rtos, encoding="utf-8")
    return tmp_path


STATE_HEADER = "state_code,state_name,status,notes\n"
RTO_HEADER = "state_code,rto_code,state_name,rto_office,district,status,notes\n"


def test_load_rejects_wrong_columns(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="expected columns"):
        RtoTable.load(_write(tmp_path, "code,name\n", RTO_HEADER))


def test_load_rejects_bad_status(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="status must be"):
        RtoTable.load(_write(tmp_path, STATE_HEADER + "MH,Maharashtra,old,\n", RTO_HEADER))


def test_load_rejects_rto_with_unknown_state(tmp_path: Path) -> None:
    rtos = RTO_HEADER + "ZZ,01,Nowhere,Office,District,current,\n"
    with pytest.raises(ValueError, match="state code not in state table"):
        RtoTable.load(_write(tmp_path, STATE_HEADER + "MH,Maharashtra,current,\n", rtos))


def test_duplicates_are_rejected() -> None:
    state = StateEntry("MH", "Maharashtra", "current", "")
    rto = RtoEntry("MH", "12", "Maharashtra", "Pune", "Pune", "current", "")
    with pytest.raises(ValueError, match="duplicate state_code"):
        RtoTable([state, state], [])
    with pytest.raises(ValueError, match="duplicate"):
        RtoTable([state], [rto, rto])
