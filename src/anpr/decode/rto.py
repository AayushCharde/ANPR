"""State and RTO district lookup from plate text.

"District" means the district of the registering RTO: where the vehicle was
registered, not where it is now.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import cast

from anpr.decode.formats import ParsedPlate, normalise, parse_plate
from anpr.types import PlateKind, RtoStatus

DATA_DIR_ENV = "ANPR_DATA_DIR"
RTO_CSV = "rto_codes.csv"
STATE_CSV = "state_codes.csv"

RTO_COLUMNS = (
    "state_code",
    "rto_code",
    "state_name",
    "rto_office",
    "district",
    "status",
    "notes",
)
STATE_COLUMNS = ("state_code", "state_name", "status", "notes")
_STATUSES = ("current", "legacy")


@dataclass(frozen=True, slots=True)
class StateEntry:
    state_code: str
    state_name: str
    status: RtoStatus
    notes: str


@dataclass(frozen=True, slots=True)
class RtoEntry:
    state_code: str
    rto_code: str
    state_name: str
    rto_office: str
    district: str
    status: RtoStatus
    notes: str


@dataclass(frozen=True, slots=True)
class DecodedPlate:
    """What the plate text says about where the vehicle was registered."""

    kind: PlateKind
    raw_text: str
    plate_text: str
    """Canonical text with no separators; the normalised raw text if unrecognised."""
    formatted: str
    state_code: str | None = None
    state: str | None = None
    rto_code: str | None = None
    rto_office: str | None = None
    district: str | None = None
    status: RtoStatus | None = None
    notes: str = ""


def default_data_dir() -> Path:
    """The directory holding the lookup CSVs: ``$ANPR_DATA_DIR`` or the repository's ``data/``."""
    if env := os.environ.get(DATA_DIR_ENV):
        return Path(env)
    return Path(__file__).resolve().parents[3] / "data"


def _read_rows(path: Path, columns: tuple[str, ...]) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if tuple(reader.fieldnames or ()) != columns:
            raise ValueError(f"{path}: expected columns {columns}, found {reader.fieldnames}")
        rows = [{k: (v or "").strip() for k, v in row.items()} for row in reader]
    for line, row in enumerate(rows, start=2):
        if row["status"] not in _STATUSES:
            raise ValueError(f"{path}:{line}: status must be one of {_STATUSES}")
    return rows


class RtoTable:
    """The state and RTO lookup tables, with the decoder that reads them."""

    def __init__(self, states: list[StateEntry], rtos: list[RtoEntry]) -> None:
        self._states = {s.state_code: s for s in states}
        if len(self._states) != len(states):
            raise ValueError("duplicate state_code in the state table")
        self._rtos = {(r.state_code, r.rto_code): r for r in rtos}
        if len(self._rtos) != len(rtos):
            raise ValueError("duplicate (state_code, rto_code) in the RTO table")
        for r in rtos:
            if r.state_code not in self._states:
                raise ValueError(f"RTO {r.state_code} {r.rto_code}: state code not in state table")

    @classmethod
    def load(cls, data_dir: Path | None = None) -> RtoTable:
        """Load both CSVs from ``data_dir`` (default: :func:`default_data_dir`)."""
        base = data_dir or default_data_dir()
        states = [
            StateEntry(
                state_code=row["state_code"],
                state_name=row["state_name"],
                status=cast(RtoStatus, row["status"]),
                notes=row["notes"],
            )
            for row in _read_rows(base / STATE_CSV, STATE_COLUMNS)
        ]
        rtos = [
            RtoEntry(
                state_code=row["state_code"],
                rto_code=row["rto_code"],
                state_name=row["state_name"],
                rto_office=row["rto_office"],
                district=row["district"],
                status=cast(RtoStatus, row["status"]),
                notes=row["notes"],
            )
            for row in _read_rows(base / RTO_CSV, RTO_COLUMNS)
        ]
        return cls(states, rtos)

    @property
    def state_codes(self) -> frozenset[str]:
        return frozenset(self._states)

    @property
    def rto_entries(self) -> tuple[RtoEntry, ...]:
        return tuple(self._rtos.values())

    def decode(self, text: str) -> DecodedPlate:
        """Decode plate text into state and RTO district.

        Never raises on bad input: text that fits no format, or whose state code
        is unknown, comes back as ``unrecognised`` with the raw text kept.
        """
        parsed = parse_plate(text)
        if parsed is None:
            return self._unrecognised(text, "Text does not match a known plate format.")
        if parsed.kind == "bharat":
            return DecodedPlate(
                kind="bharat",
                raw_text=text,
                plate_text=parsed.text,
                formatted=parsed.formatted,
                notes="Bharat series: not tied to a state or RTO.",
            )
        return self._decode_standard(text, parsed)

    def _decode_standard(self, raw: str, parsed: ParsedPlate) -> DecodedPlate:
        assert parsed.state_code is not None and parsed.rto_code is not None
        state = self._states.get(parsed.state_code)
        if state is None:
            return self._unrecognised(raw, f"Unknown state code {parsed.state_code}.")
        rto = self._rtos.get((parsed.state_code, parsed.rto_code))
        if rto is None:
            return DecodedPlate(
                kind="standard",
                raw_text=raw,
                plate_text=parsed.text,
                formatted=parsed.formatted,
                state_code=state.state_code,
                state=state.state_name,
                rto_code=parsed.rto_code,
                status=state.status,
                notes="; ".join(
                    n
                    for n in (state.notes, f"RTO code {parsed.rto_code} is not in the table.")
                    if n
                ),
            )
        return DecodedPlate(
            kind="standard",
            raw_text=raw,
            plate_text=parsed.text,
            formatted=parsed.formatted,
            state_code=rto.state_code,
            state=rto.state_name,
            rto_code=rto.rto_code,
            rto_office=rto.rto_office,
            district=rto.district,
            status="legacy" if "legacy" in (rto.status, state.status) else "current",
            notes="; ".join(n for n in (state.notes, rto.notes) if n),
        )

    @staticmethod
    def _unrecognised(raw: str, reason: str) -> DecodedPlate:
        norm = normalise(raw)
        return DecodedPlate(
            kind="unrecognised", raw_text=raw, plate_text=norm, formatted=norm, notes=reason
        )


@lru_cache(maxsize=1)
def default_table() -> RtoTable:
    """The table loaded from :func:`default_data_dir`, cached for the process."""
    return RtoTable.load()
