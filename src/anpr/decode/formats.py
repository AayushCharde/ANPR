"""Indian plate formats: normalising OCR text and splitting it into parts.

Supported formats:

* Standard: ``SS DD L{0,3} N{1,4}``, for example ``MH 12 AB 1234``.
* Delhi: ``DL D{1,2} C L{0,2} N{1,4}``, for example ``DL 3C AB 1234``, where the
  RTO code may be a single digit followed by a vehicle-class letter.
* Bharat series: ``YY BH NNNN L{1,2}``, for example ``22 BH 1234 AB``.

The Delhi and Bharat patterns still need checking against an official source.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

ParsedKind = Literal["standard", "bharat"]

_STANDARD = re.compile(
    r"^(?P<state>[A-Z]{2})(?P<rto>\d{2})(?P<series>[A-Z]{0,3})(?P<number>\d{1,4})$"
)
_DELHI = re.compile(r"^DL(?P<rto>\d{1,2})(?P<series>[A-Z]{1,3})(?P<number>\d{1,4})$")
_BHARAT = re.compile(r"^(?P<year>\d{2})BH(?P<number>\d{4})(?P<series>[A-Z]{1,2})$")

_NON_ALNUM = re.compile(r"[^A-Z0-9]")

# The blue country code printed on the left edge of the plate is not part of the number.
_COUNTRY_CODE = "IND"


@dataclass(frozen=True, slots=True)
class ParsedPlate:
    """A plate split into its parts."""

    kind: ParsedKind
    text: str
    """Canonical text with no separators, for example ``MH12AB1234``."""
    state_code: str | None
    rto_code: str | None
    """Two digits, zero-padded. ``None`` for Bharat series."""
    series: str
    number: str
    year: str | None = None
    """Two-digit registration year, Bharat series only."""
    rto_as_written: str | None = None
    """The RTO digits as they appear on the plate, when not two digits (Delhi)."""

    @property
    def formatted(self) -> str:
        """Human-readable text, for example ``MH 12 AB 1234`` or ``22 BH 1234 AB``."""
        if self.kind == "bharat":
            return f"{self.year} BH {self.number} {self.series}"
        rto = self.rto_as_written or self.rto_code or ""
        parts = [self.state_code or "", rto, self.series, self.number]
        return " ".join(p for p in parts if p)


def normalise(text: str) -> str:
    """Upper-case ``text`` and drop everything that is not a letter or a digit."""
    return _NON_ALNUM.sub("", text.upper())


def _parse_normalised(text: str) -> ParsedPlate | None:
    if m := _BHARAT.match(text):
        return ParsedPlate(
            kind="bharat",
            text=text,
            state_code=None,
            rto_code=None,
            series=m["series"],
            number=m["number"],
            year=m["year"],
        )
    if m := _STANDARD.match(text):
        return ParsedPlate(
            kind="standard",
            text=text,
            state_code=m["state"],
            rto_code=m["rto"],
            series=m["series"],
            number=m["number"],
        )
    if m := _DELHI.match(text):
        return ParsedPlate(
            kind="standard",
            text=text,
            state_code="DL",
            rto_code=m["rto"].zfill(2),
            series=m["series"],
            number=m["number"],
            rto_as_written=m["rto"],
        )
    return None


def parse_plate(text: str) -> ParsedPlate | None:
    """Split plate text into its parts, or return ``None`` if it fits no known format.

    A leading ``IND`` picked up from the plate's country-code strip is ignored.
    """
    norm = normalise(text)
    parsed = _parse_normalised(norm)
    if parsed is None and norm.startswith(_COUNTRY_CODE):
        parsed = _parse_normalised(norm[len(_COUNTRY_CODE) :])
    return parsed
