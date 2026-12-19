"""Grammar correction: fix look-alike characters using the plate format.

The format fixes which positions hold letters and which hold digits, so a read
such as ``T5 O9 AB 1234`` can be repaired to ``TS 09 AB 1234``. Only the five
look-alike pairs below are swapped; any other mismatch leaves the text as read.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator
from dataclasses import dataclass

from anpr.decode.formats import normalise, parse_plate

LETTER_TO_DIGIT = {"O": "0", "I": "1", "B": "8", "S": "5", "Z": "2"}
DIGIT_TO_LETTER = {digit: letter for letter, digit in LETTER_TO_DIGIT.items()}

_COUNTRY_CODE = "IND"


@dataclass(frozen=True, slots=True)
class Correction:
    text: str
    """Corrected canonical text, or the normalised input if no format fits."""
    changes: int
    """Number of characters swapped."""
    valid: bool
    """Whether ``text`` fits a plate format with a known state code."""


def _templates(length: int) -> Iterator[str]:
    """Letter (``L``) and digit (``D``) layouts a plate of ``length`` characters can have."""
    for series in range(4):  # standard: SS DD L{0,3} NNNN
        if length == 8 + series:
            yield "LLDD" + "L" * series + "DDDD"
    for series in range(1, 4):  # Delhi, one-digit RTO: DL D L{1,3} NNNN
        if length == 7 + series:
            yield "LLD" + "L" * series + "DDDD"
    for series in range(1, 3):  # Bharat: YY BH NNNN L{1,2}
        if length == 8 + series:
            yield "DDLLDDDD" + "L" * series


def _coerce(text: str, template: str) -> tuple[str, int] | None:
    out: list[str] = []
    changes = 0
    for char, cls in zip(text, template, strict=True):
        if (cls == "L") == char.isalpha():
            out.append(char)
            continue
        swap = (DIGIT_TO_LETTER if cls == "L" else LETTER_TO_DIGIT).get(char)
        if swap is None:
            return None
        out.append(swap)
        changes += 1
    return "".join(out), changes


def _candidates(text: str, state_codes: Collection[str]) -> Iterator[tuple[int, str]]:
    for template in _templates(len(text)):
        coerced = _coerce(text, template)
        if coerced is None:
            continue
        candidate, changes = coerced
        parsed = parse_plate(candidate)
        if parsed is None or parsed.text != candidate:
            continue
        if parsed.kind == "bharat":
            if not template.startswith("DD"):
                continue
        elif parsed.state_code not in state_codes or template.startswith("DD"):
            continue
        yield changes, candidate


def correct(text: str, state_codes: Collection[str]) -> Correction:
    """Repair look-alike characters in ``text`` so it fits a plate format.

    ``state_codes`` is the set of valid two-letter codes; a candidate whose state
    code is not in it is rejected. When several layouts fit, the one needing the
    fewest swaps wins.
    """
    norm = normalise(text)
    variants = [norm]
    if norm.startswith(_COUNTRY_CODE):
        variants.append(norm[len(_COUNTRY_CODE) :])
    for variant in variants:
        best = min(_candidates(variant, state_codes), default=None, key=lambda c: c[0])
        if best is not None:
            return Correction(text=best[1], changes=best[0], valid=True)
    return Correction(text=norm, changes=0, valid=False)
