"""Per-track voting: combine every OCR read of one vehicle into one plate text."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PlateRead:
    """One OCR read of one plate crop."""

    text: str
    char_confidences: Sequence[float]
    """One confidence in [0, 1] for each character of ``text``."""

    def __post_init__(self) -> None:
        if len(self.text) != len(self.char_confidences):
            raise ValueError(
                f"{len(self.text)} characters but {len(self.char_confidences)} confidences"
            )


@dataclass(frozen=True, slots=True)
class VotedPlate:
    text: str
    confidence: float
    """Mean share of the vote won by the chosen character at each position."""
    reads_total: int
    reads_used: int
    """Reads whose length matched the winning length."""


def vote(reads: Sequence[PlateRead]) -> VotedPlate:
    """Combine reads of one track with a confidence-weighted vote per character position.

    Reads disagree on length when a character is missed or doubled, so the length
    is voted on first (by total confidence), and only reads of the winning length
    vote on characters.
    """
    usable = [r for r in reads if r.text]
    if not usable:
        return VotedPlate(text="", confidence=0.0, reads_total=len(reads), reads_used=0)

    length_weight: dict[int, float] = defaultdict(float)
    for read in usable:
        length_weight[len(read.text)] += sum(read.char_confidences) / len(read.text)
    # Ties go to the longer text: a dropped character is more common than a doubled one.
    length = max(length_weight, key=lambda n: (length_weight[n], n))
    voters = [r for r in usable if len(r.text) == length]

    chars: list[str] = []
    shares: list[float] = []
    for pos in range(length):
        weights: dict[str, float] = defaultdict(float)
        for read in voters:
            weights[read.text[pos]] += read.char_confidences[pos]
        winner = max(sorted(weights), key=lambda c: weights[c])
        total = sum(weights.values())
        chars.append(winner)
        shares.append(weights[winner] / total if total > 0 else 0.0)

    return VotedPlate(
        text="".join(chars),
        confidence=sum(shares) / length,
        reads_total=len(reads),
        reads_used=len(voters),
    )
