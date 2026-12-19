"""Plate text recognition: per-track voting and grammar correction."""

from anpr.ocr.grammar import Correction, correct
from anpr.ocr.voting import PlateRead, VotedPlate, vote

__all__ = ["Correction", "PlateRead", "VotedPlate", "correct", "vote"]
