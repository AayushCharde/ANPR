"""Plate text recognition: per-track voting and grammar correction."""

from anpr.ocr.grammar import Correction, correct
from anpr.ocr.voting import MIN_READ_CONFIDENCE, PlateRead, VotedPlate, vote

__all__ = ["MIN_READ_CONFIDENCE", "Correction", "PlateRead", "VotedPlate", "correct", "vote"]
