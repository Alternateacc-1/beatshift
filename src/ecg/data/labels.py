"""AAMI EC57 heartbeat classes and the mapping from PhysioNet beat symbols."""

from collections.abc import Sequence

import numpy as np

AAMI_CLASSES = ("N", "S", "V", "F", "Q")
SCORED_CLASSES = ("N", "S", "V", "F")

SYMBOL_TO_AAMI = {
    "N": "N",
    "L": "N",
    "R": "N",
    "e": "N",
    "j": "N",
    "A": "S",
    "a": "S",
    "J": "S",
    "S": "S",
    "V": "V",
    "E": "V",
    "F": "F",
    "/": "Q",
    "f": "Q",
    "Q": "Q",
    # Symbols that appear only in INCART.
    "B": "N",  # bundle branch block beat, type unspecified
    "n": "N",  # supraventricular escape; escape beats are N under AAMI
    "r": "V",  # R-on-T premature ventricular contraction
}

# PhysioNet annotation codes that mark rhythm changes, waves or noise rather than a beat.
NON_BEAT_SYMBOLS = frozenset("[!]x()ptu`'^|~+sT*D=@" + '"')


def to_aami(symbol: str) -> str:
    """Map one beat symbol to its AAMI class, raising on anything that isn't a known beat."""
    if symbol not in SYMBOL_TO_AAMI:
        raise ValueError(f"unknown beat symbol {symbol!r}")
    return SYMBOL_TO_AAMI[symbol]


def beat_mask(symbols: Sequence[str]) -> np.ndarray:
    """Return True for beat annotations and False for non-beat ones; raise on unknown symbols."""
    mask = np.zeros(len(symbols), dtype=bool)
    for i, symbol in enumerate(symbols):
        if symbol in SYMBOL_TO_AAMI:
            mask[i] = True
        elif symbol not in NON_BEAT_SYMBOLS:
            raise ValueError(f"unknown annotation symbol {symbol!r}")
    return mask
