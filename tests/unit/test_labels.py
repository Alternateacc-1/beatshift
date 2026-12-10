import pytest

from ecg.data.labels import (
    AAMI_CLASSES,
    NON_BEAT_SYMBOLS,
    SCORED_CLASSES,
    SYMBOL_TO_AAMI,
    beat_mask,
    to_aami,
)

MITDB_MAPPING = {"N": "NLRej", "S": "AaJS", "V": "VE", "F": "F", "Q": "/fQ"}
INCART_EXTRAS = {"B": "N", "n": "N", "r": "V"}


@pytest.mark.parametrize(("aami_class", "symbols"), MITDB_MAPPING.items())
def test_mitdb_symbols_map_to_their_aami_class(aami_class, symbols):
    for symbol in symbols:
        assert to_aami(symbol) == aami_class


@pytest.mark.parametrize(("symbol", "aami_class"), INCART_EXTRAS.items())
def test_incart_extra_symbols(symbol, aami_class):
    assert to_aami(symbol) == aami_class


def test_mapping_contains_exactly_the_expected_symbols():
    expected = set("".join(MITDB_MAPPING.values())) | set(INCART_EXTRAS)
    assert set(SYMBOL_TO_AAMI) == expected


def test_q_is_not_scored():
    assert SCORED_CLASSES == ("N", "S", "V", "F")
    assert set(AAMI_CLASSES) == set(SCORED_CLASSES) | {"Q"}


def test_beat_and_non_beat_symbols_do_not_overlap():
    assert not set(SYMBOL_TO_AAMI) & NON_BEAT_SYMBOLS


@pytest.mark.parametrize("symbol", ["?", "Z", "+", "x"])
def test_to_aami_rejects_non_beats_and_unknown_symbols(symbol):
    with pytest.raises(ValueError):
        to_aami(symbol)


def test_beat_mask_drops_non_beat_annotations():
    mask = beat_mask(["+", "N", "~", "V", "x", "A", "|"])
    assert mask.tolist() == [False, True, False, True, False, True, False]


def test_beat_mask_raises_on_unknown_symbol():
    with pytest.raises(ValueError):
        beat_mask(["N", "?", "N"])
