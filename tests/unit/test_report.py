"""The report prints no score of its own: every decimal or grouped number comes from numbers.json.

Method constants that are part of the design, not results, are listed with their meaning.
"""

import re

from ecg.config import REPO_ROOT

REPORT = REPO_ROOT / "report" / "main.typ"
ALLOWED = {
    "0.25 s",  # window start before the R peak
    "0.45 s",  # window end after the R peak, the causal limit
    "0.5–40 Hz",  # band-pass filter
    "0.9",  # conformal coverage target
    "0.05",  # H1: the rounded loss the intervals leave possible (docs/RESULTS.md)
    "10,000",  # bootstrap resamples, fixed in the registration
    "1.0",  # version of the data licence (Open Data Commons Attribution)
    "95 %",  # interval level, fixed in the registration
    "90 %",  # conformal coverage target
}
PERCENT = re.compile(r"\d+(?:\.\d+)?\s?%")
NUMBER = re.compile(r"\d+\.\d+–\d+\s?Hz|\d+(?:\.\d+|,\d{3})+(?:\s?(?:s|Hz))?")
SKIP = re.compile(r"^\s*(?://|#set |#show |#let |#import )")


def prose_numbers(text: str) -> list[str]:
    """Decimal or comma-grouped numbers outside code lines, links, DOIs and references."""
    found = []
    for line in text.splitlines():
        if SKIP.match(line) or line.startswith("*References.*"):
            continue
        line = re.sub(r'#link\("[^"]*"\)\[[^\]]*\]', "", line)
        line = re.sub(r"\b\d+(?:\.\d+)?(?:pt|em|cm)\b", "", line)
        line = re.sub(r"(?:width|size): \d+%", "", line)
        found += PERCENT.findall(line)
        line = PERCENT.sub("", line)
        line = re.sub(r"\b10\.\d{4,}/\S+", "", line)
        found += NUMBER.findall(line)
    return found


def test_the_report_quotes_no_result_by_hand():
    found = prose_numbers(REPORT.read_text(encoding="utf-8"))
    assert [n for n in found if n not in ALLOWED] == []


def test_a_typed_score_is_caught():
    assert prose_numbers("GBM scores 0.534 on 49,491 beats.") == ["0.534", "49,491"]
    assert prose_numbers("It calls 39.7 % of them, 75% in all.") == ["39.7 %", "75%"]
