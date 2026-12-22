"""The report and the one-page summary print no score typed by hand: every decimal or grouped
number comes from numbers.json.

Method constants that are part of the design, not results, are listed with their meaning.
"""

import re
import tomllib

import pytest

from ecg.config import REPO_ROOT

REPORTS = ["main.typ", "one_page.typ"]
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


def project_version() -> str:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return pyproject["project"]["version"]


@pytest.mark.parametrize("name", REPORTS)
def test_the_report_quotes_no_result_by_hand(name):
    found = prose_numbers((REPO_ROOT / "report" / name).read_text(encoding="utf-8"))
    assert [n for n in found if n not in ALLOWED and n != project_version()] == []


@pytest.mark.parametrize("name", REPORTS)
def test_h4_is_never_described_as_a_failed_fix(name):
    text = (REPO_ROOT / "report" / name).read_text(encoding="utf-8").lower()
    assert "h4.gbm_causal_rr2.verdict" in text
    assert not re.search(r"(?:fix|change|b2)\s+(?:has\s+)?fail|did not work|does not work", text)


def test_the_one_page_summary_names_the_current_version():
    text = (REPO_ROOT / "report" / "one_page.typ").read_text(encoding="utf-8")
    assert f"version {project_version()}" in text


def test_a_typed_score_is_caught():
    assert prose_numbers("GBM scores 0.534 on 49,491 beats.") == ["0.534", "49,491"]
    assert prose_numbers("It calls 39.7 % of them, 75% in all.") == ["39.7 %", "75%"]
