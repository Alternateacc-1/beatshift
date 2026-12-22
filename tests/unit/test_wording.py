"""Tracked text avoids claims the project cannot back.

Banned: "unseen patients" and "patients it has never seen" (record 202 is the same man as
training record 201), "evaluated once" (DS2 was used again by H3), "real time" (never run on a
live signal), "deployed" (only the static project site is meant to be online) and any mention of
diagnosis other than saying the model is not for it. Frozen modules and the frozen
pre-registration cannot be edited, so they are left out.
"""

import re
import subprocess

from ecg.config import REPO_ROOT
from ecg.final_eval import FROZEN_MODULES

TEXT_SUFFIXES = {
    ".md", ".py", ".yaml", ".yml", ".toml", ".cff", ".txt", ".json", ".html", ".css", ".js",
    ".mjs", ".typ", ".ps1", ".cfg",
}  # fmt: skip
EXEMPT = [*FROZEN_MODULES, "docs/PREREGISTRATION.md", "tests/unit/test_wording.py"]
BANNED = [
    re.compile(r"unseen patients?", re.IGNORECASE),
    re.compile(r"patients? (?:it|they|the models?) (?:has|have|had) never seen", re.IGNORECASE),
    re.compile(r"evaluated once", re.IGNORECASE),
    re.compile(r"real[- ]time", re.IGNORECASE),
    re.compile(r"\bdeployed\b", re.IGNORECASE),
]
DIAGNOSIS = re.compile(r"diagnos", re.IGNORECASE)
DIAGNOSIS_ALLOWED = ("not for diagnosis", "any diagnosis, triage", "patients-diagnoses")


def tracked_text_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    )
    names = [
        n
        for n in out.stdout.splitlines()
        if n.rsplit("/", 1)[-1] == "Dockerfile" or any(n.endswith(s) for s in TEXT_SUFFIXES)
    ]
    return [n for n in names if not any(n == e or n.startswith(e + "/") for e in EXEMPT)]


def wording_problems(text: str) -> list[str]:
    """The banned phrases in a text, one entry per hit."""
    problems = []
    for line in text.splitlines():
        problems += [m.group(0) for pattern in BANNED for m in pattern.finditer(line)]
        lowered = line.lower()
        for allowed in DIAGNOSIS_ALLOWED:
            lowered = lowered.replace(allowed, "")
        problems += [m.group(0) for m in DIAGNOSIS.finditer(lowered)]
    return problems


def test_tracked_text_has_no_banned_wording():
    found = {}
    for name in tracked_text_files():
        problems = wording_problems((REPO_ROOT / name).read_text(encoding="utf-8"))
        if problems:
            found[name] = problems
    assert found == {}


def test_the_check_catches_and_allows_the_right_phrases():
    assert wording_problems("Tested on unseen patients.") == ["unseen patients"]
    assert wording_problems("On patients it has never seen.") == ["patients it has never seen"]
    assert wording_problems("Runs in real-time.") == ["real-time"]
    assert wording_problems("The API is deployed.") == ["deployed"]
    assert wording_problems("Helps diagnose arrhythmia.") == ["diagnos"]
    assert wording_problems("Not a medical device. Not for diagnosis.") == []
    assert wording_problems("files-patients-diagnoses.txt") == []
