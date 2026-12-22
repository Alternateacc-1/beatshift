"""Only an exact list of modules may name the test sets in code.

Models score DS2 and INCART only in final_eval's single run (and H3's registered run on
DS2); later stages read the saved outputs. This test reads every module under
src/ecg and collects the ones whose code (names, attributes, imports and string literals,
but not docstrings or comments) mentions DS2 or INCART, in any letter case. The set must equal the
allowlist exactly, so new code that reaches for a test set fails here, and so does a stale
entry. It cannot see indirect access such as `split != "DS1"`; the run-time test that the
dry run reads DS1 records only covers that.
"""

import ast
from pathlib import Path

from ecg.config import REPO_ROOT

TOKENS = ("ds2", "incart")
ALLOWED = {
    "__main__.py",  # build-beats reads every record for the label counts
    "data/download.py",  # downloads incartdb
    "data/records.py",  # the INCART lead name
    "data/splits.py",  # defines DS2
    "final_eval.py",  # the one-time evaluation
    "final_report.py",  # tables and figures from the saved final-evaluation outputs
    "h3.py",  # H3 on the saved final-run DS2 outputs (phase 6)
    "h3_breakdown.py",  # per-class table from the saved H3 predictions (added at review)
    "published_numbers.py",  # formats committed result files for the report and site (no model run)
    "site_charts.py",  # draws published DS2 and INCART numbers; reads no recording
    "site_scenes.py",  # recording 232's signal and the saved final-run labels (no model run)
    "readme_figures.py",  # README figures from the saved final-run outputs (no model run)
    "stage2/svdb_followup.py",  # RR facts of record 232 from its annotations (no model run)
    "uncertainty.py",  # conformal sets and OOD flags on the saved final-evaluation outputs
}


def _docstrings(tree: ast.AST) -> set[int]:
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.FunctionDef | ast.ClassDef | ast.AsyncFunctionDef):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                ids.add(id(body[0].value))
    return ids


def mentions_test_sets(source: str) -> bool:
    """True if the code (not docstrings or comments) names DS2 or INCART."""
    tree = ast.parse(source)
    docstrings = _docstrings(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            text = node.id
        elif isinstance(node, ast.Attribute):
            text = node.attr
        elif isinstance(node, ast.alias):
            text = node.name
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in docstrings:
                continue
            text = node.value
        else:
            continue
        if any(token in text.lower() for token in TOKENS):
            return True
    return False


def test_only_the_allowed_modules_name_the_test_sets():
    src = REPO_ROOT / "src" / "ecg"
    found = {
        path.relative_to(src).as_posix()
        for path in src.rglob("*.py")
        if mentions_test_sets(path.read_text(encoding="utf-8"))
    }
    assert found == ALLOWED


def test_the_check_ignores_docstrings_and_comments_but_not_code():
    assert not mentions_test_sets('"""Scores on DS2 and INCART."""\n# DS2 here too\nx = 1\n')
    assert mentions_test_sets('x = table[table["split"] == "DS2"]\n')
    assert mentions_test_sets("from ecg.data.splits import DS2\n")
    assert mentions_test_sets('names = ["ds2", "incart"]\n')
    assert mentions_test_sets('def f():\n    """Doc."""\n    return read("incartdb")\n')


def test_the_allowlist_points_at_real_files():
    src = REPO_ROOT / "src" / "ecg"
    assert all((src / Path(name)).exists() for name in ALLOWED)
