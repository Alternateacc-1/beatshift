"""The release metadata files agree with each other.

Zenodo reads .zenodo.json (which replaces CITATION.cff for Zenodo), GitHub reads CITATION.cff
and the package reads pyproject.toml, so a version or DOI changed in one must change in all.
"""

import json
import tomllib

import yaml

from ecg.config import REPO_ROOT

OSF_DOI = "10.17605/OSF.IO/JRH3P"


def load_all() -> tuple[dict, dict, dict]:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    citation = yaml.safe_load((REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    zenodo = json.loads((REPO_ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    return pyproject, citation, zenodo


def test_the_three_files_name_the_same_version():
    pyproject, citation, zenodo = load_all()
    assert pyproject["project"]["version"] == str(citation["version"]) == zenodo["version"]


def test_zenodo_metadata_has_what_citation_cff_would_have_given():
    _, citation, zenodo = load_all()
    assert zenodo["title"] == citation["title"]
    author = citation["authors"][0]
    assert zenodo["creators"] == [{"name": f"{author['family-names']}, {author['given-names']}"}]
    assert zenodo["license"] == citation["license"].lower()
    assert zenodo["upload_type"] == "software" and zenodo["description"]
    assert "notes" not in zenodo


def test_the_registered_plan_is_linked_from_zenodo_and_the_citation_file():
    _, citation, zenodo = load_all()
    related = {(r["identifier"], r["relation"], r["scheme"]) for r in zenodo["related_identifiers"]}
    assert (OSF_DOI, "isSupplementTo", "doi") in related
    assert OSF_DOI in {ref.get("doi") for ref in citation["references"]}
