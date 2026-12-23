"""The project site prints the write-up's numbers and names their models, its drawings have the
sizes the numbers say, it works without scripts, and its in-browser model matches Python."""

import json
import re
import shutil
import subprocess
from html.parser import HTMLParser

import numpy as np
import onnxruntime as ort
import pandas as pd
import pytest
from PIL import Image

from ecg.config import REPO_ROOT, load_config
from ecg.cv import fold_roles
from ecg.published_numbers import NUMBERS_PATH
from ecg.site_build import (
    BUILD_DIR,
    FONTS,
    MODEL_FILE,
    NPM_DIR,
    PAGES,
    SCENE_FILES,
    SITE_DIR,
    SITE_FILES,
    copy_vendor_files,
    read_template,
    render,
    shown,
)
from ecg.site_charts import AROUND, QUESTIONS, TESTS, score, sector_values
from ecg.site_share import draw_share_card

NUMBERS = json.loads(NUMBERS_PATH.read_text(encoding="utf-8"))
TEMPLATES = [read_template(name, NUMBERS) for name in PAGES]
STORY, RESULTS = (render(template, NUMBERS) for template in TEMPLATES)
WRITE_UPS = "\n".join(
    (REPO_ROOT / name).read_text(encoding="utf-8")
    for name in ("docs/RESULTS.md", "docs/MODEL_CARD.md", "README.md")
)
FOLDS = json.loads((REPO_ROOT / "results" / "folds.json").read_text(encoding="utf-8"))
LIVE_FILE = SITE_DIR / "data" / "live.json"
LIVE = json.loads(LIVE_FILE.read_text(encoding="utf-8"))
SCENES = json.loads((SITE_DIR / "data" / "scenes.json").read_text(encoding="utf-8"))
SCRIPTS = {
    path.name: path.read_text(encoding="utf-8")
    for path in [*SITE_DIR.glob("*.js"), *(SITE_DIR / "scenes").glob("*.js")]
}
needs_packages = pytest.mark.skipif(
    shutil.which("node") is None or not (NPM_DIR / "node_modules" / "three").is_dir(),
    reason="needs node and the site packages (python -m ecg site installs them)",
)
# Settings of the method and constants of the design, not results.
ALLOWED = {
    *("0.7", "0.45", "0.02", "95%", "1.0"),
    "28,500",  # weights of one network, checked below
}
DECIMAL = re.compile(r"\d+(?:\.\d+)?\s?%|\d+(?:\.\d+)+|\d{1,3}(?:,\d{3})+")


class Text(HTMLParser):
    """The text of a page that does not come from a number macro, without code and drawings."""

    def __init__(self):
        super().__init__()
        self.stack, self.loose = [], []

    def handle_starttag(self, tag, attrs):
        if tag not in ("meta", "link", "img", "source", "br"):
            self.stack.append((tag, dict(attrs).get("class") or ""))

    def handle_endtag(self, tag):
        while self.stack and self.stack.pop()[0] != tag:
            pass

    def handle_data(self, data):
        tags = {tag for tag, _ in self.stack}
        kinds = {kind for _, kind in self.stack}
        if not tags & {"script", "pre", "svg"} and "num" not in kinds:
            self.loose.append(data)


def words(page: str) -> str:
    return " ".join(re.sub(r"<[^>]+>", "", page).split())


def section(page: str, name: str) -> str:
    return re.search(rf'<section[^>]* id="{name}".*?</section>', page, re.S).group(0)


@pytest.mark.parametrize("page", [STORY, RESULTS], ids=PAGES)
def test_no_number_is_typed_into_a_page_by_hand(page):
    text = Text()
    text.feed(page)
    found = DECIMAL.findall(" ".join(text.loose))
    assert [n for n in found if n not in ALLOWED] == []


@pytest.mark.parametrize("template", TEMPLATES, ids=PAGES)
def test_every_number_is_the_published_one_and_stands_in_the_write_up(template):
    macros = re.findall(r"\{\{(n|r|r3|i|h|p):([\w.]+)\}\}", template)
    assert len(macros) > 15
    for kind, key in macros:
        text = NUMBERS[key]["text"]
        assert re.search(rf"(?<![\d.,−]){re.escape(text)}(?!\d|[.,]\d)", WRITE_UPS), key
        if kind in ("r", "r3", "p"):
            value = float(shown(kind, text).replace("−", "-")) / (100 if kind == "p" else 1)
            assert value == pytest.approx(score(key, NUMBERS), abs=0.00501), key
        elif kind == "i":
            assert shown(kind, text).split(" to ")[0] in text, key
        elif kind == "h":
            assert f"{shown(kind, text)} %" == text, key


@pytest.mark.parametrize("name", ["ds2", "incart"])
def test_a_shortened_test_score_is_the_saved_one_rounded_once(name):
    saved = pd.read_csv(REPO_ROOT / "results" / "final" / "scores.csv")
    rows = saved[saved["set"] == name]
    for row in rows.itertuples():
        text = NUMBERS[f"{name}.{row.model}_{row.pipeline}.macro_f1"]["text"]
        assert shown("r", text) == f"{row.macro_f1:.2f}"


def circles(page: str) -> list[tuple[str, list[float]]]:
    """Every score circle of a page: its label and the filled share of each of its sectors."""
    out = []
    for label, body in re.findall(r'<svg class="arc"[^>]*aria-label="([^"]+)">(.*?)</svg>', page):
        n = body.count("M100 100L") - body.count('class="sector"')
        radii = re.findall(r'class="sector" d="[^"]*A([\d.]+) ', body)
        out.append((label, [(float(r) / 98) ** 2 for r in radii] + [0] * (n - len(radii))))
    return out


@pytest.mark.parametrize("page", [STORY, RESULTS], ids=PAGES)
def test_the_filled_part_of_a_circle_is_the_printed_score(page):
    plain = [(label, parts) for label, parts in circles(page) if "from" not in label]
    assert len(plain) == {STORY: 3, RESULTS: 11}[page]
    for label, parts in plain:
        assert len(parts) == 4
        share, printed = sum(parts) / 4, re.findall(r"(\d+)% (?:of|is)|: (0\.\d+)$", label)[0]
        printed = float(printed[1] or int(printed[0]) / 100)
        assert share == pytest.approx(printed, abs=0.0056), label


def test_the_beat_types_of_every_circle_average_to_its_score():
    pairs = [(f"{name}.macro_f1", name) for _, _, *names in TESTS for name in names if name]
    for *_, changes, _ in QUESTIONS:
        for _, before, after in changes:
            pairs += [(key or f"{name}.macro_f1", name) for name, key in (before, after)]
    assert len(pairs) == 9 + 14
    for key, name in pairs:
        types = "VSN" if key.endswith("_nsv") else AROUND
        values = sector_values(name, NUMBERS, types)
        assert np.mean(values) == pytest.approx(score(key, NUMBERS), abs=0.00056), key


# A score, and the words of its part of the page that name the model.
NAMED = {
    "leaky.gbm_offline.macro_f1": "my second model, a set of decision trees",
    "cv.gbm_offline.macro_f1": "my second model, a set of decision trees",
    "ds2.gbm_offline.macro_f1": "The decision trees score",
    "ds2_no202.cnn_causal.macro_f1": "the network scores",
    "p232.found_before": "My second model, the decision trees, missed nearly all",
    "h3.gbm.f1_k100": "the trees’ score rose from",
    "h3.cnn.gain_k100": "The network gained only",
}


@pytest.mark.parametrize("key", NAMED)
def test_a_score_in_the_story_has_its_model_named_beside_it(key):
    holding = [s for s in re.findall(r"<section.*?</section>", STORY, re.S) if f'"{key}"' in s]
    assert holding and all(NAMED[key] in words(part) for part in holding)


def test_what_the_results_page_says_about_the_two_models_is_true():
    def value(test, model):
        return score(f"{test}.{model}.macro_f1", NUMBERS)

    for trees in (
        "gbm_offline",
        "gbm_causal",
    ):  # "the other three fair tests", with or without look-ahead
        wins = [
            t for t in ("cv", "ds2", "incart", "svdb") if value(t, trees) > value(t, "cnn_causal")
        ]
        assert wins == ["cv", "incart", "svdb"]
    assert value("ds2_no232", "gbm_offline") > value("ds2_no232", "cnn_causal")
    for test in ("ds2", "incart", "svdb"):  # the ranges overlap in all three test databases
        trees, network = (
            NUMBERS[f"{test}.{m}.macro_f1"]["text"].split("[")[1].rstrip("]").split(", ")
            for m in ("gbm_offline", "cnn_causal")
        )
        assert max(float(trees[0]), float(network[0])) < min(float(trees[1]), float(network[1]))
    others = [f"ext.{name}" for name in ("dechazal", "mondejar", "saenz", "alforja")]
    ahead = [
        k for k in others if score(f"{k}.S_f1", NUMBERS) > score("ds2.cnn_causal.S_f1", NUMBERS)
    ]
    assert len(ahead) == 3


def test_the_words_about_the_look_inside_a_network_are_true():
    peak = {k: score(f"inside.peak_{k}.3", NUMBERS) for k in ("ventricular", "normal")}
    assert round(peak["ventricular"] / peak["normal"]) == 4
    assert "It reacts four times as strongly to the ventricular one." in words(STORY)
    assert "about 28,500 numbers to adjust" in words(STORY) and "28,500 parameters" in WRITE_UPS


def test_the_third_database_prints_its_registered_three_type_scores():
    text = words(section(RESULTS, "exact"))
    assert "which has only 23 fusion beats, the planned score leaves them out" in text
    assert "0.710 for the trees and 0.624 for the network" in text


def test_the_five_rounds_have_the_sizes_of_the_saved_folds():
    n_folds = load_config().cv.n_folds
    drawn = re.findall(r'<div role="img" aria-label="(Round[^"]+)">(.*?)</div>', RESULTS)
    assert len(drawn) == n_folds
    for k, (label, row) in enumerate(drawn):
        stop, train = fold_roles(k, n_folds)
        for mark, chosen in (("<i></i>", train), ('<i class="s">', [stop]), ('<i class="t">', [k])):
            size = sum(fold in chosen for fold in FOLDS.values())
            assert row.count(mark) == size and str(size) in label


def test_the_grey_cards_are_the_people_who_decide_when_training_stops():
    stop, _ = fold_roles(FOLDS["122"], load_config().cv.n_folds)
    stopping = [p["record"] for p in SCENES["people"] if p["part"] == "stop"]
    assert sorted(stopping) == sorted(name for name, fold in FOLDS.items() if fold == stop)
    assert "The grey cards only decide when training stops." in words(section(STORY, "trap"))


def test_the_confusion_matrix_is_the_saved_one():
    path = REPO_ROOT / "results" / "analysis" / "site_counts.json"
    counts = json.loads(path.read_text(encoding="utf-8"))
    saved = np.array(counts["served_network_on_the_test_half"]["matrix"])[:, [0, 2, 1, 3]][
        [0, 2, 1, 3]
    ]  # the page puts ventricular before early
    table = re.search(r'<table id="mx">.*?</table>', RESULTS, re.S).group(0)
    cells = re.findall(r'<i( class="ok")? style="--s:([\d.]+)%">.*?>([\d,]+)</span>', table)
    assert [int(n.replace(",", "")) for *_, n in cells] == saved.ravel().tolist()
    for i, (right, side, _) in enumerate(cells):
        row = saved[i // 4]
        assert bool(right) == (i // 4 == i % 4)
        assert (float(side) / 100) ** 2 == pytest.approx(row[i % 4] / row.sum(), abs=0.002)


def test_patient_232_is_told_with_its_false_alarms_and_no_certain_cause():
    text = words(section(STORY, "one"))
    assert "False alarms on the other 318 beats went from 0 to 1." in text
    assert "This is the likely reason, not a proven one." in words(section(RESULTS, "fails"))


def test_the_answers_to_the_questions_are_the_registered_ones():
    answers = re.findall(r"</h3><strong>([^<]+)</strong>", section(RESULTS, "asked"))
    assert answers == ["No clear cost", "No verdict", "Yes", "No clear difference"]
    for name in ("gbm", "cnn"):
        assert NUMBERS[f"h1.{name}.verdict"]["text"] == "not supported"
        assert NUMBERS[f"h3.{name}.verdict"]["text"] == "supported"
    assert "h2.verdict" not in NUMBERS  # descriptive only
    assert NUMBERS["h4.gbm_causal_rr2.verdict"]["text"] == "inconclusive"
    assert not re.search(r"(?:fix|change)\s+(?:has\s+)?fail|did not work", words(RESULTS + STORY))


def test_the_typed_labels_of_the_minute_match_its_data():
    page = json.loads((SITE_DIR / "data" / "five.json").read_text(encoding="utf-8"))[0]
    counted = [NUMBERS[f"minute.232.{part}"]["text"] for part in ("wrong", "n")]
    assert page["record"] == "232" and len(page["bad"]) == int(counted[0])
    assert f"{counted[0]} of its {counted[1]} heartbeats are red" in STORY
    results = json.loads((SITE_DIR / "data" / "results.json").read_text(encoding="utf-8"))["pages"]
    assert len(results) == 22 and sum(not page["bad"] for page in results) == 11
    assert "Half of them have none." in words(RESULTS)


def test_the_name_stands_only_in_the_footer():
    for page in (STORY, RESULTS):
        body = page[page.index("<body") :]
        assert "Mogare" not in body[: body.index("<footer")]
        assert "BeatShift by Tejas Mogare." in body


@pytest.mark.parametrize("page", [STORY, RESULTS], ids=PAGES)
def test_the_data_and_both_registrations_are_credited(page):
    footer = page[page.index("<footer") :]
    for name in ("C2F305", "C2V88N", "C2V30W"):
        assert f'{name}"' in footer
    assert "Data from PhysioNet (ODC-By 1.0)" in footer
    assert "Research software, not for diagnosis." in footer
    for plan in ("jrh3p", "fxtqj"):
        assert f'href="https://osf.io/{plan}"' in page


def test_the_pages_load_nothing_from_other_sites():
    tags = re.findall(r"<(?:script|link|img|source|iframe)\b[^>]*>", STORY + RESULTS)
    assert tags and not [tag for tag in tags if "http" in tag]
    assert set(re.findall(r"https?://[^\"'`]+", "".join(SCRIPTS.values()))) == {
        "http://www.w3.org/2000/svg"
    }
    for sheet in SITE_DIR.glob("*.css"):
        assert "http" not in sheet.read_text(encoding="utf-8")


def test_only_small_files_are_fetched_ahead():
    ahead = re.findall(r'<link rel="(?:prefetch|preload|modulepreload)" href="([^"]+)"', STORY)
    assert "results.html" in ahead and "data/results.json" in ahead
    assert not [name for name in ahead if name.startswith(("model", "vendor/ort"))]
    assert "live.js" not in ahead


def test_the_pages_can_be_kept_when_the_reader_leaves():
    code = "".join(SCRIPTS.values())
    assert not re.search(r"beforeunload|[\"']unload[\"']|onunload", code)


def test_only_the_cards_fold_and_can_play_again():
    for name in ("open", "how", "inside", "trap", "answer", "fooled", "one", "ship", "plan"):
        part = section(STORY, name)
        assert ("history.state?.folded" in part) == (name == "trap")
        assert part.count('class="again"') == (name == "trap")
    assert section(STORY, "how").count('class="still"') == 4
    assert section(STORY, "trap").count('class="still"') == 2
    stage = (SITE_DIR / "scenes" / "stage.js").read_text(encoding="utf-8")
    assert re.findall(r"foldWhenPassed\(.*byId\(\"(\w+)\"\)", stage) == ["trap"]


def test_every_scene_has_a_still_with_words_for_it():
    pictures = re.findall(r'<picture class="still">.*?</picture>', STORY + RESULTS, re.S)
    assert len(pictures) == 11
    for picture in pictures:
        for name in re.findall(r"stills/([\w-]+\.webp)", picture):
            assert (SITE_DIR / "stills" / name).is_file()
        assert 'alt=""' not in picture or "stills/hero.webp" in picture


def test_the_request_and_its_answer_are_the_ones_in_the_readme():
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    request, answer = re.findall(r"<pre>(.*?)</pre>", STORY, re.S)
    assert " ".join(request.replace("\\\n", " ").split()) in readme
    for line in re.sub(r"</?mark>", "", answer).splitlines()[1:-1]:
        assert line.strip().rstrip(",") in readme


def test_the_citation_link_is_the_recorded_doi():
    doi = re.search(r'href="https://doi\.org/(10\.5281/[^"]+)">Cite', RESULTS).group(1)
    assert doi in (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")


def test_links_to_repository_files_and_between_the_pages_exist():
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    for name in re.findall(r"/blob/main/([^\"#]+)", STORY + RESULTS):
        assert name in tracked
    for page, other in ((STORY, RESULTS), (RESULTS, STORY)):
        for place in re.findall(r'href="(?:results|index)\.html#([^"]+)"', page):
            assert f'id="{place}"' in other
        for place in re.findall(r'href="#([^"]+)"', page):
            assert f'id="{place}"' in page


def test_the_demo_loads_only_after_its_button_and_says_what_it_runs_on():
    demo = section(STORY, "ship")
    assert "on three recordings it was trained on" in words(demo)
    for name, code in SCRIPTS.items():
        assert ("vendor/ort" in code) == (name == "live.js")
    assert SCRIPTS["main.js"].count("live.js") == 1
    click = SCRIPTS["main.js"].index('byId("demo-open").addEventListener("click"')
    assert SCRIPTS["main.js"].index('import("./live.js")') > click


def test_the_demo_calls_an_answer_unsure_by_the_served_rule():
    metadata = json.loads(MODEL_FILE.with_name("metadata.json").read_text(encoding="utf-8"))
    assert LIVE["threshold"] == 1 - metadata["conformal"]["q"]


def test_the_live_inputs_give_the_stored_python_output():
    session = ort.InferenceSession(str(MODEL_FILE), providers=["CPUExecutionProvider"])
    for strip in LIVE["live"]:
        window = np.array([b["window"] for b in strip["beats"]], dtype=np.float32)[:, None, :]
        rr = np.array([b["rr"] for b in strip["beats"]], dtype=np.float32)
        proba = session.run(["proba"], {"window": window, "rr": rr})[0]
        stored = np.array([b["python"] for b in strip["beats"]])
        np.testing.assert_allclose(proba, stored, atol=1e-6)


@needs_packages
def test_the_browser_runtime_matches_python():
    script = REPO_ROOT / "tests" / "site" / "parity.mjs"
    args = [str(NPM_DIR / "node_modules"), str(MODEL_FILE), str(LIVE_FILE)]
    result = subprocess.run(
        [shutil.which("node"), str(script), *args], capture_output=True, text=True, check=True
    )
    report = json.loads(result.stdout)
    assert report["beats"] == sum(len(strip["beats"]) for strip in LIVE["live"])
    assert report["largest"] < 1e-4


@needs_packages
def test_the_hosted_libraries_ship_with_their_licences(tmp_path):
    copy_vendor_files(tmp_path)
    assert "MIT License" in (tmp_path / "vendor/three/LICENSE").read_text(encoding="utf-8")
    runtime = json.loads((tmp_path / "vendor/ort/package.json").read_text(encoding="utf-8"))
    assert runtime["license"] == "MIT"
    for name, file in FONTS.items():
        assert (tmp_path / "fonts" / file).is_file()
        licence = (tmp_path / "fonts" / f"{name}-LICENSE.txt").read_text(encoding="utf-8")
        assert "SIL OPEN FONT LICENSE" in licence.upper()


def test_the_build_copies_every_script_of_the_site():
    assert set(SCRIPTS) == {n for n in [*SITE_FILES, *SCENE_FILES] if n.endswith(".js")}


@pytest.mark.skipif(not (BUILD_DIR / "index.html").is_file(), reason="needs a built site")
def test_every_file_the_built_site_names_is_in_it():
    kinds = "html|css|js|mjs|json|webp|svg|woff2|wasm|onnx"
    names = re.compile(rf"""["'(, ]((?:\.{{1,2}}/)*[\w./-]+\.(?:{kinds}))(?=["')#, ])""")
    checked = set()
    for path in BUILD_DIR.rglob("*"):
        if path.suffix not in (".html", ".css", ".js") or "vendor" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        text = re.sub(r"https?://[^\s\"']+|<pre.*?</pre>|\n\s*//[^\n]*", " ", text, flags=re.S)
        for name in names.findall(text):
            # A script's imports are named from its own folder, its data from the page.
            assert (path.parent / name).is_file() or (BUILD_DIR / name).is_file(), (path.name, name)
            checked.add(name)
    assert len(checked) > 40
    # These are named by scripts only at run time, or by an absolute address.
    for name in ["share.png", *(f"scenes/{scene}" for scene in SCENE_FILES)]:
        assert (BUILD_DIR / name).is_file(), name


@needs_packages
def test_the_share_card_is_drawn_and_named_in_both_pages(tmp_path):
    name = FONTS["atkinson-hyperlegible-next"]
    package = NPM_DIR / "node_modules" / "@fontsource-variable" / "atkinson-hyperlegible-next"
    (tmp_path / "fonts").mkdir()
    shutil.copyfile(package / "files" / name, tmp_path / "fonts" / name)
    draw_share_card(tmp_path)
    with Image.open(tmp_path / "share.png") as picture:
        assert picture.size == (1200, 630)
    for page in (STORY, RESULTS):
        assert 'property="og:image" content="https://' in page
        assert 'name="twitter:card" content="summary_large_image"' in page
