"""Build the static project site from site/ into a folder that can be served as is.

The two page templates (the story in index.html, the results in results.html) mark every number
with a macro that reads report/numbers.json, so the site prints exactly what docs/RESULTS.md
prints:
- {{n:key}} the exact text;
- {{r:key}} the value rounded to two decimals, without its interval;
- {{r3:key}} the same with its three decimals;
- {{i:key}} only its range: "0.480 to 0.633" or "± 0.014";
- {{h:key}} "98 %" as 98;
- {{p:key}} a score as a percentage: 0.582 as 58;
- {{part:name}} a figure or a table from site_charts.py;
- {{still:name}} the picture that stands in for a 3D scene.
The ONNX runtime, three.js and the fonts come from the pinned npm packages in site/package.json
and are copied in here with their licences, so the pages make no request to another site.
"""

import html
import json
import re
import shutil
import subprocess

from ecg.config import REPO_ROOT
from ecg.published_numbers import NUMBERS_PATH
from ecg.site_charts import pieces, still
from ecg.site_share import draw_share_card

SITE_DIR = REPO_ROOT / "site"
NPM_DIR = REPO_ROOT / ".tools" / "site-npm"
BUILD_DIR = REPO_ROOT / ".tools" / "site-build"
MODEL_FILE = REPO_ROOT / "models" / "ecg_cnn_causal_v1" / "model.onnx"
PAGES = ["index.html", "results.html"]
MACRO = re.compile(r"\{\{(n|r|r3|i|h|p):([A-Za-z0-9_.]+)\}\}")
PART = re.compile(r"\{\{part:([a-z0-9-]+)\}\}")
STILL = re.compile(r"\{\{still:([a-z0-9-]+)\}\}")
SITE_FILES = [
    *("base.css", "story.css", "results.css", "favicon.svg"),
    *("main.js", "minute.js", "live.js", "opening.js", "hall.js", "paper.js", "visit.js"),
]
SCENE_FILES = ["stage.js", "fold.js", "ribbon.js", "model.js", "cards.js"]
ORT_FILES = ["ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]
# npm package: its variable font file. The second is only for digits: the zero of the first has a
# slash and no plain form.
FONTS = {
    "atkinson-hyperlegible-next": "atkinson-hyperlegible-next-latin-wght-normal.woff2",
    "archivo": "archivo-latin-wght-normal.woff2",
}


def read_template(name: str, numbers: dict) -> str:
    """A page template with its figures filled in; they may hold number macros of their own."""
    parts = pieces(numbers)
    text = (SITE_DIR / name).read_text(encoding="utf-8")
    text = PART.sub(lambda match: parts[match.group(1)], text)
    return STILL.sub(lambda match: still(match.group(1)), text)


def shown(kind: str, text: str) -> str:
    """A published text in the form its macro asks for."""
    value, _, spread = text.partition(" ")
    if kind == "r":
        return f"{float(value.replace('−', '-')):.2f}"
    if kind == "r3":
        return value.removeprefix("+")
    if kind == "i":
        return spread.strip("[]").replace(", ", " to ")
    if kind == "p":
        return f"{100 * float(value):.0f}"
    if kind == "h":
        return text.removesuffix(" %")
    return text


def render(template: str, numbers: dict) -> str:
    """Fill in the numbers."""

    def number(match: re.Match) -> str:
        kind, key = match.groups()
        text = html.escape(shown(kind, numbers[key]["text"]))
        return f'<span class="num" data-key="{key}">{text}</span>'

    page = MACRO.sub(number, template)
    if "{{" in page:
        raise ValueError("unfilled placeholder left in the page")
    return page


def install_packages() -> None:
    """Install the pinned site packages into .tools/site-npm unless they are already there."""
    NPM_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("package.json", "package-lock.json"):
        shutil.copyfile(SITE_DIR / name, NPM_DIR / name)
    modules = NPM_DIR / "node_modules"
    fonts = [modules / "@fontsource-variable" / name for name in FONTS]
    if not all(path.is_dir() for path in [*fonts, modules / "three"]):
        npm = shutil.which("npm")
        if npm is None:
            raise RuntimeError("npm is needed once to fetch the runtimes and the fonts")
        subprocess.run(
            [npm, "ci", "--ignore-scripts", "--no-audit", "--no-fund"], cwd=NPM_DIR, check=True
        )


def copy_vendor_files(out_dir) -> None:
    modules = NPM_DIR / "node_modules"
    (out_dir / "vendor" / "ort").mkdir(parents=True)
    for name in ORT_FILES:
        shutil.copyfile(
            modules / "onnxruntime-web" / "dist" / name, out_dir / "vendor" / "ort" / name
        )
    # The package ships no licence file; its package.json records the MIT licence.
    shutil.copyfile(
        modules / "onnxruntime-web" / "package.json", out_dir / "vendor" / "ort" / "package.json"
    )
    (out_dir / "vendor" / "three").mkdir()
    for name in ("build/three.module.min.js", "LICENSE"):
        file = out_dir / "vendor" / "three" / name.rsplit("/", 1)[-1]
        shutil.copyfile(modules / "three" / name, file)
    (out_dir / "fonts").mkdir()
    for name, file in FONTS.items():
        package = modules / "@fontsource-variable" / name
        shutil.copyfile(package / "files" / file, out_dir / "fonts" / file)
        shutil.copyfile(package / "LICENSE", out_dir / "fonts" / f"{name}-LICENSE.txt")


def build_site(out_dir=BUILD_DIR) -> None:
    """Write the finished site to out_dir, replacing what was there."""
    numbers = json.loads(NUMBERS_PATH.read_text(encoding="utf-8"))
    install_packages()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "data").mkdir(parents=True)
    for name in SITE_FILES:
        shutil.copyfile(SITE_DIR / name, out_dir / name)
    for name in SCENE_FILES:
        (out_dir / "scenes").mkdir(exist_ok=True)
        shutil.copyfile(SITE_DIR / "scenes" / name, out_dir / "scenes" / name)
    for name in PAGES:
        page = render(read_template(name, numbers), numbers)
        (out_dir / name).write_text(page, encoding="utf-8", newline="\n")
    for path in sorted((SITE_DIR / "data").iterdir()):
        shutil.copyfile(path, out_dir / "data" / path.name)
    shutil.copytree(SITE_DIR / "stills", out_dir / "stills")
    (out_dir / "model").mkdir()
    shutil.copyfile(MODEL_FILE, out_dir / "model" / "model.onnx")
    copy_vendor_files(out_dir)
    draw_share_card(out_dir)
    print(f"site: {out_dir}")
