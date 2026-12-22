"""The site's figures and tables, written as HTML and SVG when the site is built.

Every shape takes its size from a published number or from the saved recordings, so a picture
cannot differ from the number beside it, and the pages need no script to show them.
"""

import base64
import io
import json
import math

import numpy as np
from PIL import Image

from ecg.config import REPO_ROOT, RESULTS_DIR, load_config
from ecg.cv import fold_roles

SITE_URL = "https://alternateacc-1.github.io/beatshift/"
DRAWN_DIR = REPO_ROOT / "site" / "drawn"
INK, PAPER, GRID = "#1f272b", "#fcfcfa", "#f0d3cf"
BLUE, RED, GREY = "#2c5cc5", "#c83022", "#cfd6d4"
PALE_BLUE, LIGHT, ORANGE = "#6a97f5", "#f3f5f4", "#ffc98a"
TYPES = {"N": "Normal", "V": "Ventricular", "S": "Early", "F": "Fusion"}
AROUND = "VFSN"  # the quarters of a circle, clockwise from the top
MODEL_NAMES = {"trees": "decision trees", "network": "neural network"}

# The tests in the order of the page: name, what was scored, and each model's numbers.
TESTS = [
    ("Practice, patients mixed", "the wrong way to test", "leaky.gbm_offline", None),
    ("Practice, patients apart", "22 training recordings", "cv.gbm_offline", "cv.cnn_causal"),
    ("The main test", "22 recordings, MIT‑BIH", "ds2.gbm_offline", "ds2.cnn_causal"),
    ("Another hospital", "32 patients, INCART", "incart.gbm_offline", "incart.cnn_causal"),
    ("A third database", "78 recordings, SVDB", "svdb.gbm_offline", "svdb.cnn_causal"),
]
# The registered questions: question, answer, the circles (model, before, after) and the exact
# numbers. "before" and "after" name a set of F1 values and the score they average to.
QUESTIONS = [
    (
        "Does the score drop if the model cannot look ahead to later beats?",
        "No clear cost",
        [
            ("trees", ("ds2.gbm_offline", ""), ("ds2.gbm_causal", "")),
            ("network", ("ds2.cnn_offline", ""), ("ds2.cnn_causal", "")),
        ],
        "Change: trees {{r3:h1.gbm.macro_f1_diff}} ({{i:h1.gbm.macro_f1_diff}}), network "
        "{{r3:h1.cnn.macro_f1_diff}} ({{i:h1.cnn.macro_f1_diff}}). The ranges include zero, and "
        "also a small loss.",
    ),
    (
        "Do the trees lose more than the network at another hospital?",
        "No verdict",
        [
            ("trees", ("ds2.gbm_offline", ""), ("incart.gbm_offline", "")),
            ("network", ("ds2.cnn_offline", ""), ("incart.cnn_offline", "")),
        ],
        "There are too few patients to judge, as I noted before the test. The beats are a "
        "different mix, so higher scores do not mean the models generalise better. Here, both "
        "models read the whole recording.",
    ),
    (
        "Does it help to label 100 of the patient’s own beats first?",
        "Yes",
        [
            (
                "trees",
                ("h3_k0.gbm_causal", "h3.gbm.f1_k0"),
                ("h3_k100.gbm_causal", "h3.gbm.f1_k100"),
            ),
            (
                "network",
                ("h3_k0.cnn_causal", "h3.cnn.f1_k0"),
                ("h3_k100.cnn_causal", "h3.cnn.f1_k100"),
            ),
        ],
        "Gain: trees {{r3:h3.gbm.gain_k100}} ({{i:h3.gbm.gain_k100}}), network "
        "{{r3:h3.cnn.gain_k100}} ({{i:h3.cnn.gain_k100}}). Scored after minute 5. Without "
        "patient 232, the trees gain {{r:h3.gbm.gain_k100_no232}} and the network shows no clear "
        "gain.",
    ),
    (
        "Does a better measure of the usual rhythm fix early beats?",
        "No clear difference",
        [
            (
                "trees",
                ("svdb.gbm_causal", "svdb.gbm_causal.macro_f1_nsv"),
                ("svdb.gbm_causal_rr2", "svdb.gbm_causal_rr2.macro_f1_nsv"),
            )
        ],
        "Change: {{r3:h4.gbm_causal_rr2.diff}} before rounding ({{i:h4.gbm_causal_rr2.diff}}). "
        "The idea came from patient 232. I tested it on 78 new recordings, with fusion beats left "
        "out.",
    ),
]
KINDS = {
    "N": ("The heart’s regular beat.", "{{n:matrix.N.N}} of {{n:true.N}} found."),
    "V": (
        "Starts in the lower chambers. It has a different shape, so it is easy to spot.",
        "{{n:matrix.V.V}} of {{n:true.V}} found.",
    ),
    "S": (
        "Starts in the upper chambers, too soon. Its shape is nearly normal, so the main clue is "
        "timing.",
        "{{n:matrix.S.S}} of {{n:true.S}} found. That is {{h:early_232.share}}% in patient "
        "232, who has {{n:early_232.n_beats}} of them, and {{h:early_others.share}}% in everyone "
        "else.",
    ),
    "F": (
        "A normal and a ventricular beat at the same moment. Here it looks almost normal.",
        "{{n:matrix.F.F}} of {{n:true.F}} found. {{n:f213.n_beats}} of them come from one person.",
    ),
}
PUBLISHED = [
    ("de Chazal 2004", "ext.dechazal", ""),
    ("Mondéjar-Guerra 2019", "ext.mondejar", ""),
    ("Saenz-Cogollo 2020", "ext.saenz", ""),
    ("Alforja 2026", "ext.alforja", ""),
    ("My trees", "ds2.gbm_offline", "me"),
    ("My network", "ds2.cnn_causal", "me net"),
]


def score(key: str, numbers: dict) -> float:
    """The value at the start of a published text such as "0.534 [0.480, 0.633]"."""
    return float(numbers[key]["text"].split(" ")[0].replace("−", "-"))


def whole(text: str) -> int:
    return int(text.replace(",", ""))


def drawn(name: str) -> dict:
    return json.loads((DRAWN_DIR / name).read_text(encoding="utf-8"))


def sector_values(name: str, numbers: dict, types: str = AROUND) -> list[float]:
    return [score(f"types.{name}.{cls}", numbers) for cls in types]


def _on_circle(k: int, n: int, radius: float) -> str:
    angle = 2 * math.pi * k / n - math.pi / 2
    return f"{100 + radius * math.cos(angle):.2f} {100 + radius * math.sin(angle):.2f}"


def _arc(k: int, n: int, value: float) -> tuple[str, str]:
    """The start of a sector's outer edge and the edge itself. The filled AREA is the value."""
    radius = 98 * math.sqrt(value)
    end = _on_circle(k + 1, n, radius)
    return _on_circle(k, n, radius), f"A{radius:.2f} {radius:.2f} 0 0 1 {end}"


def circle(
    values: list[float],
    label: str,
    fill: str = INK,
    before: list[float] | None = None,
    striped: bool = False,
    extra: str = "",
    box: str = "0 0 200 200",
) -> str:
    """A score as a circle: each beat type owns an equal sector and fills its F1 of the sector's
    area, so the filled part of the whole circle is their average, macro-F1.

    With before, what was gained is orange and what was lost has a dashed orange edge.
    """
    n, shapes = len(values), ""

    def sector(k: int, value: float, color: str) -> str:
        if not value:
            return ""
        start, edge = _arc(k, n, value)
        return f'<path class="sector" d="M100 100L{start}{edge}Z" fill="{color}"/>'

    color = "url(#stripes)" if striped else fill
    for k, value in enumerate(values):
        was = before[k] if before else value
        if value > was:
            shapes += sector(k, value, ORANGE)
        elif value < was:
            start, edge = _arc(k, n, was)
            shapes += (
                f'<path d="M{start}{edge}" fill="none" stroke="{ORANGE}" stroke-width="3" '
                'stroke-dasharray="7 5"/>'
            )
        shapes += sector(k, min(value, was), color)
    lines = "".join(f"M100 100L{_on_circle(k, n, 99)}" for k in range(n))
    stripes = (
        '<pattern id="stripes" width="7" height="7" patternUnits="userSpaceOnUse" '
        f'patternTransform="rotate(35)"><rect width="3" height="7" fill="{fill}"/></pattern>'
        if striped
        else ""
    )
    return (
        f'<svg class="arc" viewBox="{box}" role="img" aria-label="{label}">{stripes}'
        f'<circle cx="100" cy="100" r="98" fill="var(--disc)"/>{shapes}'
        f'<path d="{lines}" stroke="var(--gap)" stroke-width="3"/>{extra}</svg>'
    )


def main_circle(numbers: dict, labelled: bool = True) -> str:
    """The served network's score on the main test, with or without the beat types' names."""
    values = sector_values("ds2.cnn_causal", numbers)
    share = f"{score('ds2.cnn_causal.macro_f1', numbers):.0%}"
    if not labelled:
        return circle(values, f"{share} of a circle filled", PALE_BLUE)
    words, said = "", []
    for x, y, side, cls in (
        (-6, 38, "end", "N"),
        (206, 38, "start", "V"),
        (-6, 160, "end", "S"),
        (206, 160, "start", "F"),
    ):
        key = f"types.ds2.cnn_causal.{cls}"
        value = f"{score(key, numbers):.2f}"
        said.append(f"{TYPES[cls].lower()} {value}")
        words += (
            f'<text x="{x}" y="{y}" text-anchor="{side}" fill="{LIGHT}" font-size="9.5" '
            f'font-weight="700">{TYPES[cls]}<tspan class="num" data-key="{key}" x="{x}" '
            f'dy="11.5" font-weight="400" fill="#b9c2c5">{value}</tspan></text>'
        )
    label = f"The network’s score as a circle: {', '.join(said)}. Together {share} is filled."
    return circle(values, label, PALE_BLUE, extra=words, box="-52 -4 306 208")


def small_circle(name: str, numbers: dict, striped: bool = False) -> str:
    """The circle beside one of the two scores of the cards on the story page."""
    text = f"{score(f'{name}.macro_f1', numbers):.0%} of a circle filled"
    return circle(sector_values(name, numbers), text, striped=striped)


def scores_grid(numbers: dict) -> str:
    """Every test of both models as circles."""
    out = ""
    for title, about, trees, network in TESTS:
        cells = ""
        for kind, name in (("trees", trees), ("network", network)):
            if name is None:
                cells += '<p class="m no">The network was never tested this way.</p>'
                continue
            value = f"{score(f'{name}.macro_f1', numbers):.2f}"
            label = f"{title}, {MODEL_NAMES[kind]}: {value}"
            fill = BLUE if kind == "network" else INK
            shape = circle(sector_values(name, numbers), label, fill, striped=network is None)
            cells += (
                f'<div class="m {kind}">{shape}<p class="big">{{{{r:{name}.macro_f1}}}}</p></div>'
            )
        out += f"<div><header><h3>{title}</h3><small>{about}</small></header>{cells}</div>"
    return f'<div id="grid">{out}</div>'


def scores_table(numbers: dict) -> str:
    """The same scores with three decimals and their ranges."""
    rows = ""
    for i, (title, about, *names) in enumerate(TESTS):
        cells = ""
        for kind, name in zip(("trees", "network"), names, strict=True):
            if name is None:
                cells += '<td class="none">not run</td>'
                continue
            key = f"{name}.macro_f1"
            cells += f'<td class="v {kind}">{{{{r3:{key}}}}}<small>{{{{i:{key}}}}}</small></td>'
        main = ' class="main"' if i in (0, 2) else ""
        rows += f'<tr{main}><th scope="row">{title}<small>{about}</small></th>{cells}</tr>'
    return (
        '<table id="sc"><thead><tr><td></td><th scope="col">Decision trees</th>'
        f'<th scope="col">Neural network</th></tr></thead><tbody>{rows}</tbody></table>'
    )


def questions(numbers: dict) -> str:
    """The registered questions: each answer, and what the change did to the circles."""
    out = ""
    for ask, answer, changes, note in QUESTIONS:
        shapes = ""
        for kind, (old, old_key), (new, new_key) in changes:
            old_key, new_key = old_key or f"{old}.macro_f1", new_key or f"{new}.macro_f1"
            three_types = new_key.endswith("_nsv")
            types, macro = ("VSN", "r3") if three_types else (AROUND, "r")
            before, after = (sector_values(name, numbers, types) for name in (old, new))
            places = 3 if three_types else 2
            values = [f"{score(key, numbers):.{places}f}" for key in (old_key, new_key)]
            name = MODEL_NAMES[kind].split()[-1]
            label = f"{MODEL_NAMES[kind].capitalize()}: from {values[0]} to {values[1]}"
            fill = PALE_BLUE if kind == "network" else LIGHT
            shapes += (
                f'<div class="g">{circle(after, label, fill, before)}'
                f"<b>{{{{{macro}:{old_key}}}}} → {{{{{macro}:{new_key}}}}}</b>{name}</div>"
            )
        out += (
            f'<div class="q"><div><h3>{ask}</h3><strong>{answer}</strong></div>'
            f'<div class="gs">{shapes}<small>{note}</small></div></div>'
        )
    return f'<div id="qs">{out}</div>'


def published(numbers: dict) -> str:
    """F1 on ventricular and early beats, here and in four published studies, best first."""
    out = ""
    for title, cls in (
        ("Ventricular beats: similar to published work", "V"),
        ("Early beats: behind three of the four", "S"),
    ):
        rows = ""
        ranked = sorted(PUBLISHED, key=lambda work: -score(f"{work[1]}.{cls}_f1", numbers))
        for name, key, kind in ranked:
            key = f"{key}.{cls}_f1"
            rows += (
                f'<div class="r {kind}" style="--v:{100 * score(key, numbers):.1f}%">'
                f"<span>{name}</span><div><i></i></div>{{{{n:{key}}}}}</div>"
            )
        out += f"<div><h3>{title}</h3>{rows}</div>"
    return f'<div id="pub">{out}</div>'


def matrix(numbers: dict) -> str:
    """The confusion matrix of the served network: a square's area is its share of the row."""
    head = "".join(f'<th scope="col">{name.lower()}</th>' for name in TYPES.values())
    body = ""
    for true, name in TYPES.items():
        counts = [whole(numbers[f"matrix.{true}.{said}"]["text"]) for said in TYPES]
        cells = ""
        for said, count in zip(TYPES, counts, strict=True):
            side = 100 * math.sqrt(count / sum(counts))
            kind = ' class="ok"' if said == true else ""
            over = ' class="w"' if side > 86 else ""
            cells += (
                f'<td><div><i{kind} style="--s:{side:.1f}%"></i>'
                f"<em{over}>{{{{n:matrix.{true}.{said}}}}}</em></div></td>"
            )
        body += f'<tr><th scope="row">{name}</th>{cells}</tr>'
    return f'<table id="mx"><thead><tr><td></td>{head}</tr></thead><tbody>{body}</tbody></table>'


def rounds() -> str:
    """The five rounds: one square per training recording, by what it was used for."""
    n_folds = load_config().cv.n_folds
    folds = json.loads((RESULTS_DIR / "folds.json").read_text(encoding="utf-8"))
    people = sorted(folds, key=lambda name: (folds[name], name))
    out = ""
    for k in range(n_folds):
        stop, _ = fold_roles(k, n_folds)
        kind = {k: "t", stop: "s"}
        parts = [kind.get(folds[name], "") for name in people]
        label = (
            f"Round {k + 1}: {parts.count('')} people train, {parts.count('s')} decide when to "
            f"stop, {parts.count('t')} are tested."
        )
        squares = "".join(f'<i class="{part}"></i>' if part else "<i></i>" for part in parts)
        out += f'<div role="img" aria-label="{label}">{squares}</div>'
    return f'<div id="rounds">{out}</div>'


def _paper(width: float, height: float, step: float = 20) -> str:
    """ECG paper as the back of an SVG."""
    lines = "".join(f"M{x} 0V{height}" for x in range(step, int(width), step))
    lines += "".join(f"M0 {y}H{width}" for y in range(step, int(height), step))
    return (
        f'<rect width="{width}" height="{height}" fill="{PAPER}"/>'
        f'<path d="{lines}" stroke="{GRID}" stroke-width="1"/>'
    )


def _line(xs, ys, color: str, width: float) -> str:
    points = "L".join(f"{x:.1f} {y:.1f}" for x, y in zip(xs, ys, strict=True))
    return (
        f'<path d="M{points}" fill="none" stroke-linejoin="round" stroke="{color}" '
        f'stroke-width="{width}"/>'
    )


def strip(item: dict, start: float, stop: float, width: int, kind: str) -> str:
    """Some seconds of a recording, with the gap before each beat as a block drawn to scale."""
    high, rate = 170, 180
    scale = width / (stop - start)
    wave = np.array(item["wave"])
    first = math.floor(start * rate)
    part = wave[first : math.ceil(stop * rate)]
    xs = ((np.arange(len(part)) + first) / rate - start) * scale
    trace = _line(xs, 118 - part * 92 / np.abs(wave).max(), INK, 2.4)

    blocks, tags, gaps = "", "", []
    for (before, *_), (at, cls, right) in zip(item["beats"], item["beats"][1:], strict=False):
        if at <= start + 0.2 or before >= stop - 0.2:
            continue
        left = max((before - start) * scale, 0) + 2
        wide = min((at - start) * scale, width) - 2 - left
        color = (BLUE if right else RED) if cls == "S" else GREY
        blocks += (
            f'<rect x="{left:.1f}" y="{high + 10}" width="{wide:.1f}" height="38" fill="{color}"/>'
        )
        if before >= start and at <= stop:
            gap = f"{at - before:.2f}"
            gaps.append(gap)
            blocks += (
                f'<text x="{left + wide / 2:.1f}" y="{high + 35}" text-anchor="middle" '
                f'font-size="17" font-weight="700" fill="{"#fff" if cls == "S" else INK}">'
                f"{gap}{' s' if wide > 70 else ''}</text>"
            )
    for at, cls, right in item["beats"]:
        if cls == "S" and start <= at <= stop:
            tags += (
                f'<text x="{(at - start) * scale:.1f}" y="20" text-anchor="middle" font-size="16" '
                f'font-weight="700" fill="{BLUE if right else RED}">early</text>'
            )
    label = f"Recording {item['record']}: gaps between beats of {', '.join(gaps)} seconds."
    return (
        f'<svg class="{kind}" viewBox="0 0 {width} {high + 50}" role="img" aria-label="{label}">'
        f"{_paper(width, high)}{trace}{tags}{blocks}</svg>"
    )


def early_strip(record: str, close_up: tuple[float, float]) -> str:
    """The ten-second strip, and a shorter stretch of it for phones."""
    item = next(s for s in drawn("strips.json")["strips"] if s["record"] == record)
    return strip(item, 0, 10, 1200, "wide") + strip(item, *close_up, 560, "narrow")


def kinds(numbers: dict) -> str:
    """One real beat of each type over a normal beat of the same person, and the share found."""
    items = {item["type"]: item for item in drawn("strips.json")["kinds"]}
    out = ""
    for cls, name in TYPES.items():
        beat, normal = np.array(items[cls]["beat"]), np.array(items[cls]["normal"])
        both = np.concatenate([beat, normal])
        scale = 170 / (both.max() - both.min())
        base = 32 + both.max() * scale
        xs = np.linspace(0, 300, len(beat))
        behind = "" if cls == "N" else _line(xs, base - normal * scale, "#9fb4dc", 5)
        what, count = KINDS[cls]
        label = f"A real {name.lower()} beat" + ("" if cls == "N" else " over a normal beat")
        out += (
            f'<div><svg viewBox="0 0 300 230" role="img" aria-label="{label}">'
            f"{_paper(300, 230)}{behind}{_line(xs, base - beat * scale, INK, 2.6)}</svg>"
            f'<p class="big">{{{{h:found.{cls}}}}}%</p><h3>{name}</h3><p>{what}</p>'
            f"<small>{count}</small></div>"
        )
    return f'<div id="kinds">{out}</div>'


def filters() -> str:
    """How strongly three filters of one network react along two real beats.

    The reaction is a wide line under the beat, as dark as the filter is strong there.
    """
    beats = drawn("inside.json")["beats"]
    waves = [np.array(beat["wave"]) for beat in beats]
    low, high = min(w.min() for w in waves), max(w.max() for w in waves)
    titles = [
        "This one reacts to the climb",
        "This one to the drop",
        "This one to the long dip after it",
    ]
    out = ""
    for k, title in enumerate(titles):
        out += f"<figure><b>{title}</b>"
        for name, beat, wave in zip(("ventricular", "normal"), beats, waves, strict=True):
            xs = np.linspace(0, 360, len(wave))
            ys = 136 - (wave - low) / (high - low) * 122
            stops = "".join(
                f'<stop offset="{2 * i / (len(wave) - 1):.4f}" stop-color="{BLUE}" '
                f'stop-opacity="{v if v >= 0.08 else 0}"/>'
                for i, v in enumerate(beat["reaction"][k][::2])
            )
            name_of = f"react-{name}-{k}"
            label = f"{name.capitalize()} beat, strongest reaction {beat['peak'][k]:.2f}"
            grid = "".join(f"M{x} 0V150" for x in range(20, 360, 20))
            grid += "".join(f"M0 {y}H360" for y in range(20, 150, 20))
            out += (
                f'<div><svg viewBox="0 0 360 150" role="img" aria-label="{label}">'
                f'<path d="{grid}" stroke="{GRID}"/><linearGradient id="{name_of}" '
                f'gradientUnits="userSpaceOnUse" x1="0" x2="360" y1="0" y2="0">{stops}'
                f"</linearGradient>{_line(xs, ys, f'url(#{name_of})', 12)}"
                f"{_line(xs, ys, INK, 2)}</svg><figcaption>{name}</figcaption></div>"
            )
        out += "</figure>"
    return f'<div id="filters">{out}</div>'


def _layer_picture(layer: dict) -> str:
    """One layer's reactions as a small PNG inside the page: white is none, blue is strong."""
    shade = np.frombuffer(base64.b64decode(layer["values"]), np.uint8) / 255
    shade = shade.reshape(layer["rows"], layer["steps"], 1)
    pixels = np.array([246, 247, 246]) - shade * np.array([212, 165, 58])
    file = io.BytesIO()
    Image.fromarray(pixels.round().astype(np.uint8)).save(file, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(file.getvalue()).decode("ascii")


def layers(numbers: dict) -> str:
    """The ventricular beat on its way through the network: every layer's output, the answer."""
    inside = drawn("inside.json")
    wave = np.array(inside["beats"][0]["wave"])
    xs = np.linspace(0, 756, len(wave))
    ys = 550 - (wave - wave.min()) / (wave.max() - wave.min()) * 480
    fine, strong = "", ""
    for i in range(35):
        line = f"M{i * 21.6:.1f} 0V620"
        if 10 + i * 21.6 < 620:
            line += f"M0 {10 + i * 21.6:.1f}H756"
        if i % 5:
            fine += line
        else:
            strong += line
    paper = (
        '<figure><svg viewBox="0 0 756 620" role="img" aria-label="The ventricular beat">'
        f'<path d="{fine}" stroke="#f6e3e1" stroke-width="1.5"/>'
        f'<path d="{strong}" stroke="#eec6c2" stroke-width="1.5"/>{_line(xs, ys, INK, 6)}</svg>'
        "</figure>"
    )
    pictures = "".join(
        f'<figure><img src="{_layer_picture(layer)}" width="{layer["steps"]}" '
        f'height="{layer["rows"]}" alt="Reactions of {layer["rows"]} filters"></figure>'
        for layer in inside["layers"]
    )
    answers = ""
    for cls in ("N", "S", "V", "F"):
        key = f"inside.answer.{cls}"
        share = 100 * score(key, numbers)
        answers += (
            f'<li><b>{TYPES[cls]}</b><i style="--w:{share:.1f}%"></i><span>{{{{r:{key}}}}}</span>'
            "</li>"
        )
    return f'<div id="sheets">{paper}{pictures}<ul id="ans">{answers}</ul></div>'


def gap_bars(numbers: dict) -> str:
    """The gap before the ventricular beat against the last ten gaps."""
    gap, usual = (float(numbers[f"inside.{k}"]["text"].split()[0]) for k in ("gap", "last_ten"))
    return (
        '<div id="gap"><div><span>average of the last 10 gaps</span>'
        '<i style="width:100%">{{n:inside.last_ten}}</i></div>'
        '<div class="now"><span>gap before this beat</span>'
        f'<i style="width:{100 * gap / usual:.1f}%">{{{{n:inside.gap}}}}</i></div></div>'
    )


def opening_row() -> str:
    """The first strip of the results page, small enough to stand in the page itself, so it is
    drawn before anything else has loaded."""
    file = REPO_ROOT / "site" / "data" / "results.json"
    results = json.loads(file.read_text(encoding="utf-8"))
    opening = results["opening"]
    page = next(p for p in results["pages"] if p["record"] == "210")
    row = base64.b64decode(page["wave"])[opening["row"] * 720 : opening["row"] * 720 + 721]
    wave = base64.b64encode(row).decode("ascii")
    return json.dumps({**opening, "wave": wave}, separators=(",", ":"))


def five_people() -> str:
    """The numbers under the five pages of the opening, for the version without motion."""
    out = ""
    for record in ("232", "222", "213", "202", "219"):
        star = "*" if record == "202" else ""
        out += (
            f'<li><span class="big">{{{{n:mistakes.{record}}}}}</span>'
            f'<span class="of">wrong out of {{{{n:beats.{record}}}}}</span>'
            f'<span class="who"><span class="long">patient </span>{record}{star}</span></li>'
        )
    return f"<ol>{out}</ol>"


def share_tags() -> str:
    """What a link to the site shows when it is posted."""
    tags = {
        "og:type": "website",
        "og:url": SITE_URL,
        "og:title": "Does a heartbeat classifier still work on someone new?",
        "og:description": "BeatShift: a heartbeat classifier built from raw ECG recordings to a "
        "tested API, and what its score is worth on people it did not learn from.",
        "og:image": f"{SITE_URL}share.png",
        "og:image:width": "1200",
        "og:image:height": "630",
        "og:image:alt": "A strip of ECG paper with the model’s answers on it, and the question.",
    }
    lines = [f'<meta property="{name}" content="{value}">' for name, value in tags.items()]
    return "\n".join([*lines, '<meta name="twitter:card" content="summary_large_image">'])


# The stills that stand in for the scenes, drawn by site/draw-stills.mjs, and what they show.
STILLS = {
    "hero": "",
    "how-1": "The start of the strip as a sheet of ECG paper, a blue ring above every spike.",
    "how-2": "The first beat’s window lifted out of the strip, its line in blue.",
    "how-3": "The window halfway through 15 glass plates, a blue bar above each one it has passed.",
    "how-4": "The answer card: V, ventricular beat, with the average of the 15 votes per type.",
    "cards-1": "Cards shuffled into two heaps. One person’s blue cards lie in both.",
    "cards-2": "The same cards sorted by person. All blue cards lie on the tested side.",
    "minute": "One minute of patient 232’s ECG. The heartbeats the network got wrong are red.",
    "four": "Four pages of ECG, one per person. The heartbeats the network got wrong are red.",
    "patient": "Twenty-five minutes of patient 232 as a spiral, one turn a minute, one mark "
    "per early beat. After learning, most are found.",
    "five": "Five pages of ECG, one minute each. The heartbeats the network got wrong are red.",
}


def still(name: str) -> str:
    """A picture of a scene: a tall one on phones, a wide one elsewhere."""
    folder, alt = REPO_ROOT / "site" / "stills", STILLS[name]

    def size(file: str) -> str:
        with Image.open(folder / file) as picture:
            return 'width="{}" height="{}"'.format(*picture.size)

    tall = f"{name}-tall.webp"
    source = (
        f'<source media="(max-width: 860px)" srcset="stills/{tall}" {size(tall)}>'
        if (folder / tall).exists()
        else ""
    )
    loading = 'fetchpriority="high"' if name == "hero" else 'loading="lazy"'
    return (
        f'<picture class="still">{source}<img src="stills/{name}.webp" '
        f'{size(f"{name}.webp")} alt="{alt}" {loading}></picture>'
    )


def footer() -> str:
    """The end of both pages: who built it, and where the recordings come from."""
    data = ", ".join(
        f'<a href="https://doi.org/10.13026/{doi}">{name}</a>'
        for name, doi in (("MIT-BIH", "C2F305"), ("INCART", "C2V88N"), ("SVDB", "C2V30W"))
    )
    return (
        '<footer class="quiet"><div class="in"><p>BeatShift by Tejas Mogare. Research software, '
        f"not for diagnosis. Data from PhysioNet (ODC-By 1.0): {data}.</p></div></footer>"
    )


def pieces(numbers: dict) -> dict[str, str]:
    """Everything a page can ask for with {{part:name}}."""
    return {
        "share-tags": share_tags(),
        "footer": footer(),
        "filters": filters(),
        "layers": layers(numbers),
        "gap": gap_bars(numbers),
        "circle-mixed": small_circle("leaky.gbm_offline", numbers, striped=True),
        "circle-apart": small_circle("cv.gbm_offline", numbers),
        "circle-main": main_circle(numbers),
        "circle-small": main_circle(numbers, labelled=False),
        "opening-row": opening_row(),
        "five-people": five_people(),
        "strip-100": early_strip("100", (3.3, 8.2)),
        "strip-232": early_strip("232", (3, 7.9)),
        "kinds": kinds(numbers),
        "scores-grid": scores_grid(numbers),
        "scores-table": scores_table(numbers),
        "questions": questions(numbers),
        "published": published(numbers),
        "matrix": matrix(numbers),
        "rounds": rounds(),
    }
