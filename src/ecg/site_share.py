"""The picture shown when a link to the site is posted: the opening strip above the question.
Drawn when the site is built."""

from PIL import Image, ImageDraw, ImageFont

from ecg.config import REPO_ROOT

SIZE = (1200, 630)
GROUND, WORDS = (31, 39, 43), (243, 245, 244)
TITLE = ["Does a heartbeat classifier", "still work on someone new?"]


def draw_share_card(out_dir) -> None:
    """Write share.png beside the pages, with the site's own font."""
    card = Image.new("RGB", SIZE, GROUND)
    with Image.open(REPO_ROOT / "site" / "stills" / "hero.webp") as strip:
        card.paste(strip.convert("RGB").resize((SIZE[0], SIZE[0] * strip.height // strip.width)))
    pen = ImageDraw.Draw(card)
    font_file = str(out_dir / "fonts" / "atkinson-hyperlegible-next-latin-wght-normal.woff2")
    font = ImageFont.truetype(font_file, 74)
    font.set_variation_by_axes([700])
    pen.rectangle([0, 372, *SIZE], fill=GROUND)
    for i, line in enumerate(TITLE):
        pen.text((56, 392 + 80 * i), line, WORDS, font)
    small = ImageFont.truetype(font_file, 30)
    small.set_variation_by_axes([400])
    pen.text((56, 566), "BeatShift: from raw ECG recordings to a tested API", WORDS, small)
    card.save(out_dir / "share.png", optimize=True)
