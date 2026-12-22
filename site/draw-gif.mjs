// Records the cards scene of the story page as the animated picture at the top of the README.
// Needs Playwright and sharp, and a served build of the site:
//   node site/draw-gif.mjs http://127.0.0.1:8766/ reports/figures/cards.gif
import { chromium } from "playwright";
import sharp from "sharp";

const [site, file] = process.argv.slice(2);
const SIZE = { width: 820, height: 620 };
const BAR = 57; // the page's top bar, cut off
const STEPS = 36;
const [FIRST, LAST] = [0.15, 0.76]; // how far the section is scrolled when the dealing starts and ends
// A phone shows the picture at under half size, so the words under the scores are larger than on
// the page. The paragraph and the button are left out: neither works in a picture.
const LOOK = `
  #trap .pair > p, #trap .again { display: none !important }
  #trap .pair small, #trap .tray { font-size: 27px !important; font-weight: 600; line-height: 1.2 }
  #trap #apart { transition: none !important }
`;

const browser = await chromium.launch({ channel: "chromium", args: ["--use-angle=d3d11", "--ignore-gpu-blocklist"] });
const page = await browser.newPage({ viewport: SIZE });
await page.goto(site);
await page.waitForFunction(() => !document.querySelector("#trap .again").disabled); // the cards are ready
await page.addStyleTag({ content: LOOK });
await page.setViewportSize({ ...SIZE, width: SIZE.width + 1 }); // the scene measures its place again
await page.setViewportSize(SIZE);

const frames = [];
for (let i = 0; i <= STEPS; i++) {
  await page.evaluate(([share, bar]) => {
    const node = document.getElementById("trap");
    scrollTo(0, node.offsetTop - bar + share * (node.offsetHeight - innerHeight + bar));
  }, [FIRST + ((LAST - FIRST) * i) / STEPS, BAR]);
  await page.waitForTimeout(1100); // the scene glides to the new place
  frames.push(await page.screenshot({ clip: { x: 0, y: BAR, width: SIZE.width, height: SIZE.height - BAR } }));
}
await browser.close();

// The finished picture comes first, so that a picture that does not play still shows both scores.
const delay = [2000, 900, ...Array(STEPS - 1).fill(100), 1500];
await sharp([frames.at(-1), ...frames], { join: { animated: true } })
  .gif({ delay, loop: 0, colours: 16, dither: 0, effort: 10, interFrameMaxError: 6 })
  .toFile(file);
