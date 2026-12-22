// Draws the still pictures that stand in for the 3D scenes when there is no motion, no WebGL or
// no JavaScript. Needs Playwright and sharp, and a served build of the site:
//   node site/draw-stills.mjs http://127.0.0.1:8766/ site/stills
import path from "node:path";
import { chromium } from "playwright";
import sharp from "sharp";

const [site, folder] = process.argv.slice(2);
const SIZES = { "": { width: 1440, height: 900 }, "-tall": { width: 390, height: 844 } };
const HERO = { "": { width: 1440, height: 450 }, "-tall": { width: 390, height: 330, kept: 272 } };
// Each picture: its section, how far that is scrolled, and the part of the screen that is kept.
const PICTURES = {
  "how-1": ["#how", 0.14, [0.18, 0.72]],
  "how-2": ["#how", 0.34, [0.18, 0.76]],
  "how-3": ["#how", 0.62, [0.18, 0.76]],
  "how-4": ["#how", 1, [0.1, 0.76]],
  "cards-1": ["#trap", 0, null],
  "cards-2": ["#trap", 1, null],
};
const HIDE = "#how .stage, #trap h2, #trap .pair, #open .foot, #bar { visibility: hidden }";
// Beside each other the two wide card pictures are shown at under half size.
const LABELS = ".tray { font-size: 38px; transform: translateY(-34px) }";

async function save(name, shot) {
  await sharp(await shot).webp({ quality: 82 }).toFile(path.join(folder, `${name}.webp`));
}

// The whole ribbon in a low, wide frame, without the words that stand on it in the moving version.
async function hero(page, suffix) {
  const { width, height, kept = height } = HERO[suffix];
  await page.setViewportSize({ width: width + 1, height: height + 57 });
  await page.goto(site);
  await page.waitForTimeout(2500);
  await page.addStyleTag({ content: "#bar, #open .foot { visibility: hidden } #open { min-height: calc(100vh - 57px) } #open .foot { position: absolute; bottom: 0; height: 1px; overflow: hidden }" });
  await page.setViewportSize({ width, height: height + 57 });
  await page.waitForTimeout(400);
  await save(`hero${suffix}`, page.screenshot({ clip: { x: 0, y: 57, width, height: kept } }));
}

const browser = await chromium.launch({ args: ["--use-angle=d3d11", "--ignore-gpu-blocklist"] });
for (const [suffix, viewport] of Object.entries(SIZES)) {
  const page = await browser.newPage({ viewport, deviceScaleFactor: suffix ? 2 : 1 });
  await hero(page, suffix);
  const cut = (top, bottom) => page.screenshot({ clip: { x: 0, y: top, width: viewport.width, height: bottom - top } });
  await page.setViewportSize(viewport);
  await page.goto(site);
  await page.waitForTimeout(3000); // all three scenes are ready
  await page.locator("#pause").click();
  await page.addStyleTag({ content: suffix ? HIDE : HIDE + LABELS });
  for (const [name, [section, share, part]] of Object.entries(PICTURES)) {
    const heaps = await page.evaluate(([selector, how]) => {
      const node = document.querySelector(selector);
      scrollTo(0, node.offsetTop - 57 + how * (node.offsetHeight - innerHeight + 57)); // 57: the bar
      const top = document.getElementById("tray-train").getBoundingClientRect().top;
      return [top - 8, document.querySelector(".pair").getBoundingClientRect().top - 4];
    }, [section, share]);
    await page.waitForTimeout(1500);
    const [top, bottom] = part ? part.map((p) => p * viewport.height) : heaps;
    await save(`${name}${suffix}`, cut(Math.round(top), Math.round(bottom)));
  }
  if (!suffix) {
    await page.locator("#disc").scrollIntoViewIfNeeded();
    await page.waitForTimeout(5500);
    await save("patient", page.locator("#disc").screenshot());
  }

  // The minute of patient 232 without the words that stand on it, and the other four people.
  await page.locator("#fooled").scrollIntoViewIfNeeded();
  await page.waitForTimeout(5000);
  await page.addStyleTag({ content: "#fooled .top { visibility: hidden }" });
  const [from, to] = await page.evaluate(() => {
    scrollTo(0, document.getElementById("fooled").offsetTop - 57);
    return [document.querySelector("#fooled .top").getBoundingClientRect().bottom, document.querySelector("#fooled .on").getBoundingClientRect().top];
  });
  await save(`minute${suffix}`, cut(Math.round(from), Math.round(to)));
  await save(`four${suffix}`, page.locator("#four").screenshot());

  // The five people at the end of the results page's opening.
  await page.goto(new URL("results.html", site).href);
  await page.waitForTimeout(4000);
  await page.addStyleTag({ content: "#stage .top, #names, .say { visibility: hidden !important }" });
  const [top, bottom] = await page.evaluate(() => {
    const hall = document.getElementById("hall");
    scrollTo(0, hall.offsetHeight - innerHeight);
    return [64, document.querySelector("#names div").getBoundingClientRect().top - 6];
  });
  await page.waitForTimeout(2000);
  const five = sharp(await cut(top, Math.round(bottom))).trim({ background: "#1f272b", threshold: 12 });
  await five.webp({ quality: 82 }).toFile(path.join(folder, `five${suffix}.webp`));
  await page.close();
}
await browser.close();
