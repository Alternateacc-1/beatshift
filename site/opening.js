// The results page's opening: one strip of ECG, the page it belongs to, 22 such pages in a hall,
// and the network's mistakes in red. The first strip stands in the page itself, so it is drawn at
// once; the recordings and the 3D hall (hall.js) load behind it.
// The rest of the page needs no script, except to mark the section in the menu.
import { INK, squares, trace, unpack } from "./paper.js";
import "./visit.js";

const byId = (id) => document.getElementById(id);
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const clamp = (x, low = 0, high = 1) => Math.min(high, Math.max(low, x));
const mix = (a, b, t) => a + (b - a) * t;
const gently = (x) => {
  const t = clamp(x);
  return t * t * t * (t * (t * 6 - 15) + 10);
};
const ROWS = 10;
const HEADER = 64;
const PAGE = 2.6 / 1.15; // height of a page over its width
const LEAD = "210";

const opening = JSON.parse(byId("opening-row").textContent);
// Until the recordings are here, only the row in the page can be drawn.
let lead = { wave: new Int8Array(ROWS * 720), bad: [] };
lead.wave.set(unpack(opening.wave).subarray(0, 720), opening.row * 720);
let loaded = false;
let hall = null;
let view, at, last;
let running = false;
let before = 0;

const flat = byId("flat");
const words = [...document.querySelectorAll(".say")];
const note = byId("note");

function layout() {
  const [w, h] = [flat.clientWidth, flat.clientHeight];
  const small = w < 800;
  const ratio = Math.min(2, devicePixelRatio || 1);
  flat.width = w * ratio;
  flat.height = h * ratio;
  // Between the header and the words, a page fills the height that is left.
  const text = Math.max(...words.map((part) => part.firstElementChild.offsetHeight)) + (small ? 40 : 76);
  const room = h - HEADER - text;
  view = { w, h, small, ratio, room, page: { y: HEADER + 8, w: (room - 8) / PAGE, h: room - 8 } };
  note.textContent = small
    ? "Its real answers. N: normal, V: ventricular"
    : "Six seconds of a real test recording, with the network’s own answers. N: normal, V: ventricular";
  hall?.layout(view);
  last = null;
}

function answers(pen, x0, y, w, small) {
  pen.textAlign = "center";
  pen.textBaseline = "middle";
  pen.font = `700 ${small ? 12 : 20}px "Digits", "Atkinson Hyperlegible Next", sans-serif`;
  for (const [second, label] of opening.beats) {
    const x = x0 + (second / 6) * w;
    if (label !== "N") {
      pen.beginPath();
      pen.arc(x, y, small ? 9 : 16, 0, 7);
      pen.fillStyle = label === "?" ? "#fff" : "#2c5cc5";
      pen.fill();
      pen.lineWidth = 1.6;
      pen.strokeStyle = label === "?" ? INK : "#2c5cc5";
      pen.stroke();
    }
    pen.fillStyle = label === "N" || label === "?" ? INK : "#fff";
    pen.fillText(label, x, y + 1);
  }
}

// From one row of the page at full width (t = 0) to the whole page (t = 1).
function drawStrip(t) {
  const { w: width, h: height, small, ratio, page } = view;
  const pen = flat.getContext("2d");
  const near = Math.min(1200, width - 48);
  const k = gently(t);
  const w = mix(near, page.w, k);
  const h = w * PAGE;
  const row = h / ROWS;
  const nearRow = (near * PAGE) / ROWS;
  const start = page.y + page.h * 0.46 - nearRow / 2;
  const [x0, y0] = [(width - w) / 2, mix(start - opening.row * nearRow, page.y, k)];
  const grow = gently((t - 0.12) / 0.88);
  const top = mix(opening.row * row, 0, grow);
  const bottom = Math.min(mix((opening.row + 1) * row, h, grow), page.y + page.h - y0);
  const thick = mix(small ? 1.6 : 2.6, Math.max(1, (2.5 * page.w) / 560), k);

  pen.setTransform(ratio, 0, 0, ratio, 0, 0);
  pen.clearRect(0, 0, width, height);
  pen.save();
  pen.translate(x0, y0);
  pen.beginPath();
  pen.rect(0, top, w, bottom - top);
  pen.clip();
  squares(pen, w, h, w / 30, 0.34, Math.max(0.5, thick * 0.4));
  trace(pen, { page: lead, seconds: 6, rows: ROWS, w, tall: row, base: 0.56, reach: 0.4 }, thick);
  pen.restore();
  const print = 1 - clamp(t / 0.18);
  if (print > 0) {
    pen.globalAlpha = print;
    answers(pen, x0, y0 + (opening.row + 0.86) * row, w, small);
    pen.globalAlpha = 1;
  }
  note.style.transform = `translate(-50%, ${y0 + bottom + 12}px)`;
}

// How far each step of the opening has come. Without motion a step is either done or not.
function steps() {
  const part = (from, to) => {
    const t = clamp((at - from) / (to - from));
    return still ? Math.round(t) : t;
  };
  return {
    back: loaded ? part(0.03, 0.2) : 0,
    spread: part(0.2, 0.32),
    walk: still ? 0 : part(0.25, 0.47),
    wall: part(0.43, 0.56),
    red: part(0.58, 0.68),
    out: part(0.81, 0.92),
  };
}

function draw() {
  const step = steps();
  const inHall = hall !== null && step.spread > 0;
  flat.style.visibility = inHall ? "hidden" : "visible";
  byId("gl").style.visibility = inHall ? "visible" : "hidden";
  if (inHall) hall.draw(step);
  else drawStrip(step.back);
  note.classList.toggle("on", !inHall && step.back < 0.05);
  const shown = [step.back < 0.3, step.red < 0.05, step.out < 0.2, true].indexOf(true);
  words.forEach((part, i) => part.classList.toggle("on", i === shown));
  byId("names").classList.toggle("on", inHall && step.out > 0.92);
}

function frame(now) {
  const dt = Math.min(50, now - before);
  before = now;
  const box = byId("hall").getBoundingClientRect();
  const goal = clamp(-box.top / (box.height - view.h));
  const jump = at === undefined || still || box.bottom < 0;
  at = jump ? goal : at + (goal - at) * (1 - Math.exp(-dt / 140));
  if (Math.abs(goal - at) < 2e-5) at = goal;
  if (at !== last && box.bottom >= 0) {
    draw();
    last = at;
  }
  running = at !== goal;
  if (running) requestAnimationFrame(frame);
}

function wake() {
  if (running) return;
  running = true;
  before = performance.now();
  requestAnimationFrame(frame);
}

function redraw() {
  layout();
  wake();
}

function giveUp(error) {
  console.info("The hall could not start, so the picture stands in for it.", error);
  document.documentElement.classList.remove("hall");
  removeEventListener("scroll", wake);
  removeEventListener("resize", resized);
}

function resized() {
  if (flat.clientWidth !== view.w || flat.clientHeight !== view.h) redraw();
}

async function startOpening() {
  redraw();
  addEventListener("scroll", wake, { passive: true });
  addEventListener("resize", resized);
  document.fonts.ready.then(redraw);
  const [{ pages }, { build }] = await Promise.all([
    fetch("data/results.json").then((reply) => reply.json()),
    import("./hall.js"),
  ]);
  for (const page of pages) page.wave = unpack(page.wave);
  lead = pages.find((page) => page.record === LEAD);
  loaded = true;
  redraw();
  byId("gl").addEventListener("webglcontextlost", giveUp);
  hall = await build(byId("gl"), byId("names"), pages, pages.indexOf(lead), view);
  redraw();
}

// The section being read is marked in the menu.
function followSections() {
  const links = [...document.querySelectorAll("#map ol a")];
  const sections = links.map((link) => document.querySelector(link.hash));
  const menu = document.querySelector("#map ol");
  let here = -1;
  const mark = () => {
    const now = sections.findLastIndex((section) => section.getBoundingClientRect().top < innerHeight * 0.4);
    if (now === here) return;
    here = now;
    links.forEach((link, i) => (i === now ? link.setAttribute("aria-current", "true") : link.removeAttribute("aria-current")));
    menu.scrollTo({ left: now < 0 ? 0 : links[now].offsetLeft - 24 });
  };
  addEventListener("scroll", mark, { passive: true });
  mark();
}

followSections();
if (document.documentElement.classList.contains("hall")) startOpening().catch(giveUp);
