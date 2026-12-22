// The minute of patient 232 that a blue line reads once, and the still minutes of the other four.
import { mistakes, squares, trace, unpack } from "./paper.js";
import { markPlayed, played } from "./visit.js";

const READING_MS = 4000;
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;

function sized(canvas) {
  const scale = Math.min(2, devicePixelRatio || 1);
  const [w, h] = [canvas.clientWidth, canvas.clientHeight];
  canvas.width = w * scale;
  canvas.height = h * scale;
  return { w, h, scale };
}

function readOnce(canvas, page) {
  const section = canvas.parentElement;
  const heading = section.querySelector(".top");
  let share = still || played("minute") ? 1 : 0;
  let view, ahead, read;

  // The whole minute as a picture: grey before it is read, black with red mistakes after.
  function picture(sheet, seen) {
    const layer = document.createElement("canvas");
    layer.width = canvas.width;
    layer.height = canvas.height;
    const pen = layer.getContext("2d");
    pen.scale(view.scale, view.scale);
    squares(pen, view.w, view.h, view.w / sheet.seconds / 5, 0.2, 1);
    trace(pen, sheet, view.w < 700 ? 1.5 : 2.4, seen ? undefined : "#c3cbc9");
    if (seen) mistakes(pen, sheet, view.w < 700 ? 2.4 : 4, 0.17);
    return layer;
  }

  function show() {
    const pen = canvas.getContext("2d");
    pen.drawImage(share === 1 ? read : ahead, 0, 0);
    if (share === 1) return;
    const { rows, tall, top } = view;
    const row = Math.min(rows - 1, Math.floor(share * rows));
    const x = (share * rows - row) * view.w;
    const uncover = (y, w, h) => {
      const box = [0, y, w, h].map((v) => Math.round(v * view.scale));
      if (box[2] && box[3]) pen.drawImage(read, ...box, ...box);
    };
    uncover(top, view.w, row * tall);
    uncover(top + row * tall, x, tall);
    pen.fillStyle = "#2c5cc5";
    pen.fillRect(x * view.scale, (top + row * tall) * view.scale, 5 * view.scale, tall * view.scale);
  }

  function layout() {
    view = sized(canvas);
    const narrow = view.w < 700;
    const seconds = narrow ? 6 : 12;
    view.rows = 60 / seconds;
    view.top = heading.offsetTop + heading.offsetHeight + (narrow ? 12 : 20);
    view.tall = (section.querySelector(".on").offsetTop - view.top - 10) / view.rows;
    const sheet = { page, seconds, rows: view.rows, w: view.w, tall: view.tall, top: view.top, base: 0.62, reach: 0.54 };
    ahead = share < 1 ? picture(sheet, false) : null;
    read = picture(sheet, true);
    show();
  }
  new ResizeObserver(layout).observe(canvas);
  document.fonts.ready.then(layout);
  if (share === 1) return;

  new IntersectionObserver(([entry], watch) => {
    if (!entry.isIntersecting) return;
    watch.disconnect();
    markPlayed("minute");
    const began = performance.now();
    const step = (now) => {
      share = Math.min(1, Math.max(0, (now - began) / READING_MS));
      show();
      if (share < 1) requestAnimationFrame(step);
      else ahead = null;
    };
    requestAnimationFrame(step);
  }, { threshold: 0.5 }).observe(canvas);
}

// One page per person, cut off by the edge, from the row where most of the mistakes are.
function fourPages(canvas, pages) {
  new ResizeObserver(() => {
    const { w: width, h: height, scale } = sized(canvas);
    const narrow = width < 700;
    const [columns, gap] = narrow ? [2, 14] : [4, 28];
    const h = narrow ? (height - gap) / 2 : height;
    const w = (width - gap * (columns - 1)) / columns;
    const tall = w * 0.24;
    const rows = Math.min(10, Math.ceil(h / tall));
    const pen = canvas.getContext("2d");
    pages.forEach((page, i) => {
      const wrongFrom = (row) => page.bad.filter((at) => at >= row * 6 && at < (row + rows) * 6).length;
      let first = 0;
      for (let row = 1; row <= 10 - rows; row++) if (wrongFrom(row) > wrongFrom(first)) first = row;
      const sheet = { page, seconds: 6, rows, first, w, tall, base: 0.58, reach: 0.42 };
      pen.setTransform(scale, 0, 0, scale, (i % columns) * (w + gap) * scale, Math.floor(i / columns) * (h + gap) * scale);
      pen.save();
      pen.beginPath();
      pen.rect(0, 0, w, h);
      pen.clip();
      squares(pen, w, h, w / 20, 0.26, 0.8);
      trace(pen, sheet, 1.4);
      mistakes(pen, sheet, 2.2, 0.18);
      pen.restore();
    });
  }).observe(canvas);
}

export async function startMinutes() {
  const pages = await (await fetch("data/five.json")).json();
  for (const page of pages) page.wave = unpack(page.wave);
  readOnce(document.getElementById("minute"), pages[0]);
  fourPages(document.getElementById("four"), pages.slice(1));
}
