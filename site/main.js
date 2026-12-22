// The story page: starts the 3D scenes when motion is welcome, plays patient 232 once, and loads
// the demo when someone asks for it. Without this file the page shows still pictures instead.
import { startMinutes } from "./minute.js";
import { markPlayed, played } from "./visit.js";

const root = document.documentElement;
const byId = (id) => document.getElementById(id);
root.classList.add("script");

export function stopMoving() {
  root.classList.remove("moving");
  byId("pause").hidden = true;
}

async function startScenes() {
  try {
    const stage = await import("./scenes/stage.js");
    await stage.start(stopMoving);
  } catch (error) {
    console.info("The scenes could not start, so the pictures stay.", error);
    stopMoving();
  }
}

// Patient 232: one mark per early beat, one turn a minute.
const unpack = (text) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0));

function drawDisc(canvas, beats, share) {
  const size = canvas.clientWidth;
  const scale = Math.min(2, devicePixelRatio || 1);
  if (canvas.width !== Math.round(size * scale)) canvas.width = canvas.height = Math.round(size * scale);
  const pen = canvas.getContext("2d");
  pen.setTransform(scale, 0, 0, scale, 0, 0);
  pen.clearRect(0, 0, size, size);
  const middle = size / 2;
  const inner = size * 0.108;
  const turn = (size * 0.49 - inner) / 25.2;
  const thick = Math.max(2.2, size / 125);
  const marks = { found: new Path2D(), missed: new Path2D() };
  beats.at.forEach((at, i) => {
    const minute = (at - beats.from) / 6000;
    const found = (minute / 25.1 < share ? beats.after : beats.before)[i] === 1;
    const angle = ((at % 6000) / 6000) * Math.PI * 2 - Math.PI / 2;
    const near = inner + minute * turn;
    const far = near + turn * 0.72;
    const path = found ? marks.found : marks.missed;
    path.moveTo(middle + Math.cos(angle) * near, middle + Math.sin(angle) * near);
    path.lineTo(middle + Math.cos(angle) * far, middle + Math.sin(angle) * far);
  });
  const stroke = (path, color, width) => {
    pen.strokeStyle = color;
    pen.lineWidth = width;
    pen.stroke(path);
  };
  stroke(marks.missed, "#c83022", thick);
  stroke(marks.found, "#2c5cc5", thick);
  pen.fillStyle = "#1f272b";
  pen.textAlign = "center";
  const font = '"Digits", "Atkinson Hyperlegible Next", sans-serif';
  pen.font = `700 ${inner * 0.5}px ${font}`;
  pen.fillText("232", middle, middle + inner * 0.08);
  if (inner > 48) {
    pen.font = `400 ${inner * 0.2}px ${font}`;
    pen.fillText("minutes 5 to 30", middle, middle + inner * 0.4);
  }
}

async function startPatient() {
  const canvas = byId("disc");
  const raw = await (await fetch("data/patient.json")).json();
  const beats = { at: new Uint32Array(unpack(raw.at).buffer), from: raw.from_s * 100, before: unpack(raw.before), after: unpack(raw.after) };
  let share = played("patient") ? 1 : 0;
  const draw = () => drawDisc(canvas, beats, share);
  await document.fonts.load('700 40px "Digits"', "0");
  draw();
  new ResizeObserver(draw).observe(canvas);
  const play = () => {
    const began = performance.now();
    const step = (now) => {
      share = Math.min(1, Math.max(0, (now - began - 1200) / 3000));
      draw();
      if (share < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  };
  if (share === 1) return;
  const seen = new IntersectionObserver((entries) => {
    if (!entries.some((entry) => entry.isIntersecting)) return;
    seen.disconnect();
    markPlayed("patient");
    play();
  }, { threshold: 0.5 });
  seen.observe(canvas);
  seen.observe(byId("found"));
}

// The layers of the network turn into view once.
function startSheets() {
  const sheets = byId("sheets");
  const show = () => {
    markPlayed("sheets");
    sheets.classList.add("on");
  };
  if (played("sheets")) show();
  else once(sheets, show, { threshold: 0.35 });
}

function once(node, start, options) {
  new IntersectionObserver(([entry], watch) => {
    if (!entry.isIntersecting) return;
    watch.disconnect();
    start();
  }, options).observe(node);
}

const soon = { rootMargin: "1200px" };
startSheets();
once(byId("fooled"), () => startMinutes().catch((error) => console.info("The minutes did not load.", error)), soon);
if (root.classList.contains("moving")) {
  startScenes();
  once(byId("one"), () => startPatient().catch((error) => {
    console.info("The spiral could not start, so its picture stays.", error);
    byId("disc").parentElement.classList.add("plain");
  }), soon);
}

byId("demo-open").addEventListener("click", async (event) => {
  event.target.disabled = true;
  const note = byId("demo").querySelector("p");
  note.setAttribute("role", "status");
  note.textContent = "Loading the runtime and the model…";
  try {
    const demo = await import("./live.js");
    await demo.open(byId("demo"));
  } catch (error) {
    note.textContent = `That did not load (${error.message}). Press the button to try again.`;
    event.target.disabled = false;
  }
});
