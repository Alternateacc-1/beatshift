// What the three 3D scenes share: a renderer per canvas, paper, light, and one drawing loop.
// The browser scrolls the page and the canvases with it; a scene only reads how far its section
// has been scrolled. A frame is drawn only for a scene that is on screen and has changed.
import * as THREE from "../vendor/three/three.module.min.js";
import { foldWhenPassed } from "./fold.js";

export { THREE };
export const COLOR = { paper: "#fbfaf8", grid: "#e3b9b6", ink: "#1f272b", accent: "#2c5cc5", ground: "#f5f6f4" };
export const FONT = '"Digits", "Atkinson Hyperlegible Next", sans-serif';
export const phone = innerWidth < 800;
export const clamp = (x, low = 0, high = 1) => Math.min(high, Math.max(low, x));
export const mix = (a, b, t) => a + (b - a) * t;
export const ease = (t) => t * t * (3 - 2 * t);
export const signed = (text) => new Int8Array(Uint8Array.from(atob(text), (c) => c.charCodeAt(0)).buffer);

export function sheet(width, height) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  return [canvas, canvas.getContext("2d")];
}

export function texture(canvas) {
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 8;
  return map;
}

export function lights(scene, x, y, z, span, sky) {
  scene.add(new THREE.HemisphereLight("#fff", "#dfe4e5", sky));
  const sun = new THREE.DirectionalLight("#fff", 1.9);
  sun.position.set(x, y, z);
  sun.castShadow = true;
  sun.shadow.mapSize.setScalar(phone ? 1024 : 2048);
  sun.shadow.bias = -0.002;
  sun.shadow.normalBias = 0.06;
  sun.shadow.radius = 6;
  Object.assign(sun.shadow.camera, { left: -span, right: span, top: span, bottom: -span, near: 1, far: 70 });
  scene.add(sun, sun.target);
  return sun;
}

// ECG paper: small squares, and a stronger line every fifth.
export function paper(pen, width, height, squares) {
  pen.fillStyle = COLOR.paper;
  pen.fillRect(0, 0, width, height);
  pen.strokeStyle = COLOR.grid;
  const step = height / squares;
  for (const strong of [false, true]) {
    pen.globalAlpha = strong ? 0.75 : 0.3;
    pen.lineWidth = Math.max(1, ((strong ? 1.8 : 1) * height) / 256);
    pen.beginPath();
    for (let i = 0; i <= width / step; i++) {
      if ((i % 5 === 0) !== strong) continue;
      pen.moveTo(i * step, 0);
      pen.lineTo(i * step, height);
      if (i > squares) continue;
      pen.moveTo(0, i * step);
      pen.lineTo(width, i * step);
    }
    pen.stroke();
  }
  pen.globalAlpha = 1;
}

export function renderer(canvas) {
  const gl = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
  gl.shadowMap.enabled = true;
  gl.shadowMap.type = THREE.PCFSoftShadowMap;
  return gl;
}

const parts = [];
let running = false;
let last = 0;
let sharpness = phone ? 1.75 : 2;
let slow = 0;

const folded = (part) => part.section.classList.contains("folded");

function size(part) {
  if (folded(part)) return; // it is measured again when it plays again
  const box = part.gl.domElement.parentElement;
  const [width, height] = [box.clientWidth, box.clientHeight];
  part.gl.setPixelRatio(Math.min(sharpness, devicePixelRatio || 1));
  part.gl.setSize(width, height, false);
  part.camera.aspect = width / height;
  part.resize(width, height, width / height < 0.85);
  part.camera.updateProjectionMatrix();
  part.stale = true;
}

// How far a tall section has been scrolled, eased so that a wheel's steps become one move.
function glide(part, dt) {
  const box = part.section.getBoundingClientRect();
  const pinned = part.gl.domElement.parentElement.getBoundingClientRect();
  const room = box.height - pinned.height;
  const goal = room > 0 ? clamp((pinned.top - box.top) / room) : 0;
  const gap = goal - part.at;
  part.at = Math.abs(gap) < 0.0004 ? goal : part.at + gap * (1 - Math.exp(-dt * 8));
  return part.at !== goal;
}

// Plays a scene by the clock instead of the scrolling.
function advance(part, dt) {
  part.at = Math.min(1, part.at + dt / part.seconds);
  if (part.at < 1) return true;
  part.seconds = 0;
  part.over();
  return false;
}

function frame(now) {
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  let more = false;
  for (const part of parts) {
    if (!part.visible || folded(part)) continue;
    const before = part.at;
    const moving = part.section.classList.contains("replay") ? part.seconds > 0 && advance(part, dt) : glide(part, dt);
    if (part.stale || part.at !== before || part.playing) part.draw(part.at, part.playing ? dt : 0);
    part.stale = false;
    more = more || moving || part.playing;
  }
  // A graphics card that cannot keep up gets fewer pixels.
  slow = slow * 0.95 + dt * 0.05;
  if (slow > 0.026 && sharpness > 1) {
    sharpness = Math.max(1, sharpness - 0.5);
    slow = 0;
    parts.forEach(size);
  }
  running = more;
  if (more) requestAnimationFrame(frame);
}

export function wake() {
  if (running) return;
  running = true;
  last = performance.now();
  slow = 0;
  requestAnimationFrame(frame);
}

const idle = () => new Promise((done) => (window.requestIdleCallback ? requestIdleCallback(done, { timeout: 600 }) : setTimeout(done, 60)));

// Builds one scene. The first frame compiles the shaders and uploads the pictures, so it is
// drawn here, before the scene is on screen, and not while someone scrolls into it.
async function add(section, module, data) {
  const { make } = await module;
  const canvas = section.querySelector(".gl");
  const part = { section, at: 0, visible: false, playing: false, stale: true, gl: renderer(canvas), ...(await make(data, idle)) };
  size(part);
  await part.gl.compileAsync(part.scene, part.camera);
  const pictures = [];
  part.scene.traverse(({ material }) => material?.map && pictures.push(material.map));
  for (const map of pictures) {
    await idle();
    part.gl.initTexture(map);
  }
  await idle();
  if (!folded(part)) part.draw(0, 0);
  parts.push(part);
  new IntersectionObserver(([entry]) => {
    part.visible = entry.isIntersecting;
    part.stale = true;
    wake();
  }).observe(section);
  part.play = (seconds, over) => {
    Object.assign(part, { at: 0, seconds, over, visible: true });
    size(part);
    part.draw(0, 0);
    wake();
  };
  part.stop = () => { part.seconds = 0; };
  return part;
}

function pauseButton(ribbon) {
  const button = document.getElementById("pause");
  button.addEventListener("click", () => {
    ribbon.playing = !ribbon.playing;
    button.textContent = ribbon.playing ? "Pause the strip" : "Play the strip";
    wake();
  });
}

export async function start(giveUp) {
  const byId = (id) => document.getElementById(id);
  const loaded = fetch("data/scenes.json").then((reply) => reply.json());
  const modules = ["ribbon", "model", "cards"].map((name) => import(`./${name}.js`));
  const [data] = await Promise.all([loaded, document.fonts.load(`700 40px ${FONT}`, "V?"), document.fonts.load(`700 40px ${FONT}`, "0")]);
  document.querySelectorAll(".gl").forEach((canvas) => canvas.addEventListener("webglcontextlost", giveUp));
  byId("pause").hidden = false; // before the ribbon is placed: on a phone it moves the headline up
  const ribbon = await add(byId("open"), modules[0], data);
  ribbon.playing = true;
  ribbon.gl.domElement.classList.add("ready");
  pauseButton(ribbon);
  addEventListener("scroll", wake, { passive: true });
  let width = innerWidth;
  addEventListener("resize", () => {
    // A phone's address bar changes only the height, and the scenes do not follow it.
    if (innerWidth === width && phone) return;
    width = innerWidth;
    parts.forEach(size);
    wake();
  });
  await idle();
  await add(byId("how"), modules[1], data);
  await idle();
  foldWhenPassed(await add(byId("trap"), modules[2], data), 6);
}
