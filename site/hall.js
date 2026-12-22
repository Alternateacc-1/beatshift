// The 22 pages of the results page's opening, in 3D: a hall the camera walks past, a wall, the
// mistakes in red, and the five people who hold most of them.
import * as THREE from "./vendor/three/three.module.min.js";
import { mistakes, squares, trace } from "./paper.js";

const WIDE = 1.15;
const TALL = 2.6;
const PICTURE = { w: 560, h: 1266 };
const clamp = (x, low = 0, high = 1) => Math.min(high, Math.max(low, x));
const mix = (a, b, t) => a + (b - a) * t;
const ease = (t) => t * t * (3 - 2 * t);
const idle = () => new Promise((done) => (window.requestIdleCallback ? requestIdleCallback(done, { timeout: 200 }) : setTimeout(done, 20)));

const VERTEX = `
varying vec2 spot;
varying float facing;
varying float depth;
void main() {
  spot = uv;
  facing = abs(normalize(normalMatrix * normal).z);
  vec4 place = modelViewMatrix * vec4(position, 1.);
  depth = -place.z;
  gl_Position = projectionMatrix * place;
}`;
// The red marks appear from the top of a page down, and far pages fade into the ground.
const FRAGMENT = `
uniform sampler2D plain, marked;
uniform float red, dim;
varying vec2 spot;
varying float facing;
varying float depth;
void main() {
  vec3 color = vec3(.93);
  if (gl_FrontFacing) {
    float shown = smoothstep(0., .06, red * 1.06 - (1. - spot.y));
    color = mix(texture2D(plain, spot).rgb, texture2D(marked, spot).rgb, shown);
  }
  color *= mix(.62, 1., facing);
  color = mix(color, vec3(.122, .153, .169), clamp(dim + smoothstep(9., 24., depth) * .85, 0., 1.));
  gl_FragColor = vec4(color, 1.);
}`;

function picture(page, withMistakes) {
  const canvas = document.createElement("canvas");
  canvas.width = PICTURE.w;
  canvas.height = PICTURE.h;
  const pen = canvas.getContext("2d");
  const sheet = { page, seconds: 6, rows: 10, w: PICTURE.w, tall: PICTURE.h / 10, base: 0.56, reach: 0.4 };
  squares(pen, PICTURE.w, PICTURE.h, PICTURE.w / 30, 0.34, 1);
  trace(pen, sheet, 2.5);
  if (withMistakes) mistakes(pen, sheet, 4.25, 0.2);
  const map = new THREE.CanvasTexture(canvas);
  map.anisotropy = 8;
  map.onUpdate = () => { canvas.width = canvas.height = 0; }; // it is on the graphics card now
  return map;
}

function bentPage() {
  const shape = new THREE.PlaneGeometry(WIDE, TALL, 20, 1);
  const points = shape.attributes.position;
  for (let i = 0; i < points.count; i++) points.setZ(i, 0.05 * Math.cos((points.getX(i) / WIDE) * Math.PI));
  shape.computeVertexNormals();
  return shape;
}

function printNames(holder, pages, five, unit, { w, h, small }) {
  holder.innerHTML = five.map(({ page, place }) => {
    const name = page.record + (page.record === "202" ? "*" : "");
    const left = w / 2 + place.x / unit;
    const top = h / 2 - (place.y - (TALL * place.k) / 2) / unit + 10;
    const outOf = small ? "" : `wrong out of ${page.n.toLocaleString("en-US")}<br>`;
    return `<div style="left:${left}px;top:${top}px"><span class="big">${page.wrong}</span>${outOf}<span>${small ? "" : "patient "}${name}</span></div>`;
  }).join("");
}

export async function build(canvas, names, pages, lead, firstView) {
  const gl = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  gl.outputColorSpace = THREE.LinearSRGBColorSpace;
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(36, 1, 0.1, 80);
  const shape = bentPage();
  const count = pages.length;
  // The page of the first strip leads the hall; later the pages stand by their number of mistakes.
  const slots = pages.map((_, i) => (i === lead ? 0 : i < lead ? i + 1 : i));
  const ranking = pages.map((_, i) => i).sort((a, b) => pages[b].wrong - pages[a].wrong);
  const ranks = pages.map((_, i) => ranking.indexOf(i));

  const sheets = [];
  for (const page of pages) {
    const plain = picture(page, false);
    const marked = page.bad.length ? picture(page, true) : plain;
    const uniforms = { plain: { value: plain }, marked: { value: marked }, red: { value: 0 }, dim: { value: 0 } };
    const paint = new THREE.ShaderMaterial({ side: THREE.DoubleSide, uniforms, vertexShader: VERTEX, fragmentShader: FRAGMENT });
    const sheet = new THREE.Mesh(shape, paint);
    gl.initTexture(plain);
    if (marked !== plain) gl.initTexture(marked);
    scene.add(sheet);
    sheets.push(sheet);
    await idle(); // one page at a time, so that scrolling stays smooth meanwhile
  }

  let small, wall, five, first;

  function layout(view) {
    const { w, h, room, page } = view;
    small = view.small;
    gl.setPixelRatio(view.ratio);
    gl.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    // Places are worked out in pixels and turned into scene units at the camera's distance of 10.
    const unit = (2 * 10 * Math.tan((camera.fov * Math.PI) / 360)) / h;
    const wide = Math.min(1240, w - (small ? 32 : 60)) * unit;
    const high = room * unit;
    const middle = (h / 2 - 64) * unit - high / 2;
    first = { x: 0, y: (h / 2 - page.y - page.h / 2) * unit, z: 0, r: 0, k: (page.h * unit) / TALL, sx: 1 };

    const columns = small ? 6 : 11;
    const rows = Math.ceil(count / columns);
    const fit = wide / columns / (WIDE * 1.09);
    const k = Math.min(fit, high / rows / (TALL * 1.05));
    const stretch = Math.min(fit / k, 1.7);
    wall = pages.map((_, i) => ({
      x: ((i % columns) - (columns - 1) / 2) * WIDE * 1.09 * k * stretch,
      y: middle + ((rows - 1) / 2 - Math.floor(i / columns)) * TALL * 1.05 * k,
      z: 0, r: 0, k, sx: stretch,
    }));

    const labels = (small ? 62 : 104) * unit;
    const fitFive = wide / 5 / (WIDE * 1.16);
    const k5 = Math.min(fitFive, (high - labels) / TALL);
    const stretch5 = Math.min(fitFive / k5, 1.5);
    five = ranks.map((rank) => (rank < 5
      ? { x: (rank - 2) * WIDE * 1.16 * k5 * stretch5, y: middle + labels / 2, z: 0, r: 0, k: k5, sx: stretch5, dim: 0 }
      : { x: (rank - 13) * 1.7, y: middle + 0.4, z: -9 - (rank % 3), r: 0, k: 1.5, sx: 1, dim: 0.72 }));
    printNames(names, pages, ranking.slice(0, 5).map((i) => ({ page: pages[i], place: five[i] })), unit, view);
  }

  // Two staggered rows of standing pages that the camera walks past.
  function inHall(slot, walk) {
    const along = slot - walk * (count - 7) - 2.2;
    return {
      x: along * (small ? 0.8 : 1.02) - 0.6,
      y: small ? 1.08 : 0.78,
      z: 2.4 - along * 0.62 - (slot % 2) * 0.5,
      r: 0.72, k: small ? 0.92 : 1, sx: 1,
    };
  }

  function draw({ spread, walk, wall: up, red, out }) {
    const come = ease(spread);
    sheets.forEach((sheet, i) => {
      const toWall = ease(clamp(up * 1.35 - ((i % 11) / 11) * 0.35));
      const toFive = ease(clamp(out * 1.25 - (ranks[i] / count) * 0.25));
      const hall = inHall(slots[i], walk);
      const from = i === lead ? first : { ...hall, x: hall.x + 9, z: hall.z - 5 };
      const now = (key) => mix(mix(mix(from[key], hall[key], come), wall[i][key], toWall), five[i][key], toFive);
      const lift = Math.sin(toFive * Math.PI) * (ranks[i] < 5 ? 1.2 : 0);
      sheet.position.set(now("x"), now("y") + Math.sin(toWall * Math.PI) * 0.35, now("z") + lift);
      sheet.rotation.y = now("r");
      sheet.scale.set(now("k") * now("sx"), now("k"), 1);
      sheet.material.uniforms.red.value = red;
      sheet.material.uniforms.dim.value = five[i].dim * toFive;
      sheet.visible = sheet.position.z < 8.6 && Math.abs(sheet.position.x) < 18;
    });
    const beside = come * (1 - ease(up));
    camera.position.set(-0.4 * beside, 0.35 * beside, 10);
    camera.rotation.y = -0.1 * beside;
    gl.render(scene, camera);
  }

  layout(firstView);
  await gl.compileAsync(scene, camera);
  await idle();
  draw({ spread: 1, walk: 0, wall: 1, red: 0, out: 0 }); // the first frame is the slow one
  return { layout, draw };
}
