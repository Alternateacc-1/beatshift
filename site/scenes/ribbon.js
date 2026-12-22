// The opening: the test recording as a ribbon of ECG paper. It runs past a reading line, and the
// model's saved answer appears on every beat that has passed.
import { COLOR, FONT, THREE, ease, lights, mix, paper, phone, sheet, signed, texture } from "./stage.js";

const LONG = phone ? 4096 : 8192;
const HIGH = LONG / 32;
const GAP = 1; // seconds of blank paper before the recording starts again
const STEPS = 420;
const HALF_WIDTH = 1.25;
// Points the ribbon runs through, and how far it leans at each.
const PATH = [[-17, 7.5, -13, 0.2], [-9, 5.2, -7, 0.1], [-3, 3.4, -2.5, 0.05], [2.4, 2.6, 0.4, 0.15], [6.6, 4.4, -0.6, 0.6], [6.2, 7.2, -4, 1], [2.2, 6.6, -6, 0.7], [1.4, 2.8, -5.4, 0.3], [5, -0.2, -3, 0.1], [9.4, -1.8, 0.6, 0.05], [14.4, -3.4, 3, 0], [20, -5, 5, 0]];

function drawTrace(data) {
  const [canvas, pen] = sheet(LONG, HIGH);
  paper(pen, LONG, HIGH, 25);
  const strip = signed(data.strip);
  const perSample = LONG / ((data.seconds + GAP) * data.rate);
  pen.strokeStyle = COLOR.ink;
  pen.lineWidth = HIGH / 46;
  pen.lineJoin = pen.lineCap = "round";
  pen.beginPath();
  strip.forEach((v, i) => pen.lineTo((i + (GAP / 2) * data.rate) * perSample, HIGH * (0.5 - v * 0.0082)));
  pen.stroke();
  return texture(canvas);
}

function drawAnswers(data) {
  const [canvas, pen] = sheet(LONG, HIGH);
  pen.textAlign = "center";
  pen.textBaseline = "middle";
  const r = HIGH * 0.105;
  const y = HIGH * 0.85;
  for (const beat of data.beats) {
    const x = (LONG * (beat.at + GAP / 2)) / (data.seconds + GAP);
    const standsOut = beat.said !== "N" && !beat.held;
    pen.fillStyle = standsOut ? COLOR.accent : COLOR.paper;
    pen.strokeStyle = standsOut ? COLOR.accent : COLOR.ink;
    pen.lineWidth = HIGH / 90;
    pen.beginPath();
    pen.arc(x, y, r, 0, 7);
    pen.fill();
    if (standsOut || beat.held) pen.stroke();
    pen.fillStyle = standsOut ? "#fff" : COLOR.ink;
    pen.font = `700 ${r * 1.45}px ${FONT}`;
    pen.fillText(beat.held ? "?" : beat.said, x, y + r * 0.08);
  }
  return texture(canvas);
}

// Paper with the answers printed on it, but only behind the reading line, which is blue.
function printed(trace, answers, line) {
  const material = new THREE.MeshStandardMaterial({ map: trace, side: THREE.DoubleSide, roughness: 0.9 });
  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, { answers: { value: answers }, line });
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", "#include <common>\nvarying vec2 along;")
      .replace("#include <uv_vertex>", "#include <uv_vertex>\nalong = uv;");
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", "#include <common>\nvarying vec2 along;\nuniform sampler2D answers;\nuniform float line;")
      .replace("#include <map_fragment>", `#include <map_fragment>
        vec4 said = texture2D(answers, vMapUv);
        diffuseColor.rgb = mix(diffuseColor.rgb, said.rgb, said.a * smoothstep(line, line + .006, along.x));
        diffuseColor.rgb = mix(diffuseColor.rgb, vec3(.025, .107, .558), 1. - smoothstep(.0011, .0017, abs(along.x - line)));`);
  };
  return material;
}

export async function make(data, idle) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(COLOR.ink);
  const camera = new THREE.PerspectiveCamera(36, 1, 0.1, 100);
  lights(scene, -4, 10, 15, 16, 2.6);
  const trace = drawTrace(data);
  await idle();
  const answers = drawAnswers(data);
  trace.wrapS = answers.wrapS = THREE.RepeatWrapping;

  const places = new Float32Array(STEPS * 6);
  const prints = new Float32Array(STEPS * 4);
  const index = [];
  for (let i = 1; i < STEPS; i++) index.push(i * 2 - 2, i * 2 - 1, i * 2, i * 2 - 1, i * 2 + 1, i * 2);
  const shape = new THREE.BufferGeometry();
  shape.setAttribute("position", new THREE.BufferAttribute(places, 3));
  shape.setAttribute("uv", new THREE.BufferAttribute(prints, 2));
  shape.setIndex(index);
  const line = { value: 0 };
  const ribbon = new THREE.Mesh(shape, printed(trace, answers, line));
  ribbon.castShadow = ribbon.receiveShadow = true;
  ribbon.frustumCulled = false;
  scene.add(ribbon);

  const curve = new THREE.CatmullRomCurve3(PATH.map(([x, y, z]) => new THREE.Vector3(x, y, z)), false, "centripetal");
  const [point, along, up, side] = [0, 0, 0, 0].map(() => new THREE.Vector3());

  const path = PATH.map((spot) => [...spot]);
  const tail = PATH.slice(8);

  function bend(time) {
    curve.points.forEach((p, i) => {
      p.y = path[i][1] + Math.sin(time * 0.4 + i * 0.9) * 0.16;
      p.z = path[i][2] + Math.cos(time * 0.3 + i * 1.3) * 0.22;
    });
    for (let i = 0; i < STEPS; i++) {
      const t = i / (STEPS - 1);
      curve.getPoint(t, point);
      curve.getTangent(t, along);
      const k = t * (PATH.length - 1);
      const from = Math.min(PATH.length - 2, Math.floor(k));
      const lean = mix(PATH[from][3], PATH[from + 1][3], ease(k - from)) * 1.45;
      up.set(0, Math.cos(lean), Math.sin(lean));
      side.copy(up).addScaledVector(along, -up.dot(along)).normalize().multiplyScalar(HALF_WIDTH);
      places.set([point.x + side.x, point.y + side.y, point.z + side.z, point.x - side.x, point.y - side.y, point.z - side.z], i * 6);
    }
    shape.attributes.position.needsUpdate = true;
    shape.computeVertexNormals();
  }

  // Printed by true distance along the ribbon, so the paper never stretches.
  function print() {
    let distance = 0;
    const middle = (i, axis) => (places[i * 6 + axis] + places[i * 6 + 3 + axis]) / 2;
    for (let i = 0; i < STEPS; i++) {
      if (i) distance += Math.hypot(...[0, 1, 2].map((axis) => middle(i, axis) - middle(i - 1, axis)));
      prints.set([distance / 80, 1, distance / 80, 0], i * 4);
    }
  }
  bend(0);
  print();

  // Moves the picture up until no paper lies behind the words.
  function clearWords(width, height) {
    const words = document.querySelector("#open h1").getBoundingClientRect();
    const top = words.top - document.getElementById("open").getBoundingClientRect().top;
    camera.clearViewOffset();
    camera.updateMatrixWorld();
    let lowest = 0;
    for (let i = 0; i < places.length; i += 3) {
      point.fromArray(places, i).project(camera);
      if (Math.abs(point.x) < 1 && ((point.x + 1) / 2) * width < words.right + 24) lowest = Math.max(lowest, ((1 - point.y) / 2) * height);
    }
    camera.setViewOffset(width, height, 0, Math.max(0, lowest + 28 - top), width, height);
  }

  let time = 0;
  return {
    scene,
    camera,
    resize(width, height, tall) {
      line.value = tall ? 0.33 : 0.225;
      const [x, y] = tall ? [3.2, -0.5] : [0.4, 1];
      camera.position.set(x, y, tall ? 25 : 15);
      camera.lookAt(x, y, 0);
      tail.forEach(([, high], i) => { path[i + 8][1] = tall ? high + 3 - i * 0.2 : high; });
      bend(time);
      clearWords(width, height);
    },
    draw(at, dt) {
      time += dt;
      bend(time);
      trace.offset.x = 0.42 - time * 0.009;
      this.gl.render(scene, camera);
    },
  };
}
