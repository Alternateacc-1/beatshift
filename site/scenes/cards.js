// The two ways to split: 20 real beats of each of the 22 training people as cards, first
// shuffled into two heaps, then dealt again so that every person lies on one side only.
import { COLOR, THREE, clamp, ease, lights, mix, phone, sheet, signed, texture } from "./stage.js";

const EACH = 20;
const POINTS = 63;
const BLUE_RECORD = "122";
const GREY = new THREE.Color("#b9c2c4");
const WHITE = new THREE.Color("#ffffff");

// All cards in one picture, a row per person.
function atlas(data, people, blue) {
  const size = phone || devicePixelRatio < 1.3 ? 2048 : 4096; // as sharp as the screen can show
  const [width, height] = [size / EACH, size / people];
  const [canvas, pen] = sheet(size, size);
  const beats = signed(data.cards);
  pen.lineJoin = "round";
  for (let i = 0; i < people * EACH; i++) {
    const person = Math.floor(i / EACH);
    const [x, y] = [(i % EACH) * width, person * height];
    const beat = beats.subarray(i * POINTS, (i + 1) * POINTS);
    pen.fillStyle = person === blue ? COLOR.accent : "#fff";
    pen.fillRect(x, y, width, height);
    if (person !== blue) {
      pen.strokeStyle = "#d3d9d7";
      pen.lineWidth = width / 40;
      pen.strokeRect(x, y, width, height);
    }
    const top = beat.reduce((most, v) => Math.max(most, Math.abs(v)), 1);
    const scale = Math.min(height * 0.0085, (height * 0.42) / top);
    pen.strokeStyle = person === blue ? "#fff" : COLOR.ink;
    pen.lineWidth = width / 38;
    pen.beginPath();
    beat.forEach((v, j) => pen.lineTo(x + width * (0.08 + (0.84 * j) / (POINTS - 1)), y + height * 0.56 - v * scale));
    pen.stroke();
  }
  return texture(canvas);
}

function cardMesh(map, people) {
  const count = people * EACH;
  const shape = new THREE.PlaneGeometry(1.5, 1.12).rotateX(-Math.PI / 2);
  const slots = new Float32Array(count * 2);
  for (let i = 0; i < count; i++) slots.set([(i % EACH) / EACH, 1 - (Math.floor(i / EACH) + 1) / people], i * 2);
  shape.setAttribute("slot", new THREE.InstancedBufferAttribute(slots, 2));
  const material = new THREE.MeshStandardMaterial({ map, side: THREE.DoubleSide, roughness: 0.9 });
  material.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", "#include <common>\nattribute vec2 slot;")
      .replace("#include <uv_vertex>", `#include <uv_vertex>\nvMapUv = uv * vec2(${(1 / EACH).toFixed(6)}, ${(1 / people).toFixed(6)}) + slot;`);
  };
  const mesh = new THREE.InstancedMesh(shape, material, count);
  mesh.castShadow = mesh.receiveShadow = true;
  mesh.frustumCulled = false;
  for (let i = 0; i < count; i++) mesh.setColorAt(i, WHITE);
  return mesh;
}

// The same "random" numbers on every visit.
function shuffler(seed) {
  let state = seed;
  return () => (state = (state * 16807) % 2147483647) / 2147483647;
}

export async function make(data, idle) {
  const people = data.people.length;
  const blue = data.people.findIndex((person) => person.record === BLUE_RECORD);
  const count = people * EACH;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(COLOR.ground);
  const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 120);
  lights(scene, -7, 16, -5, 13, 2);
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(200, 200), new THREE.ShadowMaterial({ opacity: 0.2, color: COLOR.ink }));
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  scene.add(floor);
  const map = atlas(data, people, blue);
  await idle();
  const cards = cardMesh(map, people);
  scene.add(cards);

  const random = shuffler(7);
  const chance = Array.from({ length: count }, () => ({ x: random(), z: random(), turn: random(), lift: random(), order: random() }));
  const personOf = (card) => Math.floor(card / EACH);
  // The order the cards are dealt in; the blue person's lie on top.
  const rank = [];
  chance.map((c, i) => [c.order + (personOf(i) === blue ? 1 : 0), i]).sort((a, b) => a[0] - b[0]).forEach(([, i], place) => { rank[i] = place; });

  let tall = false;
  let from = [];
  let to = [];
  const area = (tested) => {
    if (tall) return tested ? { x: 0, z: 5, w: 6.4, d: 2.2 } : { x: 0, z: -2.6, w: 6.4, d: 6 };
    return tested ? { x: 6.1, z: 0.2, w: 6.2, d: 5 } : { x: -4.1, z: 0.2, w: 10.6, d: 5.6 };
  };
  const sides = { false: [], true: [] };
  data.people.forEach((person, i) => sides[person.part === "test"].push(i));

  function shuffled(card) {
    const spot = area(card % EACH < EACH / 5);
    const c = chance[card];
    return { x: spot.x + (c.x - 0.5) * spot.w, y: 0.02 + rank[card] * 0.0028, z: spot.z + (c.z - 0.5) * spot.d, turn: (c.turn - 0.5) * 1.7 };
  }

  function byPerson(card) {
    const tested = data.people[personOf(card)].part === "test";
    const side = sides[tested];
    const spot = area(tested);
    const columns = tested ? 2 : tall ? 4 : 6;
    const rows = Math.ceil(side.length / columns);
    const place = side.indexOf(personOf(card));
    return {
      x: spot.x + (((place % columns) + 0.5) / columns - 0.5) * (spot.w + 0.6),
      y: 0.02 + (card % EACH) * 0.022,
      z: spot.z + ((Math.floor(place / columns) + 0.5) / rows - 0.5) * (spot.d + 0.5),
      turn: (chance[card].turn - 0.5) * 0.1,
    };
  }

  // Fits both heaps between the heading and the scores, and puts a label above each.
  function fit(width, height) {
    const stage = document.querySelector("#trap .stage");
    const above = stage.offsetTop + stage.querySelector(".head").offsetHeight + 54;
    const below = stage.offsetTop + stage.querySelector(".pair").offsetTop - 10;
    tall = (below - above) / width > 0.75; // room for one heap above the other
    const corner = new THREE.Vector3();
    const pixels = (x, z) => {
      corner.set(x, 0, z).project(camera);
      return { x: ((corner.x + 1) / 2) * width, y: ((1 - corner.y) / 2) * height };
    };
    const [train, test] = [area(false), area(true)];
    const back = Math.min(train.z - train.d / 2, test.z - test.d / 2) - 1;
    const front = Math.max(train.z + train.d / 2, test.z + test.d / 2) + 1;
    const look = (distance) => {
      camera.position.set(0, distance * 0.9, distance * 0.42);
      camera.lookAt(0, 0, 0);
      camera.clearViewOffset();
      camera.updateMatrixWorld();
    };
    let distance = (tall ? 9 : 22.5) / 2 / Math.tan(Math.PI / 12) / camera.aspect;
    look(distance);
    distance *= Math.max(1, (pixels(0, front).y - pixels(0, back).y) / (below - above));
    look(distance);
    const middle = (pixels(0, front).y + pixels(0, back).y) / 2;
    camera.setViewOffset(width, height, 0, middle - (above + below) / 2, width, height);
    for (const [id, spot] of [["tray-train", train], ["tray-test", test]]) {
      const node = document.getElementById(id);
      const place = pixels(spot.x - spot.w / 2 - 0.6, tall ? spot.z - spot.d / 2 - 1 : back);
      node.style.left = `${Math.max(0, place.x - stage.offsetLeft)}px`;
      node.style.top = `${place.y - stage.offsetTop - 42}px`;
    }
  }

  const [matrix, position, turn, spin, unit, color] = [new THREE.Matrix4(), new THREE.Vector3(), new THREE.Euler(), new THREE.Quaternion(), new THREE.Vector3(1, 1, 1), new THREE.Color()];
  const apart = document.getElementById("apart");

  return {
    scene,
    camera,
    resize(width, height) {
      fit(width, height);
      from = Array.from({ length: count }, (_, card) => shuffled(card));
      to = Array.from({ length: count }, (_, card) => byPerson(card));
    },
    draw(at) {
      const dealt = clamp((at - 0.15) / 0.6);
      apart.classList.toggle("waiting", dealt < 0.85);
      for (let card = 0; card < count; card++) {
        const [a, b, c] = [from[card], to[card], chance[card]];
        const t = ease(clamp((dealt - (rank[card] / count) * 0.5) / 0.5));
        const height = Math.sin(t * Math.PI);
        position.set(mix(a.x, b.x, t), mix(a.y, b.y, t) + height * (1.4 + c.lift * 2), mix(a.z, b.z, t));
        turn.set(height * (c.turn - 0.5) * 1.4, mix(a.turn, b.turn, t), height * (c.turn - 0.5));
        cards.setMatrixAt(card, matrix.compose(position, spin.setFromEuler(turn), unit));
        if (data.people[personOf(card)].part === "stop") cards.setColorAt(card, color.lerpColors(WHITE, GREY, t));
      }
      cards.instanceMatrix.needsUpdate = true;
      cards.instanceColor.needsUpdate = true;
      this.gl.render(scene, camera);
    },
  };
}
