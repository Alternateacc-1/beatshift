// "How it works": the first beat of the strip is found, cut out, pushed through 15 plates that
// stand for the 15 networks, and answered. The scroll position alone decides where it is.
import { COLOR, FONT, THREE, clamp, ease, lights, mix, paper, sheet, signed, texture } from "./stage.js";

const UNITS = 2.6; // per second of signal
const SECONDS = 5.2; // of the strip on the sheet
const PLATE_GAP = 0.62;
const PLATES_FROM = 11.5;
const TURN = -1.02;

const matte = (map) => new THREE.MeshStandardMaterial({ map, side: THREE.DoubleSide, roughness: 0.9 });

// A stretch of the strip as a picture; the cut-out has its line in blue.
function stretch(strip, rate, from, to, cut) {
  const height = 512;
  const width = Math.round(height * (to - from) * (UNITS / 2.6));
  const [canvas, pen] = sheet(width, height);
  paper(pen, width, height, 25);
  pen.lineJoin = "round";
  pen.strokeStyle = cut ? COLOR.accent : COLOR.ink;
  pen.lineWidth = height / (cut ? 34 : 48);
  pen.beginPath();
  for (let i = Math.max(0, Math.floor(from * rate)); i <= to * rate; i++) {
    pen.lineTo(((i / rate - from) / (to - from)) * width, height * (0.58 - strip[i] * 0.0082));
  }
  pen.stroke();
  return texture(canvas);
}

function plateFace() {
  const [canvas, pen] = sheet(210, 290);
  pen.fillStyle = "rgba(44, 92, 197, .09)";
  pen.fillRect(0, 0, 210, 290);
  pen.strokeStyle = COLOR.ink;
  pen.lineWidth = 3;
  pen.strokeRect(2, 2, 206, 286);
  return texture(canvas);
}

function answerCard(average) {
  const [canvas, pen] = sheet(620, 620);
  const write = (text, x, y, style) => {
    pen.fillStyle = COLOR.ink;
    pen.font = `${style} ${FONT}`;
    pen.fillText(text, x, y);
  };
  pen.fillStyle = "#fff";
  pen.fillRect(0, 0, 620, 620);
  write("V", 48, 210, "700 210px");
  write("ventricular beat", 50, 276, "400 44px");
  ["N", "S", "V", "F"].forEach((name, i) => {
    const y = 334 + i * 66;
    write(name, 50, y + 34, "600 42px");
    pen.fillStyle = "#e3e7e5";
    pen.fillRect(112, y, 360, 40);
    pen.fillStyle = name === "V" ? COLOR.accent : "#8b979c";
    pen.fillRect(112, y, 360 * average[i], 40);
    write(average[i].toFixed(2), 492, y + 34, "600 42px");
  });
  return texture(canvas);
}

export async function make(data, idle) {
  const strip = signed(data.strip);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(COLOR.ground);
  const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 120);
  const sun = lights(scene, 6, 14, 10, 12, 2);
  const add = (shape, material) => {
    const mesh = new THREE.Mesh(shape, material);
    mesh.castShadow = mesh.receiveShadow = true;
    scene.add(mesh);
    return mesh;
  };
  const wall = new THREE.Mesh(new THREE.PlaneGeometry(200, 200), new THREE.ShadowMaterial({ opacity: 0.13 }));
  wall.position.z = -0.75;
  wall.receiveShadow = true;
  scene.add(wall);

  const left = (-SECONDS * UNITS) / 2;
  const flat = add(new THREE.PlaneGeometry(SECONDS * UNITS, 2.6, 60, 1), matte(stretch(strip, data.rate, 0, SECONDS, false)));
  const spots = flat.geometry.attributes.position;
  for (let i = 0; i < spots.count; i++) spots.setZ(i, Math.sin(spots.getX(i) * 0.55) * 0.28 - 0.2);
  flat.geometry.computeVertexNormals();
  await idle();

  const ring = new THREE.TorusGeometry(0.17, 0.035, 12, 40);
  const blue = new THREE.MeshBasicMaterial({ color: COLOR.accent });
  const rings = data.beats.filter((beat) => beat.at < SECONDS - 0.1).map((beat) => {
    const mesh = new THREE.Mesh(ring, blue);
    mesh.position.set(beat.at * UNITS + left, 1.75, 0.3);
    scene.add(mesh);
    return mesh;
  });

  const first = data.beats[0].at;
  const cutX = (first + 0.1) * UNITS + left;
  const cut = add(new THREE.PlaneGeometry(0.7 * UNITS, 2.6), matte(stretch(strip, data.rate, first - 0.25, first + 0.45, true)));
  cut.material.emissive.set("#fff"); // its face turns away from the light later
  cut.material.emissiveMap = cut.material.map;
  cut.material.emissiveIntensity = 0.35;

  const face = new THREE.MeshBasicMaterial({ map: plateFace(), transparent: true, side: THREE.DoubleSide, depthWrite: false });
  const plateShape = new THREE.PlaneGeometry(2.1, 2.9);
  const barShape = new THREE.BoxGeometry(0.2, 1, 0.2);
  const barPaint = new THREE.MeshStandardMaterial({ color: COLOR.accent, roughness: 0.7 });
  const plates = data.votes.map((vote, i) => {
    const x = PLATES_FROM + i * PLATE_GAP;
    const plate = new THREE.Mesh(plateShape, face);
    plate.position.set(x, 0, 0);
    plate.rotation.y = TURN;
    scene.add(plate);
    const bar = add(barShape, barPaint);
    bar.position.set(x, 1.75, 0);
    return { x, bar, vote: vote[2] };
  });
  const last = PLATES_FROM + (plates.length - 1) * PLATE_GAP;
  const end = last + PLATE_GAP + 3.1;
  await idle();
  const answer = add(new THREE.PlaneGeometry(3.1, 3.1), matte(answerCard(data.average)));
  answer.position.set(end, 0, 0);
  answer.rotation.y = -0.25;

  const steps = document.querySelectorAll(".step");
  let tall = false;

  return {
    scene,
    camera,
    resize(width, height, isTall) {
      tall = isTall;
    },
    draw(at) {
      const q = at * 4;
      steps.forEach((step, i) => step.classList.toggle("on", i === Math.min(3, Math.floor(q))));
      const lift = ease(clamp((q - 0.75) / 0.6));
      const near = ease(clamp((q - 1.45) / 0.55));
      const pass = clamp((q - 2.02) / 0.85);
      const done = ease(clamp((q - 2.95) / 0.45));

      rings.forEach((mesh, i) => mesh.scale.setScalar(ease(clamp((q + 0.25 - i * 0.1) / 0.2)) || 0.001));
      cut.visible = lift > 0 && done < 1;
      cut.position.set(mix(mix(cutX, PLATES_FROM - 1.7, near), end - 1.4, pass), lift * mix(0.5, 0, near), 0.12 + lift * mix(0.7, -0.1, near));
      cut.rotation.y = TURN * ease(clamp((q - 1.5) / 0.35));
      cut.scale.setScalar(1 - done * 0.999);
      for (const { x, bar, vote } of plates) {
        const height = Math.max(0.02, vote * 1.15 * ease(clamp((cut.position.x - x) / 0.5 + 0.5)));
        bar.scale.y = height;
        bar.position.y = 1.6 + height / 2;
      }
      answer.scale.setScalar(Math.max(0.001, done));

      // On a phone the camera stays on the cut-out; on a wide screen all 15 plates fit.
      const plateView = tall ? clamp(cut.position.x, PLATES_FROM + 1, last - 1) : (PLATES_FROM + last) / 2;
      const strips = tall ? cutX + 0.9 : mix(0, cutX + 3, lift);
      const centre = mix(strips, mix(plateView, end - (tall ? 0 : 6.1), done), near);
      const wide = mix(tall ? 5.6 : mix(16, 13, lift), mix(tall ? 7.4 : 17, tall ? 4.6 : 17.5, done), near);
      const distance = Math.max(wide / 2 / Math.tan(Math.PI / 12) / camera.aspect, 15);
      camera.position.set(centre + distance * 0.1, 1.6, distance);
      camera.lookAt(centre, tall ? -0.5 : -0.35, 0);
      sun.position.set(centre + 5, 13, 10);
      sun.target.position.set(centre, 0, 0);
      this.gl.render(scene, camera);
    },
  };
}
