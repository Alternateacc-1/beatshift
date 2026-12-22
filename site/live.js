// The served ONNX model, run in the browser on three 10 s stretches of training recordings.
// Loaded only when the visitor asks for it: the runtime is about 15 MB, the model 1.8 MB.
const WINDOW = 252; // samples per beat: 0.25 s before to 0.45 s after the spike
const NAMES = { 101: "101, normal beats", 119: "119, ventricular beats", 209: "209, early beats" };
const WIDTH = 1200;
const HEIGHT = 300;
const TRACE = { top: 58, bottom: 222 };

async function loadModel() {
  const runtime = await import("./vendor/ort/ort.wasm.min.mjs");
  runtime.env.wasm.wasmPaths = new URL("vendor/ort/", document.baseURI).href;
  runtime.env.wasm.numThreads = 1; // more would need response headers a static host cannot set
  const session = await runtime.InferenceSession.create("model/model.onnx", { executionProviders: ["wasm"] });
  return { runtime, session };
}

// Four probabilities per beat, the time it took, and the largest difference from Python's.
export async function answer({ runtime, session }, strip) {
  const n = strip.beats.length;
  const windows = new Float32Array(n * WINDOW);
  const gaps = new Float32Array(n * 3);
  strip.beats.forEach((beat, i) => {
    windows.set(beat.window, i * WINDOW);
    gaps.set(beat.rr, i * 3);
  });
  const began = performance.now();
  const { proba } = await session.run({
    window: new runtime.Tensor("float32", windows, [n, 1, WINDOW]),
    rr: new runtime.Tensor("float32", gaps, [n, 3]),
  });
  const took = performance.now() - began;
  const rows = strip.beats.map((_, i) => Array.from(proba.data.slice(i * 4, i * 4 + 4)));
  const gapsToPython = rows.flatMap((row, i) => row.map((p, k) => Math.abs(p - strip.beats[i].python[k])));
  return { rows, took, largest: Math.max(...gapsToPython) };
}

function svg(tag, attributes, text = "") {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  Object.entries(attributes).forEach(([name, value]) => node.setAttribute(name, value));
  node.textContent = text;
  return node;
}

function said(row, data) {
  const top = Math.max(...row);
  return top < data.threshold ? "?" : data.classes[row.indexOf(top)];
}

function draw(data, strip, rows) {
  const samples = data.seconds * data.fs;
  const labels = rows.map((row) => said(row, data));
  const spoken = strip.beats.map((beat, i) => `${beat.true} ${labels[i]}`).join(", ");
  const picture = svg("svg", {
    viewBox: `0 0 ${WIDTH} ${HEIGHT}`,
    role: "img",
    "aria-label": `Ten seconds of recording ${strip.record}. For each beat, the database’s label then the model’s answer: ${spoken}.`,
  });
  for (let x = 0; x <= WIDTH; x += WIDTH / 50) picture.append(svg("line", { class: "grid-line", x1: x, x2: x, y1: 0, y2: HEIGHT }));
  for (let y = HEIGHT / 2 % 24; y <= HEIGHT; y += 24) picture.append(svg("line", { class: "grid-line", x1: 0, x2: WIDTH, y1: y, y2: y }));
  const low = Math.min(...strip.signal);
  const high = Math.max(...strip.signal);
  const points = strip.signal.map((v, i) => `${((i / samples) * WIDTH).toFixed(1)} ${(TRACE.bottom - ((v - low) / (high - low)) * (TRACE.bottom - TRACE.top)).toFixed(1)}`);
  picture.append(svg("path", { class: "trace", d: `M${points.join("L")}` }));
  strip.beats.forEach((beat, i) => {
    const x = (beat.at / samples) * WIDTH;
    const differs = labels[i] !== beat.true;
    picture.append(svg("text", { x, y: 32 }, beat.true));
    picture.append(svg("text", { x, y: 278, class: differs ? "differs" : "" }, labels[i]));
    if (differs) picture.append(svg("circle", { class: "badge", cx: x, cy: 270, r: 18 }));
  });
  return picture;
}

export async function open(holder) {
  const [model, data] = await Promise.all([loadModel(), fetch("data/live.json").then((reply) => reply.json())]);
  const box = document.createElement("div");
  box.className = "live";
  const choices = data.live.map((strip, i) => `<label><input type="radio" name="strip" value="${i}"${i ? "" : " checked"}>${NAMES[strip.record]}</label>`);
  box.innerHTML = `<fieldset><legend>Training recording</legend>${choices.join("")}</fieldset>
    <div class="paper" tabindex="0" role="region" aria-label="The strip"></div>
    <p>Above each beat: the database’s label. Below: the model’s answer, ? when it is unsure, circled in blue when the two differ. The model was trained on these recordings, so it does better here than on someone new.</p>
    <p class="soft" role="status"></p>`;
  const show = async (index) => {
    const { rows, took, largest } = await answer(model, data.live[index]);
    box.querySelector(".paper").replaceChildren(draw(data, data.live[index], rows));
    box.querySelector("[role=status]").textContent = `${rows.length} beats in ${took.toFixed(0)} ms on this device. Largest difference from the same file run in Python: ${largest.toFixed(7)}.`;
  };
  await show(0);
  holder.replaceChildren(box);
  box.addEventListener("change", (event) => show(Number(event.target.value)));
  box.querySelector("input").focus({ preventScroll: true });
}
