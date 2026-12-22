// Runs the served ONNX file with onnxruntime-web on the live strips' inputs and prints the
// largest absolute difference from the stored Python probabilities, as JSON.
// Usage: node parity.mjs <node_modules dir> <model.onnx> <live.json>
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const [modules, modelPath, livePath] = process.argv.slice(2);
const ort = await import(pathToFileURL(join(modules, "onnxruntime-web", "dist", "ort.node.min.mjs")).href);
ort.env.wasm.numThreads = 1;
const session = await ort.InferenceSession.create(readFileSync(modelPath));
const data = JSON.parse(readFileSync(livePath, "utf8"));

let largest = 0;
let beats = 0;
for (const strip of data.live) {
  const n = strip.beats.length;
  const windows = new Float32Array(strip.beats.flatMap((b) => b.window));
  const rr = new Float32Array(strip.beats.flatMap((b) => b.rr));
  const output = await session.run({
    window: new ort.Tensor("float32", windows, [n, 1, windows.length / n]),
    rr: new ort.Tensor("float32", rr, [n, 3]),
  });
  const proba = output.proba.data;
  strip.beats.forEach((beat, i) => {
    beat.python.forEach((p, k) => {
      largest = Math.max(largest, Math.abs(proba[i * 4 + k] - p));
    });
  });
  beats += n;
}
console.log(JSON.stringify({ beats, largest }));
