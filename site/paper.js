// Pages of ECG paper with one minute of a recording on them, drawn on a canvas.
// A sheet says where the rows stand: { page, seconds per row, rows, first (row on top), w, tall
// (height of a row), top, base (where in a row the line rests) and reach (how high a beat goes) }.
const RATE = 120; // drawn samples per second
const WRONG = [-0.26, 0.4]; // the red part around a wrong beat, in seconds
const BAD = "#c83022";
export const INK = "#1f272b";

export function unpack(text) {
  return new Int8Array(Uint8Array.from(atob(text), (c) => c.charCodeAt(0)).buffer);
}

export function squares(pen, w, h, cell, strength, width) {
  pen.fillStyle = "#fcfbf9";
  pen.fillRect(0, 0, w, h);
  pen.strokeStyle = `rgba(214,120,110,${strength})`;
  pen.lineWidth = width;
  pen.beginPath();
  for (let x = cell; x < w - 0.01; x += cell) {
    pen.moveTo(x, 0);
    pen.lineTo(x, h);
  }
  for (let y = cell; y < h - 0.01; y += cell) {
    pen.moveTo(0, y);
    pen.lineTo(w, y);
  }
  pen.stroke();
}

// The line of one row between two samples of that row.
function stretch(pen, sheet, row, from, to) {
  const { page, seconds, first = 0, w, tall, top = 0, base, reach } = sheet;
  const length = seconds * RATE;
  const rest = top + (row + base) * tall;
  pen.beginPath();
  for (let k = Math.max(0, Math.ceil(from)); k <= Math.min(length, to); k++) {
    const sample = page.wave[Math.min((row + first) * length + k, page.wave.length - 1)];
    pen.lineTo((k / length) * w, rest - (sample / 100) * tall * reach);
  }
  pen.stroke();
}

export function trace(pen, sheet, width, color = INK) {
  pen.strokeStyle = color;
  pen.lineWidth = width;
  pen.lineJoin = "round";
  for (let row = 0; row < sheet.rows; row++) stretch(pen, sheet, row, 0, Infinity);
}

// Every wrong beat: a pale red block behind it, and its own piece of the line in red.
export function mistakes(pen, sheet, width, strength) {
  const { page, seconds, first = 0, rows, w, tall, top = 0 } = sheet;
  const length = seconds * RATE;
  const parts = page.bad
    .map((at) => [Math.floor(at / seconds) - first, ...WRONG.map((shift) => ((at % seconds) + shift) * RATE)])
    .filter(([row]) => row >= 0 && row < rows);
  pen.fillStyle = `rgba(200,48,34,${strength})`;
  pen.beginPath(); // one fill for all, so that neighbours never add up
  for (const [row, from, to] of parts) {
    const left = Math.max(0, from);
    pen.rect((left / length) * w, top + (row + 0.04) * tall, ((Math.min(length, to) - left) / length) * w, tall * 0.92);
  }
  pen.fill();
  pen.strokeStyle = BAD;
  pen.lineWidth = width;
  pen.lineJoin = "round";
  for (const [row, from, to] of parts) stretch(pen, sheet, row, from, to);
}
