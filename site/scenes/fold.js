// The cards play forwards once. When the reader has passed them, their section folds into the still
// pictures, so that going back up is ordinary scrolling. "Play again" shows the scene by the clock.
const REST_MS = 160; // without scrolling, before the page may change its height
const bar = document.getElementById("bar");
let scene; // the cards, once they can fold
let fingers = 0;
let lastScroll = 0;
let timer = 0;

// What must not move on the screen when this section, on screen or above it, changes its height.
function inView(section) {
  const heading = section.querySelector("h2");
  return heading.getBoundingClientRect().bottom > bar.offsetHeight ? heading : section.nextElementSibling;
}

function keepPlace(fixed, change) {
  const before = fixed.getBoundingClientRect().top;
  change();
  const moved = fixed.getBoundingClientRect().top - before;
  if (moved) scrollBy({ top: moved, behavior: "instant" });
}

// The history entry keeps it, so back, forward and reload find the page as it was left.
function remember() {
  const folded = scene?.section.matches(".folded, .replay") ? [scene.section.id] : [];
  history.replaceState({ ...history.state, folded }, "");
}

function fold() {
  if (scene.section.classList.contains("replay")) {
    scene.part.stop();
    scene.over = false;
    scene.label.textContent = "Play again";
    scene.section.classList.remove("replay");
  }
  scene.section.classList.add("folded");
}

function play() {
  const { section, part, label, seconds } = scene;
  keepPlace(inView(section), () => section.classList.replace("folded", "replay"));
  label.textContent = "Stop";
  part.play(seconds, () => {
    scene.over = true;
    settle();
  });
  scrollBy({ top: section.getBoundingClientRect().top - bar.offsetHeight, behavior: "smooth" });
}

function settle() {
  clearTimeout(timer);
  const wait = REST_MS - (performance.now() - lastScroll);
  if (!scene || fingers) return; // the lifted finger calls again
  if (wait > 0) {
    timer = setTimeout(settle, wait);
    return;
  }
  const { section, over } = scene;
  const box = section.getBoundingClientRect();
  const passed = box.bottom < bar.offsetHeight + 1;
  const below = box.top >= innerHeight;
  const replay = section.classList.contains("replay");
  if (replay ? !(over || passed || below) : !passed || section.classList.contains("folded")) return;
  if (below) fold(); // moves nothing on the screen
  else keepPlace(inView(section), fold);
  remember();
}

function touched(event) {
  fingers = event.touches.length;
  if (!fingers) settle();
}

export async function foldWhenPassed(part, seconds) {
  const { section } = part;
  // The pictures are loaded before they are needed, so that nothing flashes.
  await Promise.all([...section.querySelectorAll(".still img")].map((picture) => {
    picture.loading = "eager";
    picture.decoding = "sync";
    return picture.decode().catch(() => {});
  }));
  const button = section.querySelector(".again");
  scene = { part, section, seconds, label: button.querySelector("span"), over: false };
  settle();
  button.disabled = false;
  button.addEventListener("click", () => {
    if (section.classList.contains("folded")) play();
    else {
      scene.over = true;
      settle();
    }
  });
}

addEventListener("scroll", () => {
  lastScroll = performance.now();
  settle();
}, { passive: true });
for (const type of ["touchstart", "touchend", "touchcancel"]) addEventListener(type, touched, { passive: true });
addEventListener("hashchange", remember);
addEventListener("pagehide", () => {
  if (scene?.section.classList.contains("replay")) fold();
});
