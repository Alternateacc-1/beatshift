// Going back and forth: what has played once stays finished, and "Story" on the results page
// leads back to where the reader left the story. The browser itself keeps the place of a page.
const page = location.pathname.split("/").pop() || "index.html";

export function played(name) {
  try {
    return sessionStorage.getItem(`beatshift:${name}`) === "1";
  } catch {
    return false; // storage can be switched off
  }
}

export function markPlayed(name) {
  try {
    sessionStorage.setItem(`beatshift:${name}`, "1");
  } catch {
    // Then it plays again next time.
  }
}

const isStory = (url) => /\/(index\.html)?$/.test(new URL(url).pathname);

// A function that goes back to the story, or null if the reader did not come from there.
function wayBack() {
  if (window.navigation?.currentEntry) {
    const before = navigation.entries().slice(0, navigation.currentEntry.index);
    const story = before.findLast((entry) => entry.url && isStory(entry.url));
    return story ? () => navigation.traverseTo(story.key) : null;
  }
  const cameFrom = document.referrer;
  const direct = cameFrom && new URL(cameFrom).origin === location.origin && isStory(cameFrom);
  return direct && history.length > 1 && !location.hash ? () => history.back() : null;
}

if (page !== "index.html") {
  for (const link of document.querySelectorAll('a[href="index.html"]')) {
    link.addEventListener("click", (event) => {
      if (event.ctrlKey || event.metaKey || event.shiftKey) return;
      const back = wayBack();
      if (!back) return;
      event.preventDefault();
      back();
    });
  }
}
