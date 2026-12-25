// Start-up of the explorer: load the data files, build the five views and
// switch between them by the name after the # of the address.

import { el, exactShares, onThemeChange, watchTheme } from "./util.js";
import { OPENING_SCENARIO, createBreakView } from "./view-break.js";
import { createBudgetView } from "./view-budget.js";
import { createClassifierView } from "./view-classifier.js";
import { createCoverageView } from "./view-coverage.js";
import { createTrustView } from "./view-trust.js";

const VIEWS = ["break", "coverage", "classifier", "budget", "trust"];
const DATA_FILES = {
  meta: "data/meta.json",
  scenarios: "data/scenarios.json",
  coverage: "data/coverage.json",
  classifier: "data/classifier.json",
  budget: "data/budget.json",
  answers: "data/assistant_answers.json",
};

// A request that fails is tried again this many times, after a short
// wait: a small local server sometimes drops one of many parallel requests.
const RETRIES = 2;
const RETRY_WAIT_MS = 400;

async function loadJson(path) {
  let failure = null;
  for (let attempt = 0; attempt <= RETRIES; attempt += 1) {
    if (attempt) await new Promise((resolve) => setTimeout(resolve, RETRY_WAIT_MS * attempt));
    try {
      const response = await fetch(path);
      if (!response.ok) throw new Error(`${path} answered ${response.status}`);
      return await response.json();
    } catch (error) {
      failure = error;
    }
  }
  throw failure;
}

function showFailure(error) {
  const fromFile = window.location.protocol === "file:";
  document.getElementById("app").replaceChildren(
    el(
      "p",
      { class: "boot-note", role: "alert" },
      fromFile
        ? "This page reads its data over HTTP, which a browser does not allow for a page opened from the file system. In the project folder run "
        : "The data of this page could not be loaded. Reload the page, or serve the folder docs/explorer over HTTP with ",
      el("code", {}, "make explorer"),
      fromFile ? " and open http://127.0.0.1:8765/." : `. (${error.message})`,
    ),
  );
}

async function start(restored) {
  const saved = restored || {};
  const state = {
    scenario: typeof saved.scenario === "string" ? saved.scenario : OPENING_SCENARIO,
    cell: saved.cell || null,
    confusion: saved.confusion || null,
  };
  window.claude?.hot?.snapshot?.(() => ({ ...state }));

  let loaded;
  try {
    const names = Object.keys(DATA_FILES);
    const values = await Promise.all(names.map((name) => loadJson(DATA_FILES[name])));
    loaded = Object.fromEntries(names.map((name, index) => [name, values[index]]));
    // Shares and interval bounds are computed from their counts (util.js).
    exactShares(loaded);
  } catch (error) {
    showFailure(error);
    return;
  }

  const filmFiles = new Map();
  const data = {
    ...loaded,
    /** The film file of one fault, or of "no_fault"; fetched once. */
    loadFilms(key) {
      if (!filmFiles.has(key)) {
        filmFiles.set(key, loadJson(`data/${loaded.scenarios.film_files[key]}`));
      }
      return filmFiles.get(key);
    },
  };

  const app = document.getElementById("app");
  const sections = Object.fromEntries(
    VIEWS.map((name) => [name, el("section", { class: `view view-${name}`, id: `view-${name}` })]),
  );
  app.replaceChildren(...Object.values(sections));
  const api = { changed: () => {} };
  const views = {
    break: createBreakView(sections.break, data, state, api),
    coverage: createCoverageView(sections.coverage, data, state, api),
    classifier: createClassifierView(sections.classifier, data, state, api),
    budget: createBudgetView(sections.budget, data, state, api),
    trust: createTrustView(sections.trust, data, state, api),
  };

  // The four other views open from the side panel of the first and lead
  // back to it.
  for (const name of VIEWS.slice(1)) {
    sections[name].prepend(el("p", { class: "back" }, el("a", { href: "#break" }, "Back to the machine")));
  }

  const links = [...document.querySelectorAll("#views a")];
  function route() {
    const name = window.location.hash.replace("#", "");
    const view = VIEWS.includes(name) ? name : VIEWS[0];
    document.body.dataset.view = view;
    for (const key of VIEWS) {
      sections[key].hidden = key !== view;
      if (key !== view) views[key].hide?.();
    }
    for (const anchor of links) {
      if (anchor.getAttribute("href") === `#${view}`) anchor.setAttribute("aria-current", "page");
      else anchor.removeAttribute("aria-current");
    }
    views[view].show();
  }
  window.addEventListener("hashchange", () => {
    route();
    window.scrollTo(0, 0);
  });
  watchTheme();
  onThemeChange(() => views.break.show());
  route();
  document.body.dataset.ready = "true";
  try {
    // The page loaded: a later failure may reload it once again (see index.html).
    window.sessionStorage.removeItem("explorer-reloaded");
  } catch (error) {
    // Storage is not available; the page works without it.
  }
}

if (window.claude?.hot?.ready) window.claude.hot.ready(start);
else start(window.claude?.hot?.data ?? {});
