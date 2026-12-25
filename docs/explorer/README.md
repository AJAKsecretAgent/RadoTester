# The explorer

A static web page that shows the results of RadoTester in a browser, with
nothing to install. It is a research and teaching simulation and not clinical
software: every result on the page is a statement about this model, and not
about any real machine or patient.

![The explorer with one joint sensor fault selected](screens/explorer_break.png)

## What it shows

The page has five views, each with its own address (`#break`, `#coverage`,
`#classifier`, `#budget`, `#trust`).

1. **Break the machine.** Pick one of 17 faults and its size, or one of six
   prepared machines, or no fault. The page shows the planned and the delivered
   dose on two films with the 0.95 mm tolerance drawn to scale, the readings of
   the five QA tests with pass or fail and how often each test fails over many
   simulated machines, the survey of the 140 beam directions, the answer of the
   fault classifier, and a recorded explanation by a language model where one
   exists.
2. **What the tests catch.** The fault-by-test matrix of the coverage study.
   Selecting a cell gives its detection curve with intervals, the 95 % level
   and the time to detection.
3. **The classifier.** Accuracy on held-out simulated surveys with intervals,
   the baselines, the confusion matrix, the three confused pairs, accuracy
   against the number of nodes, calibration, and what declining to answer costs
   on fault-free machines.
4. **Error budget.** What each error source contributes, the end-to-end result
   of a machine in working order against the tolerance and against published
   measurements, and a systematic error against a random one.
5. **Trust and limits.** How the results were checked, what they cannot tell
   you, how the project uses AI, and where to read more.

## Open it on your computer

```
make explorer
```

Then open http://127.0.0.1:8765/ in a browser. The command serves this folder
to your own computer only and needs `uv`; `make explorer EXPLORER_PORT=8001`
uses another port. Any other static file server pointed at this folder works
as well. Opening `index.html` straight from the file system does not work,
because a browser does not let such a page read its data files; the page says
so when that happens.

The page loads its typefaces from Google Fonts and makes no other request to
another computer. Without a network connection it falls back to the fonts of
the system.

## Where the numbers come from

Every number on the page is read from the JSON files in `data/`. Those files
are written by the package's own code from the configuration files and their
seeds:

```
make explorer-data
```

`DATA.md` describes every file and field. The page formats these numbers,
draws them, and in a few places subtracts one shown number from another (for
example the rise of the blur over the plan). It adds no result of its own,
with these exceptions, each marked where it appears:

- A few sentences quote numbers that are not in the data files: the
  independent coverage check with other seeds, the comparison of two ways to
  score the arm path check, and the accuracy of the dashboard's smaller model.
  They are constants in `js/view-coverage.js` and `js/view-classifier.js`,
  taken from the reviewers' reports and the model card.
- The published end-to-end measurements in the error-budget view are the ones
  the project's README cites.

The data files hold shares to four decimals. A percentage printed to one
decimal can therefore differ by 0.1 point in its last digit from the same
percentage computed from the counts, which the page prints next to it.

## The recorded explanations

The page is static and cannot ask a language model anything. The explanations
in the first view were recorded once, ahead of time, with
`scripts/record_assistant_answers.py`, which sends the same results document
through the same code path that the dashboard uses. They are stored in
`data/assistant_answers.json` with the model and the date, and the page labels
them as recorded. `make explorer-data` does not record them again and never
changes that file. Explanations exist for the six prepared machines; for every
other machine the page says that none was recorded.

## How it is hosted

The page is plain HTML, CSS and JavaScript modules with relative paths and no
build step, so the same files work in both places.

- **As a static site.** The `docs/` folder of the repository can be published
  as it is. `docs/.nojekyll` tells the host to serve the files unchanged.
- **As an artifact.** The files of this folder are published together to an
  artifact host with a strict content security policy. The page keeps to what
  such a host allows: its own files, Google Fonts, no pop-ups, no downloads
  and no storage that it depends on.

## Files

```
index.html            the document: masthead, the five links, the notice
css/explorer.css      the design tokens for the light and the dark theme, and all styles
js/main.js            loads the data, builds the views, routes by the address
js/view-*.js          one file per view
js/film.js            the films and the loupes (canvas)
js/skymap.js          the maps of the 140 beam directions (canvas)
js/charts.js          bar and line charts (SVG)
js/util.js            formatting, scales, theme and small DOM helpers
data/                 the JSON files (see DATA.md); written by make explorer-data
screens/              three screenshots of the page
```
