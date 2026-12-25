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
as well, for example `python3 -m http.server 8765 --bind 127.0.0.1 --directory
docs/explorer` from the project folder. Opening `index.html` straight from the
file system does not work, because a browser does not let such a page read its
data files; the page says so when that happens.

The page loads its typefaces from Google Fonts and makes no other request to
another computer. Without a network connection it falls back to the fonts of
the system.

## Where the numbers come from

The numbers on the page are read from the JSON files in `data/`. Those files
are written by the package's own code from the configuration files and their
seeds:

```
make explorer-data
```

`DATA.md` describes every file and field. The command runs the classifier
study, the scenarios, the coverage analysis and the error budget. That took
about ten minutes on a heavily loaded computer and was not timed on an idle
one. It never changes `data/assistant_answers.json`.

The page formats these numbers and draws them. It computes the following
itself, all from numbers in the data files:

- Every share that has its counts in the data is computed from the counts, and
  every interval bound is the Wilson score interval of those counts at the
  95 % level, with the formula of `wilson_interval` in
  `src/radotester/diagnose/evaluate.py` (`wilson` and `exactShares` in
  `js/util.js`). The data files hold the same shares and bounds rounded to
  four decimals; a percentage printed from the rounded value can be 0.1 point
  away from the one computed from the counts, so the page does not print the
  rounded values.
- Differences of two numbers that it shows, for example the rise of the blur
  over the plan, or the points that the network adds over a baseline.

Values that have no counts behind them, which are the lengths in millimetres
and the classifier's probabilities for one machine, are printed from the
four-decimal values in the data files. Where such a value ends in a 5 at the
digit that is rounded away, the last printed digit can be one off from the
unrounded result. That concerns 43 of the 684 printed probabilities and 15 of
the 1,710 lengths printed to two decimals over the 171 machines. The 96 such
values of the six prepared machines were compared with the unrounded
documents, and none differs.

Numbers that are not in the data files are constants in the JavaScript, each
with a comment naming its source, and each marked on the page where it
appears:

- `INDEPENDENT` and `AUDIT` in `js/view-coverage.js`: the independent check of
  the coverage study with other seeds, and two measurements made for its
  audit. They come from the reviewers' reports, which are not in the
  repository.
- `DASHBOARD_MODEL` in `js/view-classifier.js`: the accuracy of the smaller
  model that the dashboard trains, from `docs/model_card.md`. The same file
  says which two of the three pairs are equivalent in kind, by the argument of
  the model card.
- `PUBLISHED` in `js/view-budget.js`: the published end-to-end measurements
  that the project's README cites, with their journal references.
- `FINAL_RUN` and `RECORDING` in `js/view-trust.js`: the last full run of the
  project's tests, lint, type check and figures, and how the assistant's
  answers were recorded. The other statements of that view quote the project's
  README and model card.

If one of these sources changes, the constant has to be changed by hand.

## The recorded explanations

The page is static and cannot ask a language model anything. The explanations
in the first view were recorded ahead of time with
`scripts/record_assistant_answers.py`, which sends the results document of
each of the six prepared machines through the same code that the dashboard's
assistant uses (`radotester.assistant.explain`), with the question "Explain
these results in plain language." The command needs an API key and sends six
requests to an outside service:

```
uv run python scripts/record_assistant_answers.py --dry-run
uv run python scripts/record_assistant_answers.py --date YYYY-MM-DD
```

The first form sends nothing and prints what would be sent. The answers are
stored in `data/assistant_answers.json` with the model and the date, and the
page labels them as recorded. `make explorer-data` does not record them again
and never changes that file. Explanations exist for the six prepared machines;
for every other machine the page says that none was recorded.

How the shipped answers were made: the assistant was run against the real
service 13 times, each time through the project's own code. One request was a
test. Six answers were then recorded and discarded, because most of them said
that the classifier reads the results of the QA tests, when it reads the node
survey. The project's own instructions to the assistant had described the
classifier as matching a fault to the test results. That wording was corrected,
a sentence saying what the classifier reads and a sentence on confused pairs
were added, and the six answers were recorded again on 2026-12-25 with the model
`claude-opus-5-5` and a limit of 8,000 tokens. None of them was cut short,
declined or taken over by a substitute model. Those six are the ones in the
data file.

A reviewer (an AI agent, not a person) then compared every number and
statement of the six answers with the documents the model was given
(`data/assistant_documents.json`). The numbers agree. Four of the six answers
contain a statement that is wrong or that goes beyond the document. The
recordings were not edited: the page shows a reviewer's note under each
recorded answer, marked as added by the project (`corrections` and
`CORRECTED_ANSWERS` in `js/view-break.js`). If the answers are recorded again,
those notes have to be checked against the new text. Two rounds of six answers
are not an evaluation of the assistant.

## How it is hosted

The page is plain HTML, CSS and JavaScript modules with relative paths and no
build step, so the same files work in both places. Every link that leaves the
page goes to the repository on its branch,
https://github.com/AJAKsecretAgent/RadoTester/tree/SlayHacks, because the
documents it names are not among the page's files.

- **As a static site.** The `docs/` folder of the repository can be published
  as it is, and the page is then at `<site>/explorer/`. `docs/.nojekyll` tells
  the host to serve the files unchanged.
- **As an artifact.** The files listed below are published together, with
  their relative paths kept, to an artifact host with a strict content
  security policy. The page keeps to what such a host allows: its own files,
  Google Fonts, plain `#name` addresses, links as plain `<a href>`, no
  pop-ups, no downloads and no storage that it depends on.

### Files that a host needs

```
index.html
css/explorer.css
js/main.js  js/util.js  js/charts.js  js/film.js  js/skymap.js
js/view-break.js  js/view-coverage.js  js/view-classifier.js
js/view-budget.js  js/view-trust.js
data/meta.json  data/scenarios.json  data/coverage.json
data/classifier.json  data/budget.json  data/assistant_answers.json
data/films/no_fault.json and data/films/<fault>.json  (18 files)
```

That is 36 files. The page does not read `data/assistant_documents.json`,
`README.md`, `DATA.md` or `screens/`, so a host does not need them.

## Files

```
index.html            the document: masthead, the five links, the notice
css/explorer.css      the design tokens for the light and the dark theme, and all styles
js/main.js            loads the data, builds the views, routes by the address
js/view-*.js          one file per view
js/film.js            the films and the loupes (canvas)
js/skymap.js          the maps of the 140 beam directions (canvas)
js/charts.js          bar and line charts (SVG)
js/util.js            formatting, shares and intervals from counts, scales, theme, small DOM helpers
data/                 the JSON files (see DATA.md); written by make explorer-data
screens/              three screenshots of the page
```

## What was checked, and what was not

The page was checked in headless Chrome only, by an AI agent and not by a
person:

- Every view at 1440 and 400 pixels in the light and the dark theme: no
  sideways scrolling of the page, and screenshots looked at for clipping and
  overlap.
- The keyboard: every control can be reached and used with a visible focus,
  including the maps of the beam directions, the matrix and the confusion
  table.
- The network log while switching through the five views and clicking through
  20 machines: requests went to the page's own folder and to Google Fonts
  only, also when the page was served from a sub-path.
- The shares and interval bounds that the page computes, against the values in
  the data files to four decimals (no difference), and what the first view
  prints against the data files for all 171 machines.
- The contrast of text against its background, computed from the colour tokens
  of both themes: 4.5 to 1 or more.
- The setting for reduced motion: the page then draws without animation.

It was not tried in another browser, on a phone or with a screen reader, and
it was not tried on the artifact host itself. The simple file server used for
these checks dropped connections while the computer was under heavy load. The
page tries its data files again, and one screenshot had to be taken a second
time.
