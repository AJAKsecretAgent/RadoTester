# The explorer

A static web page that shows the results of RadoTester in a browser, with
nothing to install. It is a research and teaching simulation and not clinical
software: every result on the page is a statement about this model, and not
about any real machine or patient.

![The first view in the dark theme: the controls, the verdict line "Fail 1.57 mm off plan (limit 0.95 mm), 3 of 5 tests catch it, Classifier names the right fault", the animated schematic of the machine with the joint 1 sensor ringed, the planned beam dashed and the delivered beam solid, the inset of the target, and the five tests along the bottom](screens/explorer_break.png)

## What it shows

The page has five views, each with its own address (`#break`, `#coverage`,
`#classifier`, `#budget`, `#trust`).

1. **Break the machine.** Pick a broken part, drag its size, and watch an
   animated schematic of the machine deliver its plan, with a line that says
   where the dose lands, which routine tests notice and what the classifier
   answers. The layout is described below.
2. **What the tests catch.** The fault-by-test matrix of the coverage study,
   with the days until a fault is caught in its last column. Selecting a cell
   gives its detection curve with intervals and the 95 % level. A list of
   findings follows, some with links that select the cell behind them.
3. **The classifier.** Accuracy on held-out simulated surveys with intervals,
   the baselines, the confusion matrix, the three look-alike pairs that it
   confuses, accuracy against the number of beam positions, calibration, and
   what declining to answer costs on fault-free machines.
4. **Error budget.** What each error source contributes, the end-to-end result
   of a machine in working order against the tolerance and against published
   measurements, and a shift (a systematic error) against jitter (a random
   one).
5. **Trust and limits.** How the results were checked, what they cannot tell
   you, how the project uses AI, and where to read more.

Every view has the same header: the name and the line "Simulation. Not
clinical software." The footer holds one link to the repository. The first
view opens with its controls; the other four are reached from the list "Deep
dive" in its side panel (or by their address), and each starts with the link
"Back to the machine" and one sentence. A section has a short heading and at
most one caption line, and keeps its longer explanation behind a closed line
such as "How to read this". Only "Trust and limits" is meant to be read as a
text.

### The first view

- **Controls, in one row.** The list "Broken part" holds "Nothing broken" and
  the 17 faults in four groups: "Arm", "Radiation source", "Calibration" and
  "X-ray cameras and target finding". Picking a part sets it to the fifth of
  its ten sizes. The slider "Size" has ten steps, with the value and its unit
  beside it; with "Nothing broken" it is disabled and reads "none". After
  "Try" come five links to prepared machines: "A caught fault", "Only the
  yearly test", "A look-alike pair", "No classifier answer" and "Blur without
  a shift". The sixth prepared machine is "Nothing broken".
- **The verdict line.** Under the controls: a filled badge "Pass" or "Fail"
  for the dose, then for example "1.57 mm off plan (limit 0.95 mm)", "3 of 5
  tests catch it" and "Classifier names the right fault".
- **The stage.** A large animated schematic of the machine, dark in both
  themes: a generic six-joint arm, the couch with the target, and two X-ray
  cameras (sources above, imagers in the floor). The radiation source travels
  through the 140 planned beam positions in about 9 seconds, then holds the
  finished picture briefly and starts again. At each position the planned
  beam, aimed at the target centre, is a dashed ghost line, and the delivered
  beam is a solid glowing line that misses by the miss of that position in
  the simulated node survey of the selected machine, drawn 50 times larger.
  The line under the stage says so: "Misses drawn 50 x larger. Schematic, not
  to scale." The broken part has a pulsing ring (for a camera or
  target-finding fault, the cameras and the found target are marked). Top
  left: the fault's label and size, or "Nothing broken" and "everyday errors
  only". On the right, an inset "Target, seen along each beam" collects where
  each beam passed the target, in millimetres ("Rings 1 mm apart. Open ring:
  mean of the hits"), with the counter "N of 140 beam positions". Along the
  bottom, the five tests with "Pass" or "Fail" and their reading; the quick
  aim check and the laser pointer check pulse when the sweep reaches the
  positions they use, and the other three light up when the sweep is
  complete. With reduced motion, all 140 beams are drawn at once as a still
  picture.
- **What is real and what is not, on the stage.** Real: the 140 source
  positions of `data/meta.json` and, at each one, the surveyed miss of the
  beam from `data/scenarios.json`. Schematic: the room, the arm's links and
  pose (a simple planar two-link reach, chosen for illustration and not the
  kinematics of the model), the cameras, and the order in which the positions
  are visited, which was chosen for smooth motion because the data give no
  treatment order. The misses on the arm are enlarged 50 times on every
  machine; the inset shows the misses in millimetres, without that factor.
- **"Inspect dose views".** A button on the stage that opens the dialog "Dose
  views": the delivered dose on two films, "End view" (seen from the end of
  the couch) and "Side view", each with the delivered outline solid, the
  planned outline dashed, a cross at the planned centre and a 10 mm scale
  bar. Under each film a circle magnifies the centre, with the 0.95 mm limit
  as a dashed ring drawn to scale. Two lines give the distance off plan with
  its limit ("Off plan ... limit ...") and the edge width with its planned
  value ("Edge width ... planned ...").
- **"Metrics & paper details".** A second button that opens a side panel,
  closed when the page opens. It holds "Tests" (the five routine tests, one
  line each: pass or fail, name, how often it is run, reading and limit;
  the link "How often does each test catch it?"; and "What each test does",
  one sentence per test and how often it fails over many simulated machines
  with this fault at this size), "Classifier" (the answer, one line marked
  "Right", "Right pair", "Wrong" or "No answer" with a judgement, the three
  most probable candidates as bars, and the link "How often is it right?"),
  the closed sections "What the classifier measured" (the two maps of the
  140 beam positions, radiation beam and alignment laser, which can be read
  with the pointer or the arrow keys, and the four stereo gaps), "A language
  model's recorded explanation of this machine" (six prepared machines only,
  labelled as recorded, with the reviewer's note) and "How to read this",
  and last the list "Deep dive": "What the tests catch", "The classifier",
  "Error budget", "Trust and limits" and "Code and documentation".

The page opens on "Joint 1 angle sensor reads wrong" at 1 mrad. A mark is a
shape and a word in colour: an open ring for "Pass" and "Right", a filled
diamond for "Fail" and "Wrong", a triangle for "Right pair" and a dash for
"No answer".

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

The page loads its one typeface, IBM Plex Sans, from Google Fonts and makes
no other request to another computer. Without a network connection it falls back to the fonts of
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
- Differences of two numbers that it shows, for example the points that the
  network adds over a baseline.

Values that have no counts behind them, which are the lengths in millimetres
and the classifier's probabilities for one machine, are printed from the
four-decimal values in the data files. Where such a value ends in a 5 at the
digit that is rounded away, the last printed digit can be one off from the
unrounded result. On the first layout of the first view, before both rebuilds, which printed more values per
machine, that concerned 43 of the 684 printed probabilities and 15 of the
1,710 lengths printed to two decimals over the 171 machines. The 96 such
values of the six prepared machines were compared with the unrounded
documents, and none differed. Neither count was repeated after either
rebuild; the current view prints from the same four-decimal values.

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
  that the project's whitepaper cites, with their journal references.
- `FINAL_RUN` and `RECORDING` in `js/view-trust.js`: the last full run of the
  project's tests, lint, type check and figures, and how the assistant's
  answers were recorded. The other statements of that view quote the project's
  whitepaper and model card.

If one of these sources changes, the constant has to be changed by hand.

## The recorded explanations

The page is static and cannot ask a language model anything. The explanations
in the side panel of the first view were recorded ahead of time with
`scripts/record_assistant_answers.py`, which sends the results document of
each of the six prepared machines through the same code that the dashboard's
assistant uses (`radotester.assistant.explain`), with the question "Explain
these results in plain language." The command needs an API key and sends six
requests to an outside service. That script calls a paid service and is kept on the owner's machine only: it is not in the repository, and its tests are skipped where it is absent.

```
uv run python scripts/record_assistant_answers.py --dry-run
uv run python scripts/record_assistant_answers.py --date YYYY-MM-DD
```

The first form sends nothing and prints what would be sent. The answers are
stored in `data/assistant_answers.json` with the model and the date, and the
page labels them as recorded. `make explorer-data` does not record them again
and never changes that file. Explanations exist for the six prepared machines;
for every other machine the section is not shown.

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
recorded answer, marked as added by the project (`corrections`,
`CORRECTED_ANSWERS` and `reviewNote` in `js/view-break.js`). If the answers are recorded again,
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
js/main.js  js/util.js  js/charts.js  js/film.js  js/skymap.js  js/stage.js
js/view-break.js  js/view-coverage.js  js/view-classifier.js
js/view-budget.js  js/view-trust.js
data/meta.json  data/scenarios.json  data/coverage.json
data/classifier.json  data/budget.json  data/assistant_answers.json
data/films/no_fault.json and data/films/<fault>.json  (18 files)
```

That is 37 files. The page does not read `data/assistant_documents.json`,
`README.md`, `DATA.md` or `screens/`, so a host does not need them.

## Files

```
index.html            the document: the name and the line "Simulation. Not clinical software."
css/explorer.css      the design tokens for the light and the dark theme, and all styles
js/main.js            loads the data, builds the views, routes by the address
js/view-*.js          one file per view
js/stage.js           the animated schematic of the machine on the first view (canvas)
js/film.js            the films and the magnified circles (canvas)
js/skymap.js          the maps of the 140 beam positions (canvas)
js/charts.js          bar and line charts (SVG)
js/util.js            formatting, shares and intervals from counts, scales, theme, small DOM helpers
data/                 the JSON files (see DATA.md); written by make explorer-data
screens/              three screenshots of the page (dark theme)
```

The page was rebuilt twice on 25 December 2026: in the morning to a simpler
layout of three columns, and around noon to the animated stage with the dose
views in a dialog and the details in a side panel. The first rebuild added
and removed no file; the second added `js/stage.js`. Neither changed anything
under `data/`.

## What was checked, and what was not

Every check was made in headless Chrome only, by AI agents and not by a
person.

**On the first layout** (the page as it was before both rebuilds):

- Every view at 1440 and 400 pixels in the light and the dark theme: no
  sideways scrolling of the page, and screenshots looked at for clipping and
  overlap.
- The keyboard: every control could be reached and used with a visible focus,
  including the maps of the beam positions, the matrix and the confusion
  table.
- The network log while switching through the five views and clicking through
  20 machines: requests went to the page's own folder and to Google Fonts
  only, also when the page was served from a sub-path.
- The shares and interval bounds that the page computes, against the values in
  the data files to four decimals (no difference), and what the first view
  printed against the data files for all 171 machines.
- The contrast of text against its background, computed from the colour tokens
  of both themes: 4.5 to 1 or more. The rebuilds changed the colour tokens, and
  the contrast was not computed again.
- The setting for reduced motion: the page then drew without animation. The
  current page keeps that rule (the stage then draws all 140 beams at once as
  a still picture); this agent did not try it.

**On the first rebuild** (the three-column layout of the morning), as the
agent that rebuilt it reports:

- All 171 machines were stepped through with the list and the slider, with
  every closed section open. For each, the sentence, the pass and fail marks,
  the readings and the classifier's answer were compared with
  `data/scenarios.json`, every picture was drawn, and no "undefined" or "NaN"
  appeared.
- No error or warning in the console on any of the five views, at 1440 and
  400 pixels, in the light and the dark theme, or when served from a
  sub-path.
- At 400 and 360 pixels every view is one column and the page does not scroll
  sideways.
- Requests went to the page's own folder and to Google Fonts only.
- The slider moves with the arrow keys and shows its focus, and the maps of
  the beam positions answer the arrow keys. The list takes the focus, but a
  change of its value with the arrow keys could not be confirmed in headless
  Chrome on a Mac.
- With a data file blocked, the page says that its data could not be loaded.

On the same layout, a second agent, while it brought these documents up to date, opened the five
views at 1440 by 1100 pixels and, by script, moved the slider through four
sizes, followed the Try links and picked two entries of the list: the
sentences agreed with `data/scenarios.json`, and the console showed no error
or warning.

A third agent then checked that layout with its own scripts. It walked
all 171 machines through the list and the slider and compared the sentence,
the dose lines, each test's mark and reading and the classifier's answer with
`data/scenarios.json`, and compared 945 values of the other views with their
data files: no mismatch after its fixes. It found and fixed seven defects,
among them a planned outline that was drawn solid and a no-answer line that
gave the sum of a look-alike pair as the best guess of one fault.

**On the animated version** (the current page), as the agent that built it
reports: all 171 machines were walked through the list and the slider with no
mismatch against `data/scenarios.json`, the console showed zero errors, and
frame times were at 60 Hz, all in headless Chrome. The animated version was
not tried in a real browser window. The three files in `screens/` were
retaken on it at about 11:56 on 25 December, in the dark theme.

The page was not tried in another browser, on a phone or with a screen
reader, and it was not tried on the artifact host itself.
During the earlier checks the simple file server dropped connections while
the computer was under heavy load; the page tries its data files again, and
one screenshot had to be taken a second time.
