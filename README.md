# RadoTester

**Break a simulated radiosurgery machine and see which routine QA tests notice.**

An open-source Python simulator of a generic robotic radiosurgery machine, its five routine quality assurance (QA) tests, a fault-coverage study and a fault classifier.

[Whitepaper](docs/whitepaper.md) · [Model card](docs/model_card.md) · [Devpost text](submission/devpost.md) · Explorer locally: `make explorer`

**Live explorer:** [https://ajaksecretagent.github.io/RadoTester/explorer/](https://ajaksecretagent.github.io/RadoTester/explorer/) · **Project page:** [https://ajaksecretagent.github.io/RadoTester/](https://ajaksecretagent.github.io/RadoTester/)

<p align="center">
  <img src="docs/explorer/screens/stage.gif" width="100%" alt="Animated explorer stage with the joint 1 angle sensor reading wrong by 1 mrad: a Fail badge, 1.57 mm off plan against a 0.95 mm limit, 3 of 5 tests catch it, the classifier names the right fault. A schematic six-joint arm sweeps the radiation source over the beam positions, the planned beam dashed and the delivered beam solid, the broken joint ringed, and the five routine tests along the bottom marked Pass or Fail">
</p>

---

RadoTester puts one fault at a time into a virtual robotic radiosurgery machine, runs the five routine QA tests on it, and measures which faults the tests catch, which they miss, and whether a classifier can name the fault from a simulated survey of every beam position. In the explorer you pick a broken part, drag its size, and watch the delivered beam leave the planned one while the five tests report.

**Research simulation, not clinical software.** Every number here describes this model, not any real machine or patient, and nothing in it may be used to decide whether a real machine can treat.

I designed RadoTester for the SlayHacks hackathon (23 to 25 December 2026): the problem, the three-layer architecture, the physics and QA models, the tolerances taken from the AAPM task group reports, and the acceptance checks each part had to pass. See [My role](#my-role).

## Screenshots

| ![Explorer stage: arm warmed by 24 K, only the arm path check fails](docs/explorer/screens/stage_thermal.png) | ![Explorer stage: target finding off by 0.8 mm, no test fails](docs/explorer/screens/stage_registration_bias.png) |
|---|---|
| "Only the yearly test": the arm warmed by 24 K lands 0.46 mm off plan; only the yearly arm path check fails, and the classifier is right. | The target finding is off by 0.8 mm: no test fails, and the classifier gives no answer. |
| ![Explorer stage: radiation source tilted by 1 mrad](docs/explorer/screens/stage_tool_tilt.png) | ![Explorer stage: one X-ray camera moved by 1.5 mm](docs/explorer/screens/stage_imager_shift_one.png) |
| The radiation source tilted by 1 mrad: 0.69 mm off plan, only the quick aim check fails, the classifier is right. | One X-ray camera moved by 1.5 mm: 0.65 mm off plan, no test fails, the classifier is right. |
| ![Dose views dialog with two films](docs/explorer/screens/dose_dialog.png) | ![Side panel with the five tests and the classifier](docs/explorer/screens/side_panel.png) |
| "Inspect dose views": the delivered dose on two films against the planned outline, 1.57 mm off plan against 0.95 mm. | "Metrics & paper details": the five tests with readings and limits, and the classifier at 100 %. |
| ![Explorer view of the coverage matrix](docs/explorer/screens/explorer_coverage.png) | ![Explorer view of the classifier](docs/explorer/screens/explorer_classifier.png) |
| The coverage matrix: the smallest fault each test catches in at least 95 % of simulated machines. | The classifier against its baselines, with its confusion matrix. |
| ![Coverage matrix of 17 faults against five QA tests](docs/assets/coverage_matrix.png) | ![What passes all five tests: count, dose shift and coverage loss per fault](docs/assets/undetected_faults.png) |
| 17 faults against five tests; an asterisk marks an entry too close to call with these trials. | Occurrences that pass all five tests: how many, their dose shift and their loss of target coverage. |
| ![Confusion matrix of the classifier, 18 classes](docs/assets/diagnosis_confusion.png) | ![Error budget: offset per error source and Sobol indices](docs/assets/error_budget.png) |
| The classifier on 9000 held-out simulated surveys; the three confused pairs are outlined. | The error budget: each source's share of the end-to-end offset (0.217 mm RMS with all seven together). |
| ![Dashboard with the joint 1 angle sensor wrong by 1 mrad](docs/screenshots/dashboard_diagnosis.png) | ![Dashboard with the radiation source shifted by 1 mm](docs/screenshots/dashboard_indistinguishable.png) |
| Local dashboard: joint 1 angle sensor wrong by 1 mrad, 1.57 mm, fail, the classifier right at 100 %. | Local dashboard: source shifted by 1 mm, all five checks pass, the classifier answers "tilted", marked "Right group". |

## Why it matters

- **The tolerances are sub-millimetre, and a test only says pass or fail.** In the end-to-end test the dose centre must lie within 0.95 mm of the target. A failed test does not say what is wrong; the 2011 task group report on robotic radiosurgery QA notes that the daily checks cannot distinguish the source of a misalignment.
- **I found no map of which faults slip through which tests.** RadoTester puts 17 faults at ten sizes each on simulated machines and records which of the five tests fail, as a coverage matrix with intervals.
- **Passing every test is not the same as no dose error.** For each fault it keeps only the occurrences that pass all five tests and measures what they do to the dose: the shift of its centre and the loss of target coverage.
- **A classifier names the fault** from a simulated survey of all 140 beam positions, or declines to answer when unsure.
- **The uncertainty is shown, not hidden.** Every share carries a 95 % interval, entries too close to call carry an asterisk, the classifier has a fair baseline, and three audits overturned five claims before submission.

## How it works

1. **Build the machine.** A generic six-joint arm (`kinematics.forward.forward_kinematics`) carries the radiation source to 140 planned beam positions, called nodes (`nodes.planning.plan_nodes`), 800 mm from the target. Two pinhole X-ray cameras image four markers (`imaging.triangulation.triangulate`), and a rigid fit (`imaging.registration.fit_rigid_transform`) gives the target pose.
2. **Draw a machine in working order.** Seven error sources (`montecarlo/budget.py`) get assumed sizes, set to match published measurements or sit inside published tolerances; nothing was tuned to an end-to-end result. The path is calibrated with the laser (`errors.calibration.calibrate_path`).
3. **Break one part.** `errors.faults.fault_catalogue` holds 17 faults, from joint angle sensors and link lengths to a warm arm, a moved camera and a biased target finding, each at ten sizes.
4. **Deliver and read the dose.** The beams are summed on two virtual films (`dose.film.film_dose`), and `dose.e2e.measure_e2e` reads the offset of the dose centre and the width of the dose edge.
5. **Run the five tests.** `qa.checks.run_suite` runs the daily quick aim check, the monthly full treatment rehearsal (end-to-end film test), the quarterly laser pointer check, the yearly arm path check and the monthly dose pattern check (gamma 2 %/2 mm). `coverage.analysis.coverage_analysis` repeats this on 100 machines, plus 400 for the film-free tests. A test catches a fault at a size when it fails in at least 95 % of its trials.
6. **Survey and classify.** `diagnose.survey.node_survey` records how far the beam and the alignment laser miss at every node, plus four camera-agreement numbers: 564 numbers. A small scikit-learn network (`diagnose.model.fit_model`) names the most likely of 18 classes or abstains.

## What I found

All numbers are simulated (shipped run, seed 0).

- **15 of 17 faults are caught by their designed test at the 95 % level.** The exceptions are the shift and the tilt of one camera: the daily check catches a 3 mm shift of one camera in about nine of ten occurrences, and a 2 mrad tilt in 94.4 % of 500 trials, too close to call. Registration noise counts among the 15 on an entry too close to call.
- **A warm arm is caught only by the yearly test.** Thermal growth of the links is caught only by the annual arm path check, from 21 to 24 K (95.6 % of 500 trials at 21 K, too close to call; 100 % at 24 K), and only under its per-node limit.
- **Blur passes both film tests.** Registration noise at 1.4 mm widens the dose edge by 0.47 mm and moves the centre by 0.30 mm, and passes both film tests at every size tried.
- **What passes all five tests does little to the dose in this model.** Its dose shift stays below 0.95 mm by construction; its loss of target coverage is under one point on average and a few points at most in a single occurrence (shipped run: 0.48 points on average and 1.10 at most; an independent check with 300 trials: 0.8 and 3.0). These are sample values from few trials, not bounds.
- **No false alarms.** Without a fault no test failed: 0 of 500 runs per film-free test, 0 of 100 per film test.
- **The simulated machine is more accurate than real ones.** Over 4000 deliveries the end-to-end offset has a mean of 0.19 mm and a 95th percentile of 0.36 mm, lower than the 0.3 to 0.7 mm published for well-calibrated systems. The likely reason, not tested, is that the model leaves out contributors of a real test such as film and phantom set-up.

## The AI

- **A fault classifier that reads a survey, not the test results.** On 9000 held-out simulated surveys it names the exact fault in 83.3 % [82.5 to 84.1] and the fault or its look-alike in 95.9 %, against 71.5 % for a fair baseline (logistic regression on the numbers and their absolute values). It abstains when unsure, which leaves 37.4 % of fault-free machines unanswered. Two of its three look-alike pairs are equivalent in kind in this survey; the third is a limit of the network. The [model card](docs/model_card.md) holds the full record.
- **An optional plain-language assistant.** The dashboard can ask `claude-opus-5-5` through the Anthropic API to explain the page in everyday words. It sends the page's results as JSON, the question and the conversation; no file path, user name, host name or patient data. Answers are labelled as generated, possibly wrong and not clinical advice. The key comes from the environment or a git-ignored file, never from the repository.
- **Recorded explanations in the explorer.** The assistant was run against the real service 13 times on 25 December 2026. The first round of six recordings was discarded: most answers said the classifier reads the test results, as the project's own instructions had wrongly put it. The explorer shows the second round, with a reviewer's note under each of the six answers: the numbers agree, and four answers contain five wrong or unsupported statements. This shows the assistant works; it is not an evaluation.

## Built in three days

- **2,393 tests**, unit and property-based, passed on Python 3.12 and on Python 3.11 on 25 December 2026. A fresh clone runs 2,375 and skips the 18 tests of the recording script, which calls a paid service and is kept out of the repository. `mypy --strict` and ruff are clean.
- **11 figures** regenerated byte for byte by `make figures` on macOS with Python 3.12; the explorer's data comes from one deterministic command, `make explorer-data`.
- **Independent checks.** A reviewer agent's own reference code agreed with the package to 2.4 × 10⁻¹¹ mm on the beams and found a flaw in the blur metric, since fixed. Three audits (classifier, coverage, key handling and security) then overturned five claims, among them a linear strawman baseline and a dashboard that listened on every network interface. Each fix was checked by a second agent.
- **Two front ends.** A static explorer with five views, from "Break the machine" to "Trust and limits", and a local Streamlit dashboard with a slider for every error source, fault injection, the classifier and the assistant.
- **A frozen protocol.** The classifier's protocol was frozen and the study repeated on a new seed; its headline numbers moved by 0.9 points or less.

## My role

I started from a question I had while reading the AAPM TG 135 report on robotic radiosurgery QA: the end-to-end test gives one number, the offset of the dose centre, and that number cannot say *which* part of the machine is wrong, and random per-beam errors cancel in a centroid so they blur the dose without moving it. I wrote a technical design for the project before any code existed, and I directed the build against it.

- **The problem and the framing.** Test the QA tests themselves: which faults each routine test catches, how small and how soon, and what passes all five.
- **The architecture.** Three layers, each built on the one before: a forward model of the whole targeting chain (arm, beam positions, stereo X-ray imaging, registration, dose and virtual film), a coverage study of the five-test suite, and a fault classifier built on both.
- **The domain models.** The kinematic error model of a generic six-joint arm, 140 nodes at 800 mm, two cameras at ±45°, a blur metric next to the centroid offset so that random error stays visible, the five tests with their frequencies and tolerances from TG 135.B, and the fault catalogue.
- **The studies.** A Sobol error budget checked against root-sum-square, systematic against random error at equal size, a fault-by-test coverage matrix with time to detection, and classifier accuracy against the number of nodes surveyed.
- **The engineering rules.** Pure functions, frozen dataclasses, randomness only through a passed generator, units in names, one room frame with `T_a_b` transforms, every constant in a validated YAML file with its source, and `TODO(verify)` in place of a guessed number.
- **The acceptance checks.** Zero error must give zero offset, a rigid shift of *d* must read back as *d*, small independent errors must agree with root-sum-square, seeded runs must be identical, and the classifier must be scored on held-out data with intervals and no leakage.
- **The judgement calls.** What the project does not claim (not clinical software, no vendor geometry, no motion in v1), which limitations are stated openly, and how the explorer should present the results to a reader who is not a physicist.

I wrote the implementation with an AI coding assistant (Claude Code), working milestone by milestone against this design. Independent automated audits challenged the results, and the corrections are written up under "Challenges" in the [Devpost text](submission/devpost.md). No medical physicist has reviewed the work.

## Run it

Prerequisites: Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone -b SlayHacks https://github.com/AJAKsecretAgent/RadoTester.git
cd RadoTester
uv sync
```

```bash
make explorer       # serve the explorer at http://127.0.0.1:8765/ (this computer only)
make app            # the Streamlit dashboard; its classifier trains at start-up, about 20 s
make test           # the test suite, just under 4 minutes on an idle 10-core laptop
make figures        # regenerate every figure in docs/assets/, about 9 minutes on the same laptop
make explorer-data  # recompute the explorer's data from configs/ and a seed
make lint           # ruff check and format check
make typecheck      # mypy --strict on src/
```

The dashboard binds to `localhost` only, because it has no login and can spend the owner's key. To turn the assistant on, set `ANTHROPIC_API_KEY` or put the key on the first line of a git-ignored file named `token.txt` in the project root. Never commit a key.

Local runs used Python 3.12; a fresh clone on Python 3.11 also passed the style check, the strict type check and all tests, but did not regenerate the figures. The workflow in [.github/workflows/ci.yml](.github/workflows/ci.yml) runs on pushes to `main` and `SlayHacks` and on pull requests; it probably ran once, its result is not known to me, and Linux counts as untested. On Linux without a display, set `MUJOCO_GL=egl`.

## Repo layout

```text
RadoTester/
├── src/radotester/
│   ├── kinematics/       six-joint arm, forward and inverse kinematics
│   ├── nodes/            the 140-node plan
│   ├── imaging/          two pinhole X-ray cameras, triangulation, registration
│   ├── errors/           error sources, path calibration, fault catalogue
│   ├── dose/             dose model, virtual films, end-to-end metric
│   ├── qa/               the five QA tests and gamma analysis
│   ├── montecarlo/       seeded parallel runs, error budget, Sobol sensitivity
│   ├── coverage/         the coverage study and matrix
│   ├── diagnose/         node survey, classifier and its evaluation
│   ├── viz/              3D scene and figures
│   ├── simulation.py     from machine state to delivered dose
│   ├── assistant.py      the optional plain-language assistant
│   └── explorer.py       the explorer's data
├── configs/              every assumption as YAML, each value with its source
├── scripts/              make_figures.py, export_explorer.py
├── app/                  the Streamlit dashboard
├── tests/                unit and property-based tests
├── docs/
│   ├── whitepaper.md     method, results, validation and references
│   ├── model_card.md     the classifier's full record
│   ├── frames.md         conventions and limits of the model
│   ├── assets/           the 11 figures that make figures builds
│   ├── screenshots/      the dashboard
│   └── explorer/         the static explorer page, its data and screenshots
├── submission/           Devpost text, video script, submission checklist
└── Makefile              test, figures, app, explorer, explorer-data, lint, typecheck
```

## Limitations

- **The machine is generic and the dose is geometric.** No scatter, tissue heterogeneity, dose error or target motion; the arm is no vendor's and the imaging geometry is illustrative.
- **The error sizes are assumptions.** The budget, fault ranges, survey noise and the 95 % level are this project's choices, marked `TODO(verify)` in `configs/`.
- **One fault at a time.** Coverage never combines faults, and what passes all five tests rests on 100 paired trials.
- **The survey is simulated.** The classifier knows only its simulator and says nothing about real machines.
- **No physicist review.** No medical physicist has reviewed the work, and it has not been validated on any real machine. It is not a medical device.

## What's next

- Gravity sag of the arm as a new error source.
- Validation against real QA records, including service events with known causes.
- Review by a medical physicist.
- A redo of the studies on the `main` branch with these additions.

References and full method: [docs/whitepaper.md](docs/whitepaper.md).

Licence: MIT, see [LICENSE](LICENSE).
