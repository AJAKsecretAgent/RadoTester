# RadoTester

<p align="center">
  <img src="docs/assets/hero.png" width="820" alt="3D render of the simulated treatment room: a six-joint robot arm holding a linear accelerator over a couch, a ball-shaped test object on the couch, two X-ray sources above with their detectors on the floor, and 140 beams converging on the target from dots that mark the beam positions">
</p>

RadoTester is an open-source Python simulator that puts faults into a virtual robotic radiosurgery machine, runs the routine quality assurance (QA) tests on it, and measures which faults the tests catch, which they miss, and whether a machine-learning model can name the fault from a simulated survey of every beam position.

**Research simulation, not clinical software.** Every result below is a statement about this model, not about any real machine or patient; figures taken from publications are cited as such.

<p align="center">
  <img src="docs/assets/nodes.gif" width="720" alt="Animation: the robot arm carries the linear accelerator from one beam position to the next, and the beam that is being fired is drawn in red towards the target">
</p>

*The arm stepping through its beam positions (nodes), with the active beam in red. The picture is drawn from the same kinematic parameters as the calculations.*

## What it is and what it asks

A robotic radiosurgery machine treats a tumour with many narrow radiation beams that cross at the target. A linear accelerator (linac, the device that makes the beam) is carried by a robot arm to fixed positions called nodes, and two X-ray cameras locate the target so that each beam can be aimed at it [1, 2]. There is little room for error: a small error in locating the target in one session risks under-treating parts of the tumour by 20 % or more [3]. Clinics therefore run scheduled QA tests with published tolerances: in the end-to-end test a test object with film inside (a phantom) is treated like a patient, and the centre of the dose must lie less than 0.95 mm from the centre of the target [1, 2]. A test says pass or fail, not what is wrong: the 2011 task group report notes that the daily checks cannot distinguish the source of a misalignment [2], and a risk-analysis report notes the lack of hard data relating the size of an error to its occurrence, severity and detectability scores [4]. RadoTester asks, in simulation: **which machine faults do the routine tests catch, which slip through, and can a model name the fault from a survey of the beam positions?**

```mermaid
flowchart TD
    A[Error budget and fault catalogue] --> B[Robot arm and X-ray imaging chain]
    B --> C[140 delivered beams]
    C --> D[Dose on two virtual films]
    C --> E[Five QA tests with published tolerances]
    D --> E
    C --> F[Node survey of beam and laser misses]
    E --> G[Coverage matrix and what slips through]
    F --> H[Fault classifier]
    G --> I[Dashboard and optional assistant]
    H --> I
```

We found no open-source simulator that combines robot kinematics, stereo X-ray locating, dose and the routine QA tests, and no published fault classifier for the machine QA of robotic radiosurgery: absence of evidence, not proof. One open-source library is documented as analysing QA images and data [5]; another computes and optimises dose [6].

## The error budget

An error budget lists what can push a beam off target on a machine in working order, with a size for each. The 2011 report gives component tolerances but no quantitative budget [2], so this one is the project's own. Each size is an assumption, set so that the component it produces in the simulator matches a published measurement or sits inside a published tolerance. Arm pointing after calibration matches 0.1 ± 0.04 mm [7]. X-ray locating matches 0.2 mm and 0.2° [8]. The offset between alignment laser and beam, about 0.2 mm root mean square, sits well inside the recommended 0.5 mm at 80 cm [1]; how far inside is this project's choice. Nothing was tuned to an end-to-end result.

<p align="center">
  <img src="docs/assets/error_budget.png" width="900" alt="Three bar charts over seven error sources. Left: end-to-end offset with each source alone, from 0.007 mm for detector noise to 0.118 mm for tool offset and tilt, with lines at 0.217 mm for all sources together and 0.209 mm for their root sum of squares. Middle and right: Sobol sensitivity indices of the offset and of the blur, with 95 % intervals">
</p>

**Left:** the root-mean-square end-to-end offset of 500 simulated deliveries with one source active at a time, from 0.118 mm (tool offset and tilt) and 0.098 mm (camera shift) down to 0.007 mm (detector noise). All together give 0.217 mm, against 0.209 mm as the root sum of squares. **Middle and right:** Sobol indices, the share of the spread of a result that each source explains. Counted with its interactions with the other sources (the total-order index, hatched bars), the tool error has the largest share of the offset (about 0.5) and dominates the blur of the dose edge (about 0.85); the 95 % intervals are drawn on the bars.

<p align="center">
  <img src="docs/assets/e2e_histogram.png" width="900" alt="Histogram of the simulated end-to-end offset of 4000 deliveries at the nominal error budget: mean 0.19 mm, 95th percentile 0.36 mm, and no delivery above the 0.95 mm tolerance">
</p>

Over 4000 simulated deliveries the offset has a mean of 0.19 mm and a 95th percentile of 0.36 mm; none exceeds the 0.95 mm tolerance. **This is lower than published measurements:** 0.3 to 0.7 mm for a well-calibrated system [2]; 0.29 ± 0.10 to 0.53 ± 0.16 mm in one commissioning study [7]; 0.40 ± 0.18 to 0.55 ± 0.20 mm in more than 200 film tests on one system [9]. The model leaves out contributors of a real test: film and phantom set-up, CT and planning resolution, dose calculation, mechanical play, and more. That is the likely reason; it was not tested.

## Systematic against random error

<p align="center">
  <img src="docs/assets/systematic_vs_random.png" width="900" alt="Three dose maps and one dose profile. Plan: centroid shift 0.00 mm, edge width 2.77 mm. Systematic 2 mm error on every beam: shift 2.02 mm, width 2.79 mm. Random 2 mm error per beam: shift 0.09 mm, width 3.11 mm">
</p>

A 2 mm error in the estimated target position is applied in two ways to an otherwise perfect machine. Systematic (the same for every beam): the dose centre moves 2.02 mm and the edge stays sharp, with 2.79 mm between the 80 % and 50 % dose levels against 2.77 mm in the plan. Random (a new draw for every beam, 2 mm root mean square): the centre moves 0.09 mm and the edge widens to 3.11 mm.

**A systematic error moves the dose; a random error blurs it.** This is the rule taught for treatment margins: execution (random) errors blur the dose distribution, preparation (systematic) errors shift it (lecture slides [10], restated in a 2025 paper [11]). The margin recipe treats them separately: 2.5 times the standard deviation of the systematic errors plus a random-error term [12]. In this model, a test that reads the position of the dose centre, as the end-to-end test does, does not see such a random error.

## What the QA tests catch, and what slips through

Five tests are modelled, with the tolerances and schedules of the 2025 addendum to the task group report [1]; the day counts are this project's conversion.

| Test | What the model measures | Interval | Tolerance |
|---|---|---|---|
| Daily ball-target check | Miss of two beams aimed at a ball | 1 day | < 0.95 mm from baseline (the 2011 report: < 1 mm [2]) |
| Static end-to-end test | Offset of the dose centre on two films | 30 days | < 0.95 mm |
| Laser-to-radiation coincidence | Distance between alignment laser and beam at 80 cm | 91 days | < 0.5 mm preferred, < 1.0 mm acceptable |
| Path verification | Miss of the laser at every node, without imaging (the real test needs a service engineer [1]) | 365 days | each node < 0.5 mm; RMS < 0.3 mm preferred, < 0.5 mm acceptable |
| Delivery QA | Gamma analysis of delivered against planned films: a point-by-point comparison that allows a set dose difference and a set distance; a point fails where its gamma value exceeds 1 [13] | 30 days | 2 %/2 mm, > 90 % of points pass |

Each of the 17 faults is put on 100 simulated machines drawn from the error budget, at ten sizes. A test detects a fault at a size when it fails in at least 95 of the 100 trials. Without a fault, no test failed in any trial.

<p align="center">
  <img src="docs/assets/coverage_matrix.png" width="860" alt="Coverage matrix of 17 faults against the five QA tests. Each cell gives the smallest fault size that the test fails in at least 95 % of 100 simulated trials, or a dash where the fault is not detected within its range; a last column gives the days to detection at the largest size">
</p>

Findings of this model:

- **Camera faults are the least reliably caught and move the dose the most.** A shift of one camera by up to 3 mm is not reliably detected by any test: at 3 mm the best test fails in 89 % of trials, while the dose moves 1.82 mm on average. Some shift directions hardly change the estimated target position. Tilts of one or both cameras stay just under the 95 % level up to 1.8 and 1.6 mrad, with mean dose shifts of 2.30 and 2.77 mm.
- **Two slow changes of the arm are seen only once a year.** Thermal growth of the links (from 21 K) and a path calibration that no longer matches the arm are caught only by the annual path verification.
- **Random registration noise blurs the dose and passes the dose-based tests.** At 1.4 mm it widens the dose edge by 0.47 mm and shifts the centre by 0.30 mm. The end-to-end test and delivery QA pass it at every size tried; only the daily two-beam check reacts, from 1.6 mm.
- **Delivery QA at 2 %/2 mm reaches the detection level in one cell** (encoder offset of joint 1 at 2 mrad). The laser test sees only the two tool faults, which the end-to-end test does not reliably catch.

<p align="center">
  <img src="docs/assets/undetected_faults.png" width="900" alt="Bar chart ranking the 17 faults by loss of target coverage at the largest size that no single test detects reliably. Tilt of both imagers at 1.6 mrad, tilt of one imager at 1.8 mrad and shift of one imager at 3 mm lead; each bar is labelled with the dose shift, the blur and the share of trials in which the best test fails">
</p>

Each fault is shown at the largest size that no single test detects reliably, ranked by how much of the target volume falls below its planned dose level (about 8, 6 and 4 percentage points for the top three). "Not reliably detected" is not "never detected": for the top three the best test still fails in 89 to 94 % of trials. With 100 trials a probability near 95 % is known to about ± 4 points, so a cell can move by one step with another seed.

## Naming the fault from the measurements

The classifier is a small neural network (scikit-learn, two hidden layers) that reads one simulated measurement, the node survey, and names the most likely of 18 classes: "no fault" and the 17 faults.

| What | How |
|---|---|
| Input | At each of the 140 nodes, how far the image-guided beam and the alignment laser each miss their aim point, plus one number per phantom marker for how well the two cameras agree: 564 numbers, with an assumed measurement noise of 0.1 mm |
| Data | All simulated: a machine drawn from the error budget plus one fault at 20 to 100 % of its largest size |
| Split | 27,000 training, 5,400 validation and 9,000 test surveys, from separate branches of one seed, sharing no machine, fault or noise draw |
| Protocol | Network fitted on training data; every choice made on validation data; test set used once per reported number |
| Leakage tests | No row and no number of the test set occurs in another set; the fitted model does not change with the test set |

Such a survey is not a routine QA test; a detector-array test of the constancy of the beam path has been published for a robotic system [14].

<p align="center">
  <img src="docs/assets/diagnosis_confusion.png" width="820" alt="Confusion matrix of the fault classifier on 9000 simulated test surveys, 18 classes. The diagonal is 96 to 100 % for encoder offsets, thermal growth, link length and stale calibration. Three outlined two-by-two blocks mark the pairs that are confused with each other. Exact fault named in 83.3 %, fault or its group in 95.9 %">
</p>

| On 9000 held-out simulated surveys | Result | 95 % interval |
|---|---|---|
| Exact fault named | 83.3 % | 82.5 to 84.1 |
| Fault or a member of its group named | 95.9 % | 95.4 to 96.3 |
| Right fault among the top two | 97.4 % | 97.1 to 97.7 |
| Same network without the camera-agreement numbers | 79.8 % | 79.0 to 80.6 |
| Baseline: logistic regression | 13.8 % | 13.1 to 14.5 |
| Baseline: chance, 18 equal classes | 5.6 % | 5.1 to 6.0 |
| With abstention: surveys answered | 89.6 % | 88.9 to 90.2 |
| With abstention: right group among the answers | 98.9 % | 98.7 to 99.1 |
| "No fault" answers that are right | 80.9 % | 77.4 to 83.9 |
| Exact fault named, faults at 20 to 40 % of largest size | 76.8 % | 75.0 to 78.6 |

**What it cannot reliably tell apart, and why.** Encoder offsets of each joint, thermal growth, a changed link length and a stale calibration are named in 96 to 100 % of cases. Three pairs are confused. In each pair, the noise-free surveys of one fault can be built from those of the other, which points to a limit of the measurement and not of the network; that check is necessary for the two to be indistinguishable, not a proof. The separation is partial: within a pair the network picks the right member in 56 to 63 % of cases, against 50 % for a coin.

| Pair | Why the survey hardly separates them |
|---|---|
| Tool offset, tool tilt | The survey sees each beam at one distance. A tilt about the source and a sideways offset of the source move that point alike; separating them needs a second distance. |
| Shift of one camera, tilt of one camera | A small tilt of a camera about its X-ray source moves its line of sight sideways at the target, as a shift does. |
| Shift of both cameras, registration bias | Each displaces the estimated target by one constant vector and leaves the two cameras in agreement. |

**Abstention.** The classifier answers only when the probability of its best group reaches a threshold, set on validation data for a target fixed in advance: 99 % right among the answers. It lands just under that target, and 37 % of fault-free surveys get no answer. Stated probabilities between 0.5 and 0.9 are 5.5 to 13.4 points too high.

<p align="center">
  <img src="docs/assets/diagnosis_nodes.png" width="900" alt="Two line charts. Left: exact accuracy against the number of nodes measured, rising from about 48 % with one evenly chosen node to about 83 % with four and flat from eight on, where nodes spread evenly, ranked by the model or drawn at random give the same accuracy within one point. Right: accuracy against fault size, for the exact fault and for its group">
</p>

**How many nodes are needed.** Accuracy saturates at about 8 nodes: 83.4 % [82.6 to 84.1] with 8 evenly spread nodes, 83.3 % [82.5 to 84.1] with all 140. Choosing nodes with the model is no better than spreading them evenly: a negative result.

**Replication.** During development the rule that groups indistinguishable faults was revised once after a test confusion matrix had been seen. The protocol was then frozen and the study repeated on a new seed, with the abstention target raised from 95 % to 99 % before any new result existed. The numbers here are from that repetition; the headline numbers moved by 0.9 points or less. A first run on the new seed was discarded because the configuration still named another candidate network; its test results (83.5 % exact, 95.9 % for the group) had been seen and are reported in the model card.

The closest earlier classifiers that we know of were trained on simulated patient-specific QA data for conventional machines [15, 16]. The full record is in the [model card](docs/model_card.md).

### The plain-language assistant (optional)

The dashboard can ask a language model to explain the page in everyday words. The model is given only the numbers on the page, as one JSON document, and is told to treat them as data, to use no other numbers, to give no clinical or treatment advice, never to say whether a real machine is safe to use, and not to override the classifier's answer. Its output is captioned as generated, possibly wrong and not clinical advice. Without an API key it is off. It uses the official Anthropic Python SDK (model `claude-opus-5-5`, streamed; a request that this model declines is passed by the service to its recommended substitute model).

### Responsible use of AI

- **Simulated data only.** There are no patient data and no real-machine data anywhere in the project.
- **Held-out evaluation with intervals.** Accuracies are measured on data that no fit and no decision had seen, with 95 % intervals and two baselines.
- **A model card.** [docs/model_card.md](docs/model_card.md) gives data, protocol, per-class results, calibration and failure modes.
- **Abstention instead of guessing.** Below its threshold the classifier gives no answer and lists the candidates.
- **A grounded, labelled assistant.** It sees only the page's numbers, and its text is marked as generated.
- **No stored secrets.** The API key is read from the environment or a git-ignored file and is never written anywhere.
- **No claim beyond the simulator.** An AAPM task group report on computer-aided diagnosis in medical imaging states that most published machine-learning models for clinical decision support are not ready for clinical deployment [17], and a joint ESTRO and AAPM guideline covers the development, clinical validation and reporting of AI models in radiation therapy [18]. This classifier has had no such validation.

## The dashboard

`make app` opens a Streamlit page written for a reader who is not a physicist, with technical terms in tooltips. Sidebar: one slider per error source (0 to 5 times nominal), a seed with "New random draw", an "Inject a fault" selector with a size slider, and "Reset everything". Main area: the 3D room, the end-to-end offset with pass or fail against 0.95 mm, planned and delivered dose on both films, and the five QA tests. "Run a node survey and diagnose" shows the classifier's answer with its probability, a badge (Right, Right group, Wrong or No answer), the faults it cannot tell apart from that answer, and the top five candidates, beside the assistant panel.

<p align="center">
  <img src="docs/screenshots/dashboard_overview.png" width="860" alt="Dashboard with no fault injected: sidebar sliders for seven error sources, the 3D treatment room, an end-to-end offset of 0.22 mm marked as a pass against 0.95 mm, planned and delivered dose films, and a table in which five of five routine checks pass">
</p>

<p align="center">
  <img src="docs/screenshots/dashboard_diagnosis.png" width="860" alt="Dashboard with an encoder offset of 1 mrad injected on joint 1: the end-to-end offset is 1.57 mm and fails, two of five checks pass, and the classifier names the joint 1 angle sensor with a probability of 100 %, marked Right">
</p>

## Quickstart

Prerequisites: Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone -b SlayHacks https://github.com/AJAKsecretAgent/RadoTester.git
cd RadoTester
uv sync          # install the locked environment
make figures     # regenerate every figure in docs/assets/: about 9 minutes on a 10-core laptop, longer when it is busy
make app         # start the dashboard; the classifier trains once at start-up, about 20 seconds
make test        # more than 2,200 tests: about 3 minutes on an idle 10-core laptop, 5 to 6 when it is busy
make lint        # ruff check and format check
make typecheck   # mypy --strict on src/
```

On Linux without a display, offscreen rendering needs `MUJOCO_GL=egl`, as set in [.github/workflows/ci.yml](.github/workflows/ci.yml).

To turn the assistant on, set the environment variable `ANTHROPIC_API_KEY` before `make app`, or put the key in a file named `token.txt` in the project root. That file is git-ignored; never commit a key.

## How it was validated

| Check | Result | Where |
|---|---|---|
| Zero error gives zero offset | 3 × 10⁻¹³ mm (test bound 10⁻⁶ mm), also with the phantom set up 7 mm and 2 to 3° off its plan | `tests/test_simulation.py::test_zero_error_gives_zero_offset_wherever_the_phantom_is` |
| A rigid shift is recovered | Shifts of up to 2 mm are read back from the films to about 0.02 mm (test bound 0.025 mm); most of the remainder comes from attenuation, because the phantom does not move with the beams | `tests/test_dose.py::test_rigid_shift_of_the_beams_is_recovered`, `tests/test_simulation.py::test_registration_bias_shifts_the_dose_by_the_bias` |
| The total is a vector magnitude | Components of 0.08, −0.07 and −0.16 mm give 0.19 mm, as in a published table [7] | `tests/test_dose.py::test_total_is_the_length_of_the_offset` |
| Small independent errors add in quadrature | 0.217 mm for all sources together, 0.209 mm as the root sum of squares (500 deliveries) | `docs/assets/error_budget.png`; `tests/test_montecarlo_e2e.py::test_small_independent_errors_agree_with_root_sum_square` |
| Seeded runs are identical | Bit-identical results for any number of worker processes; two full `make figures` runs gave byte-identical files on one machine | `tests/test_montecarlo_e2e.py`, `tests/test_coverage.py`, `tests/test_make_figures.py` |
| Each fault is caught by the test designed for it at its largest size | On an otherwise perfect machine: 16 of 17 faults in each of three seeded runs (registration noise has a check of its own, because its detection depends on the noise draw). On machines at the error budget, at the 95 % level: 15 of 17; the exceptions are the shift and the tilt of one camera | `tests/test_faults.py`, `tests/test_coverage.py`, `docs/assets/coverage_matrix.png` |
| Independent review with separate reference code | The reviewers were separate AI agents, not people. One reviewer's own kinematics, imaging, dose and metric code agreed with the package to 2.4 × 10⁻¹¹ mm on the beams and 2 × 10⁻¹³ mm on offset and blur. The review's main finding: the blur metric read a pure shift as up to 0.06 mm of blur. Fixed (the plan now reads 2.77 mm, not 2.82 mm), together with an approximation in the tool error and missing input checks | Commit `efcf19d`; `tests/test_simulation.py::test_blur_does_not_depend_on_where_the_dose_sits_inside_a_pixel`; [docs/frames.md](docs/frames.md) |
| No leakage in the classifier study | No row and no number shared between sets; the fitted model does not change with the test set | `tests/test_diagnose.py` |
| Comparison with published end-to-end results | Simulated mean 0.19 mm against 0.3 to 0.7 mm published [2]: not matched, the model is lower | `docs/assets/e2e_histogram.png` |

The reviewer's reference scripts are not in the repository; the tests they led to are.

## What is in the repository

| Path | Contents |
|---|---|
| `src/radotester/kinematics`, `nodes` | The six-joint arm (forward and inverse kinematics) and the 140-node plan |
| `src/radotester/imaging` | Two pinhole X-ray cameras, triangulation of markers, registration |
| `src/radotester/errors` | Error sources, path calibration and the fault catalogue |
| `src/radotester/dose`, `qa` | Dose model, virtual films, end-to-end metric, the five QA tests, gamma analysis |
| `src/radotester/montecarlo` | Seeded parallel runs, error budget, Sobol sensitivity |
| `src/radotester/coverage`, `diagnose` | Coverage analysis; node survey, classifier and its evaluation |
| `src/radotester/viz`, `assistant.py` | 3D scene and figures; the optional assistant |
| `configs/` | Every assumption as YAML, each value with a comment naming its source |
| `scripts/make_figures.py` | Builds every figure in `docs/assets/` |
| `app/` | The Streamlit dashboard |
| `tests/` | 36 test files, including property-based tests |
| `docs/` | Figures, screenshots, [frames.md](docs/frames.md) (conventions and limits of the model), [model_card.md](docs/model_card.md) |

## Limitations

- **The error sizes are assumptions, not measurements.** The budget, the fault ranges, the 0.1 mm survey noise, the thermal expansion coefficient and the 95 % detection level are this project's choices, anchored to published tolerances and component figures where such exist, and marked `TODO(verify)` in `configs/`.
- **The dose model is geometric:** cone beams weakened by distance and by one exponential in depth, with no scatter, build-up, tissue heterogeneity or dose error. Delivery QA sees geometric errors only.
- **The arm is a generic manipulator**, not any vendor's, and the imaging geometry is illustrative. Conclusions about a specific system are not supported.
- **No respiratory motion:** only a static target is modelled.
- **The end-to-end metric differs from the published film method.** The offset is measured from the planned dose's own centre (about 0.96 mm anterior of the target centre here, because all beams come from above and are attenuated), weighted by the dose above the 70 % level. The published method thresholds the film and measures from the target's geometric centre.
- **Tool faults are specific to this plan**, which fixes each beam axis but not the roll of the tool about it; the roll decides how much of a tool offset appears as shift and how much as blur.
- **The arm error under image guidance is taken at the planned posture**, valid for millimetre offsets and rotations of a few degrees ([docs/frames.md](docs/frames.md)). A dose displaced by more than about 20 mm cannot be read.
- **Coverage is per test and per fault:** one fault at a time, and the chance that at least one of the five tests fails was not computed.
- **The classifier knows only its simulator.** Training and test data come from the same simulator, so its accuracy says nothing about real machines. It names one of its 18 classes even for a fault it has never seen, was never shown two faults at once, and is tied to one plan and one room.
- **The assistant was tested with a scripted stand-in for the service;** the effect of its instructions on real answers was not evaluated.
- **Machine faults are one part of the risk.** Task Group 100 states that many errors in radiation oncology are failures of workflow and process, not of devices and software [4].
- **The blind-spot findings are hypotheses.** Checking them needs real QA records: per-node pointing measurements, daily and end-to-end results over time, and service events with known causes.

## Disclaimer

RadoTester is not a medical device and is not for clinical use. It must not be used to decide whether a real machine may treat, to plan or check a treatment, or in place of any QA test. It contains no patient data and has not been validated on any real machine.

## References

1. Wang L, Descovich M, Wilcox EE, Yang J, Cohen AB, Fuerweger C, Prabhu A, Garrett JA, Taylor DD Jr, Noll M, Dieterich S. AAPM task group report 135.B: Quality assurance for robotic radiosurgery. Med Phys. 2025;52(1):45-76. [doi:10.1002/mp.17478](https://doi.org/10.1002/mp.17478)
2. Dieterich S, Cavedon C, Chuang CF, et al. Report of AAPM TG 135: quality assurance for robotic radiosurgery. Med Phys. 2011;38(6):2914-36. [doi:10.1118/1.3579139](https://doi.org/10.1118/1.3579139)
3. Solberg TD, Balter JM, Benedict SH, et al. Quality and safety considerations in stereotactic radiosurgery and stereotactic body radiation therapy: Executive summary. Pract Radiat Oncol. 2012;2(1):2-9. [doi:10.1016/j.prro.2011.06.014](https://doi.org/10.1016/j.prro.2011.06.014)
4. Huq MS, Fraass BA, Dunscombe PB, et al. The report of Task Group 100 of the AAPM: Application of risk analysis methods to radiation therapy quality management. Med Phys. 2016;43(7):4209-4262. [doi:10.1118/1.4947547](https://doi.org/10.1118/1.4947547)
5. Kerns JR. Pylinac: Image analysis for routine quality assurance in radiotherapy. J Open Source Softw. 2023;8(92):6001. [doi:10.21105/joss.06001](https://doi.org/10.21105/joss.06001)
6. Wieser HP, Cisternas E, Wahl N, et al. Development of the open-source dose calculation and optimization toolkit matRad. Med Phys. 2017;44(6):2556-2568. [doi:10.1002/mp.12251](https://doi.org/10.1002/mp.12251) †
7. Antypas C, Pantelis E. Performance evaluation of a CyberKnife G4 image-guided robotic stereotactic radiosurgery system. Phys Med Biol. 2008;53(17):4697-4718. [doi:10.1088/0031-9155/53/17/016](https://doi.org/10.1088/0031-9155/53/17/016)
8. Pantelis E, Petrokokkinos L, Antypas C. Image guidance quality assurance of a G4 CyberKnife robotic stereotactic radiosurgery system. JINST. 2009;4:P05009. [doi:10.1088/1748-0221/4/05/P05009](https://doi.org/10.1088/1748-0221/4/05/P05009)
9. Pantelis E, Moutsatsos A, Antypas C, Zoros E, Pantelakos P, Lekas L, Romanelli P, Zourari K, Hourdakis CJ. On the total system error of a robotic radiosurgery system: phantom measurements, clinical evaluation and long-term analysis. Phys Med Biol. 2018;63(16):165015. [doi:10.1088/1361-6560/aad516](https://doi.org/10.1088/1361-6560/aad516) †
10. van Herk M. Margins and margin recipes. AAPM Summer School 2011 (lecture slides). <https://www.aapm.org/meetings/2011ss/documents/vanherk_aapmsummerschool2011.pdf>
11. Marshall J, Poon J, Bergman A, Karan T, Deyell MW, Schellenberg D, Thompson RB, Thomas S. Margins to account for cardiac and respiratory motion in cardiac radioablation. Med Phys. 2025;52(10):e70041. [doi:10.1002/mp.70041](https://doi.org/10.1002/mp.70041)
12. van Herk M, Remeijer P, Rasch C, Lebesque JV. The probability of correct target dosage: dose-population histograms for deriving treatment margins in radiotherapy. Int J Radiat Oncol Biol Phys. 2000;47(4):1121-1135. [doi:10.1016/s0360-3016(00)00518-6](https://doi.org/10.1016/s0360-3016%2800%2900518-6) †
13. Low DA, Harms WB, Mutic S, Purdy JA. A technique for the quantitative evaluation of dose distributions. Med Phys. 1998;25(5):656-661. [doi:10.1118/1.598248](https://doi.org/10.1118/1.598248) †
14. Yang B, Wong WKR, et al. A novel method for monitoring the constancy of beam path accuracy in CyberKnife. J Appl Clin Med Phys. 2019;20(5):109-119. [doi:10.1002/acm2.12585](https://doi.org/10.1002/acm2.12585)
15. Potter NJ, Mund K, Andreozzi JM, Li JG, Liu C, Yan G. Error detection and classification in patient-specific IMRT QA with dual neural networks. Med Phys. 2020;47(10):4711-4720. [doi:10.1002/mp.14416](https://doi.org/10.1002/mp.14416) †
16. Wolfs CJA, Canters RAM, Verhaegen F. Identification of treatment error types for lung cancer patients using convolutional neural networks and EPID dosimetry. Radiother Oncol. 2020;153:243-249. [doi:10.1016/j.radonc.2020.09.048](https://doi.org/10.1016/j.radonc.2020.09.048) †
17. Hadjiiski L, Cha K, Chan HP, Drukker K, Morra L, Näppi JJ, Sahiner B, Yoshida H, et al. AAPM task group report 273: Recommendations on best practices for AI and machine learning for computer-aided diagnosis in medical imaging. Med Phys. 2023;50(2):e1-e24. [doi:10.1002/mp.16188](https://doi.org/10.1002/mp.16188) †
18. Hurkmans C, Bibault JE, Brock KK, et al. A joint ESTRO and AAPM guideline for development, clinical validation and reporting of artificial intelligence models in radiation therapy. Radiother Oncol. 2024;197:110345. [doi:10.1016/j.radonc.2024.110345](https://doi.org/10.1016/j.radonc.2024.110345) †

† Checked against the abstract only. Reference 5 was checked against the library's documentation; reference 17 concerns computer-aided diagnosis in medical imaging, not machine QA. Product names appear only inside the titles of publications; the simulated machine is generic.

## How this was built

The code was written with AI coding assistance (Claude Code) under the owner's direction, and reviewed with independent adversarial checks: separate AI reviewer agents re-derived the geometry and the dose with their own reference code, and their findings were applied before the results above were produced.

Licence: MIT, see [LICENSE](LICENSE).
