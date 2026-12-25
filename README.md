# RadoTester

<p align="center">
  <img src="docs/assets/hero.png" width="820" alt="3D render of the simulated treatment room: a six-joint robot arm holding a linear accelerator over a couch, a ball-shaped test object on the couch, two X-ray sources above with their detectors on the floor, and 140 beams converging on the target from dots that mark the beam positions">
</p>

RadoTester is an open-source Python simulator that puts faults into a virtual robotic radiosurgery machine, runs the routine quality assurance (QA) tests on it, and measures which faults the tests catch, which they miss, and whether a machine-learning model can name the fault from a simulated survey of every beam position.

**Research simulation, not clinical software.** Every result below is a statement about this model, not about any real machine or patient; figures taken from publications are cited as such.

## Try it without installing

The explorer is a static web page with five views. It adds no result of its own: it reads data that one deterministic command, `make explorer-data`, exports from the configs and a seed, and the language-model explanations it shows are recordings.

<p align="center">
  <img src="docs/explorer/screens/explorer_break.png" width="860" alt="The explorer's first view, Break the machine, in the dark theme, with the joint 1 angle sensor reading wrong by 1 mrad. One row of controls: the list Broken part, the slider Size and five Try links. Under it the verdict line: a Fail badge, 1.57 mm off plan (limit 0.95 mm), 3 of 5 tests catch it, Classifier names the right fault. Below, a large animated schematic of the machine: a six-joint arm carrying the radiation source, the couch with the target and two X-ray cameras, the joint 1 sensor ringed, the planned beam dashed and the delivered beam solid with its miss drawn 50 times larger, the buttons Inspect dose views and Metrics and paper details, an inset of the target seen along each beam, and along the bottom the five routine tests, three of them marked Fail">
</p>

| View | What it shows |
|---|---|
| Break the machine | Pick one of the 17 faults from the list "Broken part" and drag the slider "Size" through its ten steps, or pick "Nothing broken", or follow one of the five "Try" links to a prepared machine: "A caught fault", "Only the yearly test", "A look-alike pair", "No classifier answer" and "Blur without a shift". A verdict line then states the result: a Pass or Fail badge, how far off plan the dose lands against its limit, how many of the five tests catch the fault, and whether the classifier names it. Below it an animated schematic of the machine (a generic six-joint arm, couch and target, two X-ray cameras) sweeps the radiation source through the 140 real planned beam positions, with the planned beam dashed and the delivered beam solid, its surveyed miss drawn 50 times larger; the broken part is ringed and the five tests along the bottom show pass or fail. The arm's pose and the visiting order are illustrative. "Inspect dose views" opens the delivered dose on two films with the planned outline dashed and, in a magnified circle, the 0.95 mm limit drawn to scale. "Metrics & paper details" opens a side panel, closed by default: the five routine tests with reading, limit and pass or fail and, under "What each test does", how often each fails over many simulated machines; the classifier's answer, marked "Right", "Right pair", "Wrong" or "No answer", and its three most probable candidates; the survey of the 140 beam positions that the classifier reads; for the six prepared machines (the five links and "Nothing broken"), an explanation recorded from the language-model assistant; and the links to the other four views. Every case is one example machine (seed 0) with one fault at one size |
| What the tests catch | The fault-by-test coverage matrix, which says how often a test catches a fault over many simulated machines. The last column gives the days until a fault is caught. Selecting a cell gives its detection curve with intervals and the 95 % level |
| The classifier | Accuracy on held-out simulated surveys with intervals, the baselines, the confusion matrix, the three look-alike pairs that it confuses, accuracy against the number of beam positions, calibration, and what declining to answer costs on fault-free machines |
| Error budget | What each error source contributes, the end-to-end result of a machine in working order against the tolerance and against published measurements, and a shift (a systematic error) against jitter (a random one) |
| Trust and limits | How the results were checked, what they cannot tell, how the project uses AI, and where to read more |

Where a hosted copy has been shared, its address is on the next line.

<!-- EXPLORER_LINK -->

To open it locally, run `make explorer` and open http://127.0.0.1:8765/ ([Quickstart](#quickstart)). Without uv, any static file server pointed at `docs/explorer/` works.

## What it is and what it asks

<p align="center">
  <img src="docs/assets/nodes.gif" width="720" alt="Animation: the robot arm carries the linear accelerator from one beam position to the next, and the beam that is being fired is drawn in red towards the target">
</p>

*The arm stepping through its beam positions (nodes), drawn from the same kinematic parameters as the calculations.*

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
    G --> I[Dashboard and explorer with optional assistant]
    H --> I
```

We found no open-source simulator that combines robot kinematics, stereo X-ray locating, dose and the routine QA tests, and no published fault classifier for the machine QA of robotic radiosurgery: absence of evidence, not proof. One open-source library is documented as analysing QA images and data [5]; another computes and optimises dose [6].

## The error budget

An error budget lists what can push a beam off target on a machine in working order, with a size for each. The 2011 report gives component tolerances but no quantitative budget [2], so this one is the project's own. Each size is an assumption, set so that its component in the simulator matches a published measurement or sits inside a published tolerance. Arm pointing after calibration matches 0.1 ± 0.04 mm [7]. X-ray locating matches 0.2 mm and 0.2° [8]. The offset between alignment laser and beam, about 0.2 mm root mean square (RMS), sits well inside the recommended 0.5 mm at 80 cm [1]; how far inside is this project's choice. Nothing was tuned to an end-to-end result.

<p align="center">
  <img src="docs/assets/error_budget.png" width="900" alt="Three bar charts over seven error sources. Left: end-to-end offset with each source alone, from 0.007 mm for detector noise to 0.118 mm for tool offset and tilt, with lines at 0.217 mm for all sources together and 0.209 mm for their root sum of squares. Middle and right: Sobol sensitivity indices of the offset and of the blur, with 95 % intervals">
</p>

**Left:** the root-mean-square end-to-end offset of 500 simulated deliveries with one source active at a time; all together give 0.217 mm, against 0.209 mm as the root sum of squares. **Middle and right:** Sobol indices, the share of the spread of a result that each source explains. Counted with its interactions (hatched bars), the tool error (offset and tilt of the linac on its mount) has the largest share of the offset (about 0.5) and of the blur of the dose edge (about 0.85).

<p align="center">
  <img src="docs/assets/e2e_histogram.png" width="900" alt="Histogram of the simulated end-to-end offset of 4000 deliveries at the nominal error budget: mean 0.19 mm, 95th percentile 0.36 mm, and no delivery above the 0.95 mm tolerance">
</p>

Over 4000 simulated deliveries the offset has a mean of 0.19 mm and a 95th percentile of 0.36 mm; none exceeds the 0.95 mm tolerance. **This is lower than published measurements:** 0.3 to 0.7 mm for a well-calibrated system [2]; 0.29 ± 0.10 to 0.53 ± 0.16 mm in one commissioning study [7]; 0.40 ± 0.18 to 0.55 ± 0.20 mm in more than 200 film tests on one system [9]. The likely reason, which was not tested, is that the model leaves out contributors of a real test: film and phantom set-up, CT and planning resolution, dose calculation, mechanical play, and more.

## Systematic against random error

<p align="center">
  <img src="docs/assets/systematic_vs_random.png" width="900" alt="Three dose maps and one dose profile. Plan: centroid shift 0.00 mm, edge width 2.77 mm. Systematic 2 mm error on every beam: shift 2.02 mm, width 2.79 mm. Random 2 mm error per beam: shift 0.09 mm, width 3.11 mm">
</p>

A 2 mm error in the estimated target position is applied in two ways to an otherwise perfect machine. Systematic (the same for every beam): the dose centre moves 2.02 mm and the edge stays sharp, with 2.79 mm between the 80 % and 50 % dose levels against 2.77 mm in the plan. Random (a new draw for every beam, 2 mm root mean square): the centre moves 0.09 mm and the edge widens to 3.11 mm.

**A systematic error moves the dose; a random error blurs it.** This is the rule taught for treatment margins (lecture slides [10], restated in a 2025 paper [11]), and the margin recipe treats the two separately: 2.5 times the standard deviation of the systematic errors plus a random-error term [12]. In this model the end-to-end test, which reads the position of the dose centre, does not see such a random error.

## What the QA tests catch, and what slips through

Five tests are modelled, with the tolerances and schedules of the 2025 addendum to the task group report [1]; the day counts are this project's conversion.

| Test | What the model measures | Interval | Tolerance |
|---|---|---|---|
| Daily ball-target check | Miss of two beams aimed at a ball | 1 day | < 0.95 mm from baseline (the 2011 report: < 1 mm [2]) |
| Static end-to-end test | Offset of the dose centre on two films | 30 days | < 0.95 mm |
| Laser-to-radiation coincidence | Distance between alignment laser and beam at 80 cm | 91 days | < 0.5 mm preferred, < 1.0 mm acceptable |
| Path verification | Miss of the laser at every node, without imaging (the real test needs a service engineer [1]) | 365 days | each node < 0.5 mm; RMS < 0.3 mm preferred, < 0.5 mm acceptable. The model fails the test when a node misses by 0.5 mm or more or the RMS reaches 0.5 mm. The per-node limit belongs to the preferred tier of the addendum and its acceptable tier is the RMS alone [1], so this pass rule is the stricter one and this project's choice |
| Delivery QA | Gamma analysis of delivered against planned films: a point-by-point comparison that allows a set dose difference and a set distance; a point fails where its gamma value exceeds 1 [13] | 30 days | 2 %/2 mm, > 90 % of points pass |

Each of the 17 faults is put, at ten sizes, on simulated machines drawn from the error budget. All five tests run together on 100 machines (paired trials); the three film-free tests (ball-target check, laser coincidence, path verification) run on 400 more, so they have 500 trials and the two film tests 100. A test detects a fault at a size when it fails in at least 95 % of its trials. An asterisk marks an entry that these trials do not decide, because the 95 % interval of the share contains 95 %. Without a fault no test failed: 0 of 500 runs for each film-free test (false-alarm rate below 0.8 %) and 0 of 100 for each film test (below 3.7 %).

<p align="center">
  <img src="docs/assets/coverage_matrix.png" width="860" alt="Coverage matrix of 17 faults against the five QA tests. Each cell gives the smallest fault size that the test fails in at least 95 % of its trials (500 for the three film-free tests, 100 for the two film tests), or, hatched, the largest share of trials it fails where it stays below 95 % over the whole range; an asterisk marks entries that this number of trials does not decide. A last column gives the days to detection at the largest size: 1 for most faults, 30 for the encoder offset of joint 3, 365 for thermal growth of the links, and below 95 % for the shift and the tilt of one imager. Rows are coloured by error source; stale path calibration is drawn with the joint encoder offsets, with which the fault catalogue groups it. Notes under the matrix give the trial counts, the false-alarm bounds and the pass rule of path verification">
</p>

| Finding of this model | Numbers of the shipped run, the one that the figures show (seed 0) |
|---|---|
| The shift and the tilt of one camera are the only faults for which no test reaches 95 % at the largest size | The daily check catches a 3 mm shift of one camera in about nine of ten occurrences (457 of 500 trials; 88.9 % [88.1 to 89.7] of 6000 trials in an independent check). The rest lie close to the camera's own line of sight and hardly move the dose: 0.57 mm on average and 0.86 mm at most in the 11 of 100 paired trials that pass all five tests. A tilt of one camera by 2 mrad (milliradians, thousandths of a radian) fails the daily check in 94.4 % of 500 trials (undecided) |
| Thermal growth of the links is caught only by the annual path verification | From 21 to 24 K (95.6 % of 500 trials at 21 K, undecided; 100 % at 24 K), and only under the per-node limit: scored by the RMS alone, the test fails in 11 of 500 trials at 21 K |
| A stale path calibration (one that no longer matches the arm) is caught by path verification from 0.2 of its full size | The daily check reaches 95 % only at the full size (95.8 % of 500 trials, undecided), and the end-to-end test fails in 94 of 100 trials at most (undecided). Both figures draw this fault with the joint encoder offsets, with which the fault catalogue groups it |
| Random noise in the estimated target position (registration noise) blurs the dose and passes both film tests at every size tried | At 1.4 mm it widens the dose edge by 0.47 mm and shifts the centre by 0.30 mm. The daily check fails in 92.2 % of 500 trials at 1.6 mm, 94.6 % at 1.8 mm and 96.2 % at 2.0 mm, so whether it reaches the 95 % level within the range is not decided |
| Delivery QA at 2 %/2 mm reaches the detection level in one cell | Encoder offset of joint 1 (the joint sits at an angle that differs from the one it reports) at 2 mrad (99 of 100 trials, undecided) |
| The laser test fails only for the two tool faults (the linac shifted or tilted on its mount) | The end-to-end test catches these in 67 and 47 of 100 trials at the largest size |
| An entry read from 100 trials is known less well than one read from 500 | With 100 trials the 95 % interval of a share of 95 % runs from 89 to 98 %, with 500 trials from 93 to 97 %. Where a curve is flat, a cell read from 100 trials can move by two steps or more |
| An average over all occurrences overstates what goes unnoticed | A tilt of both cameras at 1.2 mrad loses 5.20 points of target coverage (the share of the target volume at or above its planned dose level) on average over all 100 paired trials, but 0.15 points on average and 0.46 at most in the 10 trials that pass all five tests |

<p align="center">
  <img src="docs/assets/undetected_faults.png" width="900" alt="Three panels for each of the 17 faults, taken at the largest size at which no single test fails in 95 % of its trials. Left: how many of 100 paired trials pass all five tests, from 4 for registration noise at 1.8 mm to 92 for an encoder offset of joint 1 at 0.2 mrad; hatched bars mark the shift and the tilt of one imager, taken at the end of their range. Middle: the dose shift in those trials, mean and largest, none above the dashed 0.95 mm tolerance. Right: their loss of target coverage, mean and largest, with the mean of all 100 trials printed in grey. In this run every mean coverage loss of the passing trials is under one percentage point; the largest is 0.48 points, for registration noise at 1.8 mm, from 4 trials. Rows are coloured by error source; stale path calibration is drawn with the joint encoder offsets">
</p>

The second figure takes each fault at the largest size at which no single test reaches 95 % and draws only the occurrences that pass all five tests. Their dose shift stays below 0.95 mm by construction, because the end-to-end test measures it on the same delivery. Their loss of target coverage is under one percentage point on average and a few points at most in a single occurrence (shipped run: 0.48 points on average and 1.10 at most; an independent check with 300 trials: 0.8 and 3.0). These are sample values from few trials, not bounds. A caught occurrence still goes unnoticed until its test is next run.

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
| Fault or the other member of a pair this network confuses with it | 95.9 % | 95.4 to 96.3 |
| Right fault among the top two | 97.4 % | 97.1 to 97.7 |
| Same network without the camera-agreement numbers | 79.8 % | 79.0 to 80.6 |
| Baseline: logistic regression on the numbers and their absolute values | 71.5 % | 70.6 to 72.4 |
| Linear logistic regression (blind to faults of either sign; an explanation, not a yardstick) | 13.8 % | 13.1 to 14.5 |
| Chance, 18 equal classes | 5.6 % | 5.1 to 6.0 |
| With abstention: surveys answered | 89.6 % | 88.9 to 90.2 |
| With abstention: right pair among the answers | 98.9 % | 98.7 to 99.1 |
| With abstention: fault-free surveys left unanswered | 37.4 % | 33.3 to 41.7 |
| "No fault" answers that are right | 80.9 % | 77.4 to 83.9 |
| Exact fault named, faults at 20 to 40 % of largest size | 76.8 % | 75.0 to 78.6 |
| With 8 evenly spread nodes instead of all 140: exact fault named | 83.4 % | 82.6 to 84.1 |
| The dashboard's smaller model: exact fault named | 81.7 % | 80.9 to 82.5 |
| The dashboard's smaller model: fault-free surveys left unanswered | 64.6 % | 60.3 to 68.7 |

**The baseline.** The network adds 11.8 points over a simple model, the logistic regression on the numbers and their absolute values. The purely linear one fails because most faults occur with either sign and change the spread of a survey, not its mean. No stronger baseline was run.

**What it confuses, and why.** Encoder offsets, thermal growth, a changed link length and a stale calibration are named in 96 to 100 % of cases. Three pairs of faults are confused, found by a fixed rule on the network's own validation errors. The 95.9 % counts a confusion within a pair as right: accuracy up to the pairs this network confuses, not up to what is physically indistinguishable. Two pairs are equivalent in kind in this survey, by a geometric argument given in the model card. The pair of one-camera faults is a limit of this network, not of the survey: boosted trees, another kind of classifier, separate it better from the pattern of the four camera-agreement numbers (the gap pattern). With that pair's confusions counted as errors, the 95.9 % becomes 91.7 %.

| The three pairs | In this survey | Right member named among the 1,000 test surveys of the pair (a coin gives 50 %) | Why |
|---|---|---|---|
| Tool offset, tool tilt | Equivalent in kind | Network 56.6 %; one threshold on the size of the survey 59.2 %; boosted trees on the gap pattern 47.6 % | The survey sees each beam at one distance. A tilt about the source and a sideways offset of the source move that point alike; separating them needs a second distance. |
| Shift of both cameras, registration bias | Equivalent in kind | Network 63.4 %; size threshold 68.7 %; boosted trees on the gap pattern 51.0 % | Each displaces the estimated target by one constant vector and leaves the two cameras in agreement. |
| Shift of one camera, tilt of one camera | Not a limit of the survey | Network 59.7 % [56.6 to 62.7]; size threshold 58.9 %; boosted trees on the gap pattern 76.0 % [73.3 to 78.5] | Both move the line of sight sideways at the target, but they open the gaps between the two cameras' lines of sight in different patterns over the four markers, which this network does not use. |

**Abstention.** The classifier answers only when the probability of its best answer, together with the other member of its pair, reaches a threshold, set on validation data for a target fixed in advance: 99 % right among the answers. It lands just under that target and leaves 37.4 % of fault-free surveys unanswered; the dashboard's smaller model leaves 64.6 % of them unanswered. Stated probabilities between 0.5 and 0.9 are 5.5 to 13.4 points too high.

<p align="center">
  <img src="docs/assets/diagnosis_nodes.png" width="900" alt="Two line charts. Left: exact accuracy against the number of nodes measured, rising from about 48 % with one evenly chosen node to about 83 % with four and flat from eight on, where nodes spread evenly, ranked by the model or drawn at random give the same accuracy within one point. Right: accuracy against fault size, for the exact fault and for its group">
</p>

**How many nodes are needed.** Accuracy saturates at about 8 nodes, and choosing them with the model is no better than spreading them evenly: a negative result.

The numbers are from a repetition of the study with the protocol frozen ([How it was validated](#how-it-was-validated)). The closest earlier classifiers that we know of were trained on simulated patient-specific QA data for conventional delivery [15, 16]. The full record is in the [model card](docs/model_card.md).

### The plain-language assistant (optional)

The dashboard can ask a language model to explain the page in everyday words. Each question sends one request to the Anthropic API through the official Python SDK (the service's client library), which repeats it up to twice after a temporary failure.

| What | Detail |
|---|---|
| Sent with each question | The assistant's fixed instructions; the results on the page as one JSON document (simulated numbers, pass or fail flags, labels, tolerances, the slider settings, the injected fault, the seed, and the classifier's diagnosis when one has been run); the question, as typed; the earlier questions and answers of the same conversation; the SDK's own headers (its version, the Python version, the operating system family and the processor architecture) |
| Not sent | No file path, user name or host name. The simulator holds no patient data |
| What the instructions tell the model | To treat the results as data, to use no other numbers, to give no clinical or treatment advice, never to say whether a real machine is safe to use, not to override the classifier's answer, and never to say that the classifier reads the test results: it reads the node survey |
| How the service is called | Model `claude-opus-5-5`, streamed, at most 8000 tokens per answer (tokens are the units in which the service counts text). A request that this model declines is passed by the service to its recommended substitute model |
| Requests made to the real service so far | 13, all on 25 December 2026 through the project's own code: one test request on a hand-written results document (1,743 characters in about 12 s, read as accurate and in plain language), then two rounds of six recorded explanations for the explorer. The first round was discarded ([Responsible use of AI](#responsible-use-of-ai)). The explorer shows the second round, recorded with `claude-opus-5-5` at the 8000-token limit; none of its six answers was cut short, declined or taken over by a substitute model |

The output is captioned as generated, possibly wrong and not clinical advice. A failed request ends as one plain sentence in the panel.

The automated tests use a scripted stand-in for the service. The 13 requests made to the real service show that the assistant works. They are not an evaluation: how well the instructions hold over many real answers was not measured.

### Responsible use of AI

- **Simulated data only.** There are no patient data and no real-machine data anywhere in the project.
- **Held-out evaluation and abstention.** Accuracies are measured on data that no fit and no decision had seen, with 95 % intervals and a simple baseline. Below its threshold the classifier gives no answer.
- **A labelled assistant, no stored secrets.** The assistant's text is marked as generated, and the code puts the API key in no prompt, on no page and in no file.
- **Recorded answers, redone once.** In the first round of explorer recordings, most of the six answers said that the classifier reads the test results. It reads the node survey. The project's own instructions to the assistant had described the classifier as matching a fault to the test results. That wording was corrected, a sentence saying what the classifier reads and a sentence on confused pairs were added, the first round was discarded, and all six were recorded again. A reviewer (an AI agent, not a person) then compared every number and statement of the six answers with the documents the model was given. The numbers agree; four answers contain a statement that is wrong or goes beyond its document, five statements in all. The recordings are left as recorded, and the page shows a reviewer's note under each answer.
- **No claim beyond the simulator.** An AAPM task group report on computer-aided diagnosis in medical imaging states that most published machine-learning models for clinical decision support are not ready for clinical deployment [17], and a joint ESTRO and AAPM guideline covers the development, clinical validation and reporting of AI models in radiation therapy [18]. This classifier has had no such validation.

## The dashboard

`make app` opens a Streamlit page written for a reader who is not a physicist, with technical terms in tooltips. It is served to this computer only (`localhost`): the page has no login, and with a key present anyone who can open it can ask the assistant on the owner's key. Streamlit's usage statistics are switched off.

| Part of the page | What it holds |
|---|---|
| Sidebar | One slider per error source (0 to 5 times nominal), a seed with "New random draw", an "Inject a fault" selector with a size slider, and "Reset everything" |
| Main area | The 3D room, the end-to-end offset with pass or fail against 0.95 mm, planned and delivered dose on both films, and the five QA tests |
| "Run a node survey and diagnose" | The classifier's answer with its probability, a badge (Right, Right group, Wrong or No answer), the fault the classifier often confuses with that answer, and the top five candidates. A note under an answer in a pair says whether the pair is a limit of the survey or a weakness of the classifier |
| Assistant panel | "Explain these results" and follow-up questions. Without an API key it is off |

The page's classifier is the smaller model, as a caption there says. With the default settings and no fault it declines to answer (90.6 %, below the 91.3 % it needs).

<p align="center">
  <img src="docs/screenshots/dashboard_overview.png" width="860" alt="Dashboard with no fault injected: sidebar sliders for seven error sources, the 3D treatment room, an end-to-end offset of 0.22 mm marked as a pass against 0.95 mm, planned and delivered dose films, a table in which five of five routine checks pass, and the diagnosis panel before a survey with the caption on the smaller model">
</p>

<p align="center">
  <img src="docs/screenshots/dashboard_diagnosis.png" width="860" alt="Dashboard with an encoder offset of 1 mrad injected on joint 1: the end-to-end offset is 1.57 mm and fails, two of five checks pass, and the classifier names the joint 1 angle sensor with a probability of 100 %, marked Right">
</p>

## Quickstart

Prerequisites: Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone -b SlayHacks https://github.com/AJAKsecretAgent/RadoTester.git
cd RadoTester
uv sync             # install the locked environment
make explorer       # serve the explorer page in docs/explorer/ to this computer only, at http://127.0.0.1:8765/
make app            # start the dashboard; its classifier trains once at start-up, about 20 seconds on a quiet machine
make figures        # regenerate every figure in docs/assets/: about 9 minutes on an idle 10-core laptop
make explorer-data  # recompute the explorer's data from the configs and a seed (recorded assistant answers are kept)
make test           # 2,393 tests: just under 4 minutes on an idle 10-core laptop
make lint           # ruff check and format check
make typecheck      # mypy --strict on src/
```

On Linux without a display, offscreen rendering needs `MUJOCO_GL=egl`, as set in [.github/workflows/ci.yml](.github/workflows/ci.yml). The automated checks in that file run on pushes to `main` and `SlayHacks` and on pull requests, with a 90-minute limit. A push on 25 December probably started them once on GitHub; their result is not known to us, so Linux counts as untested. Local runs used Python 3.12. In a fresh clone on Python 3.11, where the lock file selects older NumPy and SciPy releases, the style check, the strict type check and all 2,393 tests also pass; the figures were not regenerated there. Worker processes are started afresh (the `spawn` method) on every platform.

To turn the assistant on, set the environment variable `ANTHROPIC_API_KEY` before `make app`, or put the key on the first line of a git-ignored file named `token.txt` in the project root. Never commit a key.

## How it was validated

| Check | Result | Where |
|---|---|---|
| Zero error gives zero offset | 3 × 10⁻¹³ mm (test bound 10⁻⁶ mm), also with the phantom set up 7 mm and 2 to 3° off its plan | `tests/test_simulation.py::test_zero_error_gives_zero_offset_wherever_the_phantom_is` |
| A rigid shift is recovered | Shifts of up to 2 mm are read back from the films to about 0.02 mm (test bound 0.025 mm); most of the remainder comes from attenuation, because the phantom does not move with the beams | `tests/test_dose.py::test_rigid_shift_of_the_beams_is_recovered`, `tests/test_simulation.py::test_registration_bias_shifts_the_dose_by_the_bias` |
| The total is a vector magnitude | Components of 0.08, −0.07 and −0.16 mm give 0.19 mm, as in a published table [7] | `tests/test_dose.py::test_total_is_the_length_of_the_offset` |
| Small independent errors add in quadrature | 0.217 mm for all sources together, 0.209 mm as the root sum of squares (500 deliveries) | `docs/assets/error_budget.png`; `tests/test_montecarlo_e2e.py::test_small_independent_errors_agree_with_root_sum_square` |
| Seeded runs are identical | Bit-identical results for any number of worker processes. Before the audits a fresh clone regenerated all 11 figures byte for byte on one machine (macOS, Python 3.12); after the audits and the last edits, two builds of all 11 figures on that machine on 25 December 2026 were byte-identical. The figures were not regenerated on another platform or on Python 3.11 | `tests/test_montecarlo_e2e.py`, `tests/test_coverage.py`, `tests/test_make_figures.py` |
| Each fault is caught by the test designed for it at its largest size | On an otherwise perfect machine: 16 of 17 faults in each of the three seeded runs that the test states (registration noise has a check of its own, because its detection depends on the noise draw; faults with a drawn direction can pass in other draws). On machines at the error budget, at the 95 % level: 15 of 17; the exceptions are the shift and the tilt of one camera. Registration noise is among the 15 on an entry that the shipped run leaves undecided (481 of 500 trials at 2 mm; 6000 independent trials gave 96.4 %) | `tests/test_faults.py`, `tests/test_coverage.py`, `docs/assets/coverage_matrix.png` |
| Independent review with separate reference code | The reviewers were separate AI agents, not people. One reviewer's own kinematics, imaging, dose and metric code agreed with the package to 2.4 × 10⁻¹¹ mm on the beams and 2 × 10⁻¹³ mm on offset and blur. The review's main finding: the blur metric read a pure shift as up to 0.06 mm of blur. Fixed (the plan now reads 2.77 mm, not 2.82 mm), together with an approximation in the tool error and missing input checks | Commit `efcf19d`; `tests/test_simulation.py::test_blur_does_not_depend_on_where_the_dose_sits_inside_a_pixel`; [docs/frames.md](docs/frames.md) |
| Three independent audits after the first complete version: classifier, coverage, key handling and security | The auditors were AI reviewer agents, not people, and no medical physicist has reviewed the work. They overturned five things. (1) The ranking of unnoticed harm: its figure averaged over occurrences that a test catches, and now draws only those that pass all five tests. (2) Two coverage results that sat on the 95 % detection threshold and did not hold with other seeds: registration noise "caught from 1.6 mm", and the size at which the tilt of both cameras counted as unnoticed. The film-free tests now have 500 trials and undecided entries are marked. (3) The claim that all three confused pairs are indistinguishable: two are equivalent in kind, the third is a limit of the network. (4) A strawman baseline: the only comparison was a linear model, which cannot work on this problem. (5) A dashboard that listened on every network interface. Each fix was checked by a second independent agent | [docs/model_card.md](docs/model_card.md), `configs/coverage.yaml`, `.streamlit/config.toml`, the two coverage figures |
| Independent check of the coverage run with other seeds | 6000 trials of the three film-free tests and 300 paired trials. No test failed without a fault (0 of 6000 for each film-free test, 0 of 300 for all five), and in the 6000 trials no entry that the shipped run reports as decided came out on the other side of 95 % | Not in the repository |
| No leakage in the classifier study | No row and no number shared between sets; the fitted model does not change with the test set. The classifier audit recomputed the numbers of the study with its own code, found them reproduced and found no leakage | `tests/test_diagnose.py`, [docs/model_card.md](docs/model_card.md) |
| Replication of the classifier study | After the rule that forms the pairs had been revised with a test confusion matrix in view, the protocol was frozen and the study repeated on a new seed, with the abstention target raised from 95 % to 99 % before any new result existed. The headline numbers moved by 0.9 points or less. A first run on the new seed was discarded because the configuration still named another candidate network; its test results (83.5 % exact, 95.9 % for the pairs) had been seen. The baseline with absolute values, the pair checks and the evaluation of the dashboard's model were added after the audit, when the test set had been seen; they take part in no choice | [docs/model_card.md](docs/model_card.md) |
| Comparison with published end-to-end results | Simulated mean 0.19 mm against 0.3 to 0.7 mm published [2]: not matched, the model is lower | `docs/assets/e2e_histogram.png` |

The scripts of the reviewers, the auditors and the independent checks are not in the repository; the tests and corrections they led to are.

## What is in the repository

| Path | Contents |
|---|---|
| `src/radotester/kinematics`, `nodes` | The six-joint arm (forward and inverse kinematics) and the 140-node plan |
| `src/radotester/imaging` | Two pinhole X-ray cameras, triangulation of markers, registration |
| `src/radotester/errors` | Error sources, path calibration and the fault catalogue |
| `src/radotester/dose`, `qa` | Dose model, virtual films, end-to-end metric, the five QA tests, gamma analysis |
| `src/radotester/montecarlo` | Seeded parallel runs, error budget, Sobol sensitivity |
| `src/radotester/coverage`, `diagnose` | Coverage analysis; node survey, classifier and its evaluation |
| `src/radotester/viz`, `assistant.py`, `explorer.py` | 3D scene and figures; the optional assistant; the data of the explorer |
| `configs/` | Every assumption as YAML, each value with a comment naming its source |
| `scripts/` | `make_figures.py` builds every figure in `docs/assets/`; `export_explorer.py` writes the explorer's data; `record_assistant_answers.py` records the assistant's answers for the explorer (it sends requests and needs a key) |
| `app/` | The Streamlit dashboard |
| `tests/` | The tests, including property-based tests |
| `docs/` | Figures, screenshots, [frames.md](docs/frames.md) (conventions and limits of the model), [model_card.md](docs/model_card.md) |
| `docs/explorer/` | The static explorer page and its data, described in [DATA.md](docs/explorer/DATA.md) |

## Limitations

- **The error sizes are assumptions, not measurements.** The budget, the fault ranges, the survey noise and the 95 % detection level are this project's choices, marked `TODO(verify)` in `configs/`.
- **The model is geometric and generic.** The dose has no scatter, tissue heterogeneity or dose error; the target does not move; the arm is no vendor's and the imaging geometry is illustrative. Conclusions about a specific system are not supported.
- **The end-to-end metric differs from the published film method:** it measures from the planned dose's own centre, not from the target's geometric centre, and cannot read a dose displaced by more than about 20 mm. More limits of the model are in [docs/frames.md](docs/frames.md).
- **Coverage is one fault at a time,** and what passes all five tests is counted on 100 paired trials.
- **The classifier knows only its simulator.** Its accuracy says nothing about real machines. It names one of its 18 classes even for an unseen fault, never saw two faults at once, and is tied to one plan and one room.
- **The assistant was not evaluated, and no medical physicist has reviewed the work.**
- **Machine faults are one part of the risk.** Task Group 100 states that many errors in radiation oncology are failures of workflow and process, not of devices and software [4].
- **The findings are hypotheses.** Checking them needs real QA records: per-node pointing measurements, daily and end-to-end results over time, and service events with known causes.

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

The code was written with AI coding assistance (Claude Code) under the owner's direction. All review was by separate AI reviewer agents, not by people: a first review with its own reference code, then three independent audits (classifier, coverage, key handling and security), each fix checked by a second independent agent. No medical physicist has reviewed the work.

Licence: MIT, see [LICENSE](LICENSE).
