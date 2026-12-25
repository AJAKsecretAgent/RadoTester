# RadoTester: submission text

Ready-to-paste text for the submission form. Each heading is one form field or one part of the project story. Numbers in square brackets such as [2] point to the reference list at the end; paste that list with any section that uses it.

Every simulation number below is printed on a figure in `docs/assets/`, stated in `docs/model_card.md`, shown by the dashboard, or held in the explorer's data files in `docs/explorer/data/`. A few numbers come from independent checks that are not part of the repository; each of those is marked as an independent check. Every statement about the literature is followed by its reference.

---

## Project name

RadoTester

## Tagline

Testing the tests: a simulator of robotic radiosurgery quality assurance with an AI fault classifier.

Alternative (also 15 words): An open-source simulator that tests quality checks of robotic radiosurgery, with an AI fault classifier.

## Elevator pitch

Robotic radiosurgery aims many thin radiation beams at one small target, and a schedule of routine quality-assurance (QA) tests is what tells the hospital physicist that the machine still aims true. RadoTester simulates a generic machine of this kind, breaks it in 17 different ways, and shows which of five QA tests notices each fault, how small and how soon, and what the dose looks like in the cases that pass every test. A machine-learning classifier trained on simulated measurements then names the likely fault, reports a pair when it names a fault that it often confuses with another, and declines to answer when it is unsure. A web page, the explorer, lets a judge try all of this without installing anything. It is a research and teaching simulation, not clinical software.

## Overview

RadoTester is an open-source Python simulator for "virtual QA" of robotic radiosurgery. In this form of radiation treatment a robot arm carries the radiation source around the patient, and two X-ray cameras locate the target so that each beam can be aimed at it [1][2].

The project models that whole chain for a generic machine: a six-joint arm, 140 beam positions, two X-ray cameras, a dose model, two virtual films, and five routine QA tests with their published tolerances. On top of the model sit three studies and two AI components:

- an error budget: how much each everyday inaccuracy contributes to the final targeting error;
- a coverage analysis: which QA test catches which of 17 faults, at what size, after how many days, and what happens to the dose in the cases that pass all five tests;
- a comparison of errors that repeat on every beam with errors that change from beam to beam;
- a neural-network classifier that reads a simulated QA measurement and names the fault;
- an optional language-model assistant that explains the results on the screen in plain words.

Two front ends show the results. The explorer is a static web page that needs no install: pick a fault and a size, watch an animated schematic of the machine deliver its plan, and see the dose, the tests and the classifier's answer. The Streamlit dashboard runs locally and lets anyone move the error sliders, inject a fault, and watch the dose, the QA tests and the classifier respond.

**This is not clinical software.** Every number is a statement about this simulation. Nothing has been checked against a real machine.

## How this entry addresses the judging criteria

| Criterion and weight | Where to look | What is there |
|---|---|---|
| Innovation and originality, 25 % | "What makes it original" | A test bench for the QA tests themselves, and a fault classifier for the machine QA of robotic radiosurgery. I found no published classifier of that kind and no open simulator of this kind; that is absence of evidence after targeted searches, not proof. |
| Technical implementation, 25 % | "How I built it", "The solution", "How it works", "Results", "Built with" | Robot kinematics, stereo X-ray locating, a dose model, five QA tests, three studies with intervals on the counted results, 2,393 automated tests, strict type checking, and figures and explorer data that are regenerated from configuration files and a seed. |
| Real-world impact, 20 % | "The problem", "Results", "Limitations", "What is next" | The guidance leaves open which fault each test can detect; this project gives a simulated answer and states it as hypotheses to check against real QA records. No claim is made about a real machine. |
| AI integration and responsible use, 15 % | "AI implementation", "AI integration and responsible use" | Held-out evaluation with intervals and a fair baseline, abstention, a model card, an assistant that explains the results on the page and is labelled as generated, a reviewer's note under each of its recorded answers, and independent audits that corrected results I had already written up. |
| User experience and presentation, 15 % | "Working demo: the explorer", the dashboard, the video | A web page that needs no install, a dashboard in everyday words with technical terms in tooltips, and results stated with their limits. |

## The problem

**Who has it.** Medical physicists are responsible for showing, day after day, that a radiosurgery machine still delivers the dose where the plan says. Use of the technique has grown in at least one large patient group: in the US National Cancer Database, the share of irradiated brain-metastasis patients who received stereotactic radiosurgery rose from 8 % in 2004 to 54 % in 2020 [4]. That figure covers all radiosurgery machines, not robotic ones alone.

**Why it matters.** A professional-society safety paper states that a small error in locating the target in any one stereotactic treatment session risks undertreating parts of the tumour by 20 % or more [3].

**What the QA guidance gives, and what it leaves open.** The guidance for robotic radiosurgery is the 2011 task group report [1] and its 2025 addendum [2]. They set tolerances and intervals for the routine tests. For example, the monthly end-to-end test, a full rehearsal on a test object with films, must show the dose less than 0.95 mm from its planned place [2]. The points below show what that leaves open:

- The 2011 report says the daily checks give a broad check that cannot distinguish the source of a misalignment when they fail [1].
- It says there was no alternative way to check the pointing accuracy of individual beam positions quantitatively, and that the end-to-end test is "not sensitive enough" for that; in both reports the quantitative procedure needs a service engineer [1][2].
- I found no table in either report of which specific fault each test can detect.
- The task group on risk analysis in radiotherapy scores each possible failure by how often it occurs, how severe it is and how likely it is to go undetected. It notes that there is little hard data relating the size of an error to those scores, and recommends research on such relationships [5].
- A study of 15 common quality-control checks against reported incidents concluded that a small percentage of errors cannot be detected by any standard formal check [6]. That study was about process checks, not machine tests.

One caution belongs here. The same risk-analysis report states that many errors in radiation oncology are failures of workflow and process, not of devices [5]. A machine-fault simulator addresses one part of the safety picture only.

## The solution

RadoTester is a test bench for the QA tests themselves. It contains:

- **A simulated treatment room.** A generic six-joint robot arm carries the radiation source to 140 planned positions. Two X-ray cameras locate four small markers in a test object. A 3D scene shows all of it.
- **Seven sources of everyday inaccuracy**, each with a stated assumed size: joint angle sensors, arm segment dimensions, the mounting of the radiation source, camera tilt, camera position, X-ray image noise and target-finding noise.
- **A dose model and two virtual films**, which give the end-to-end result: the distance between the centre of the delivered dose and the centre of the planned dose.
- **Five simulated QA tests** with the tolerances of the 2025 addendum [2]: the daily ball-target check (under 0.95 mm from baseline; the 2011 report says under 1 mm [1]), the monthly end-to-end test (under 0.95 mm, the same in the 2011 report [1]), the laser-to-radiation check (under 0.5 mm preferred, under 1.0 mm acceptable), the annual path verification (each beam position under 0.5 mm, with a second limit on the root mean square over all positions), and delivery QA by gamma analysis, a point-by-point comparison of delivered and planned dose (2 %/2 mm, more than 90 % of points passing).
- **A catalogue of 17 faults**: a wrong angle sensor on each of the six joints, thermal growth of the arm, a changed arm segment, a shifted or tilted radiation source, an out-of-date arm calibration, shifted or tilted cameras, and noisy or biased target finding.
- **A coverage analysis** that sweeps every fault through ten sizes on simulated machines, records which test fails, and looks at the dose in the cases that pass all five tests.
- **A fault classifier** with a model card, and **an optional assistant** that explains results.
- **An explorer and a dashboard** that put all of this behind a few controls.

Every figure in `docs/assets/` is regenerated by one command, `make figures`, and every number the explorer shows by one command, `make explorer-data`.

## How it works

1. **Build the machine.** Forward and inverse kinematics (the geometry that turns joint angles into a position, and back) place the radiation source at each of 140 beam positions. Each error source perturbs the machine by a random amount drawn from its assumed spread.
2. **Find the target.** Two simulated X-ray cameras image four markers. The software estimates where the target is from the two views, including camera and image errors.
3. **Deliver the plan.** Each beam is re-aimed at the estimated target. A geometric dose model adds up the 140 beams and records the dose on two crossed films.
4. **Run the QA tests.** Five tests are computed on the same machine and compared with their published tolerances.
5. **Repeat many times.** A Monte Carlo study (many repeated random trials) gives the spread of the end-to-end result (4000 simulated deliveries) and the error budget, with Sobol indices, a way to split the variance of a result among its inputs. A fault sweep gives the coverage matrix: 17 faults at ten sizes, with 100 machines on which all five tests are run together and 400 further machines for the three tests that need no film.
6. **Diagnose.** A "node survey" measures by how far the beam and the alignment laser miss at every beam position. A neural network reads the survey and names the fault, or a pair of faults that it confuses, or declines to answer. An optional language model explains the page in plain words.

Parallel runs are seeded, and worker processes are started the same way on every platform (each as a fresh Python process, the "spawn" start method), so that a run does not depend on the platform's default.

## How I built it

I started from a gap I found while reading the task group reports [1][2]: the end-to-end test reduces the whole machine to one number, the offset of the dose centre, and that number cannot say which part is wrong. Worse, random errors from beam to beam cancel in a centroid, so they blur the dose without moving it. Before writing any code I wrote a technical design that fixed what the project would be, and I built it against that design one milestone at a time.

- **The framing.** Test the QA tests themselves: for every plausible fault, which routine test catches it, how small and how soon, and what reaches the patient when all five pass.
- **The architecture.** Three layers, each depending on the one before: a forward model of the targeting chain, a coverage study of the QA suite on that model, and a classifier on both. Each model sits behind a small interface so it can be replaced.
- **The domain models.** A kinematic error model of a generic six-joint arm (joint offsets, link lengths, tool offset), a laser path calibration that leaves a residual, 140 nodes at 800 mm, two cameras at ±45° with fiducial registration, a kernel dose on two virtual films, and a blur metric next to the centroid offset so that random error stays visible. The five tests and their tolerances come from TG 135.B, each with its source in a configuration file; where no published value exists the file says `TODO(verify)` instead of guessing.
- **The studies.** A Sobol error budget checked against root-sum-square, systematic against random error at equal size, a fault-by-test coverage matrix with time to detection, and a classifier scored against how many nodes are surveyed.
- **The acceptance checks.** Each milestone had to pass checks with a known answer: zero error gives zero offset, a rigid shift of *d* reads back as *d*, small independent errors agree with root-sum-square, seeded runs are identical, and the classifier is scored on held-out data with intervals and no leakage.
- **The engineering rules.** Pure functions, frozen dataclasses, randomness only through a passed generator, units in every name, one documented room frame, no magic numbers, strict type checking.

I used an AI coding assistant (Claude Code) to write the implementation against this design, and independent automated audits to challenge the results; "Challenges" describes what they changed.

## Working demo: the explorer

The explorer is a static web page in `docs/explorer/` that needs no install. It has five views.

- **Break the machine.** A judge picks one of the 17 faults from the list "Broken part" and drags the slider "Size" through its ten steps, or picks "Nothing broken", or follows one of the five "Try" links to a prepared machine: "A caught fault", "Only the yearly test", "A look-alike pair", "No classifier answer" and "Blur without a shift". It then shows:
  - a verdict line under the controls: a Pass or Fail badge, then for example "1.57 mm off plan (limit 0.95 mm)", "3 of 5 tests catch it" and "Classifier names the right fault";
  - a large animated schematic of the machine (a generic six-joint arm, the couch with the target, two X-ray cameras). The radiation source travels through the 140 real planned beam positions in about 9 seconds; at each one the planned beam is a dashed line and the delivered beam a solid line that misses by that machine's surveyed miss, drawn 50 times larger. The broken part has a pulsing ring, an inset shows where each beam passed the target, and the five routine tests along the bottom show pass or fail with their reading. The arm's pose is illustrative and the order of the positions was chosen for smooth motion, because the data give no treatment order;
  - the button "Inspect dose views": a dialog with the delivered dose on two films with the planned outline dashed, and under each film a magnified circle with the 0.95 mm limit drawn to scale;
  - the button "Metrics & paper details": a side panel, closed by default, with the five routine tests (each on one line with its reading, its limit and pass or fail; "What each test does" adds how often each fails over many simulated machines with this fault at this size), the classifier's answer with a mark that compares it with the injected fault ("Right", "Right pair", "Wrong" or "No answer") and its three most probable candidates, the closed section "What the classifier measured" (the node survey that the classifier reads, as two maps of the 140 beam positions, radiation beam and alignment laser, and the four stereo gaps), for the six prepared machines (the five links and "Nothing broken") an explanation recorded from the assistant and labelled as a recording, with the model and the date, and the links to the other four views.
- **What the tests catch.** The fault-by-test coverage matrix, with the days until a fault is caught in its last column. Selecting a cell gives its detection curve with intervals and the 95 % level.
- **The classifier.** The held-out accuracy with intervals, the baselines, the confusion matrix, the three look-alike pairs that it confuses, accuracy against the number of beam positions, calibration, and what declining to answer costs on fault-free machines.
- **Error budget.** What each error source contributes, the end-to-end result of a machine in working order against the tolerance and against published measurements, and a shift (a systematic error) against jitter (a random one).
- **Trust and limits.** How the results were checked, what they cannot tell, how the project uses AI, and where to read more.

Every case in the first view is the same example machine with one fault at one size, so it shows single cases; the view "What the tests catch" says how often a result occurs over many machines. The classifier answers in the explorer come from the full model that the model card evaluates, while the dashboard trains a smaller one, so the two can answer differently for the same machine.

The page adds no result of its own: it formats and draws what its data files hold. That data is written by one deterministic command, `make explorer-data`, from the configuration files and a seed, and `make explorer` serves the page on this computer at http://127.0.0.1:8765/. The hosted copy for the judges, which is also the demo link of the form:

**Live explorer:** https://ajaksecretagent.github.io/RadoTester/explorer/ (project page: https://ajaksecretagent.github.io/RadoTester/)

## AI implementation

**The classifier (the AI centrepiece).**

- *Input.* One simulated node survey: at each of the 140 beam positions, the two components of the miss of the image-guided beam and of the alignment laser, plus one "stereo gap" per marker (how far the two cameras' lines of sight fail to meet). That is 564 numbers, with 0.1 mm of measurement noise added. The noise level is this project's assumption.
- *Classes.* Eighteen: "no fault" and the 17 faults.
- *Training.* 27,000 simulated surveys for training, 5,400 for validation, 9,000 held out for testing. Each is a machine drawn from the nominal error budget, plus one fault at 20 % to 100 % of its largest size. The model is a scikit-learn multilayer perceptron with two hidden layers (256 and 128 units), chosen among four candidates on the validation set.
- *Evaluation on the 9,000 held-out surveys* (95 % intervals in brackets): exact fault named in **83.3 % [82.5 to 84.1]**; fault or the other member of a pair this network confuses with it named in **95.9 % [95.4 to 96.3]** (91.7 % if the pair of one-camera faults, which the survey could separate, is not forgiven; see below); right answer among the top two in 97.4 % [97.1 to 97.7].
- *Baselines.* A simple non-linear baseline, a logistic regression (a standard simple classifier) given the numbers of the survey and their absolute values, reaches 71.5 % [70.6 to 72.4], so the network adds 11.8 points over a simple model. A purely linear logistic regression reaches 13.8 % [13.1 to 14.5] and chance is 5.6 %. The linear model fails because most faults occur with either sign: they change the spread of a survey and not its mean. The 13.8 % shows that the problem is not linear; it is not the yardstick for the network. No stronger baseline, such as boosted trees (a standard tree-based classifier) on the whole survey, was run. The same network without the stereo-gap inputs reaches 79.8 %.
- *What it confuses, and why.* The classifier confuses three pairs of faults, found by a fixed rule on its own validation errors: a shifted and a tilted radiation source; a shift of both cameras and a constant bias in target finding; a shifted and a tilted single camera. The 95.9 % counts a confusion within one of these pairs as right. That is accuracy up to the pairs this network confuses, not accuracy up to what is physically indistinguishable. The first two pairs are equivalent in kind in this survey, by a geometric argument given in the model card: the two faults of a pair change the survey in the same kind of way, so that only the size of the change can tell them apart. Consistent with that, one threshold on the size of the survey does as well as the network or better within these pairs (59.2 % and 68.7 % against 56.6 % and 63.4 % for the network made to choose), and a classifier given only the pattern of the stereo gaps is at the level of a coin (47.6 % and 51.0 %). The single-camera pair is a limit of this network and not of the survey: boosted trees given only the pattern of the four stereo gaps name the right fault in 76.0 % [73.3 to 78.5] of the 1,000 test surveys of the pair, the network in 59.7 % [56.6 to 62.7]. A feature that lets the network use the gap pattern is future work.
- *Abstention.* The classifier answers only when the probability of its top fault, together with the fault it confuses with it, reaches a threshold set on validation data, with a target of 99 % right among answered cases, fixed in advance. On the test set it answers 89.6 % of surveys and is right at pair level in 98.9 % [98.7 to 99.1] of those, just under its target. The cost falls hardest on healthy machines: 37 % of fault-free surveys (187 of 500) get no answer.
- *In the dashboard.* The dashboard does not load the evaluated model: at start-up it trains a smaller one (600 training surveys per class instead of 1,500; about 20 seconds on a ten-core laptop when the dashboard was built, longer on a busy machine). On the same 9,000 test surveys that model names the exact fault in 81.7 % [80.9 to 82.5] and the fault or the other member of its pair in 94.4 % [93.9 to 94.8]; it answers 83.6 % [82.8 to 84.3] of the surveys and is right at pair level in 98.8 % [98.5 to 99.0] of those. It is clearly weaker on machines without a fault: it leaves 64.6 % [60.3 to 68.7] of the fault-free surveys unanswered (323 of 500; full model 37.4 %, 187 of 500), and 75.0 % [71.4 to 78.3] of its "no fault" answers are right (full model 80.9 %). A caption on the page says so. With the default settings and no fault, this model declines to answer: the page reads 90.6 %, below the 91.3 % it needs.

**The assistant (optional).** A language model (Anthropic's Claude, through the official Python SDK, the service's own client library, model id `claude-opus-5-5`, streaming) explains the page to a reader who is not a physicist. It is off unless the user supplies an API key, and the simulator, the studies and the classifier do not depend on it.

- *What is sent.* Each question sends one request to the Anthropic API, which the SDK repeats up to twice after a temporary failure. The request holds the assistant's fixed instructions, the results on the page as one JSON document, a structured text (simulated numbers, pass or fail flags, labels, tolerances, the slider settings, the injected fault, the seed, and the classifier's diagnosis when one has been run), the question, and the earlier questions and answers of the same conversation. Whatever is typed into the question box is sent as typed. The SDK adds its own headers: its version, the Python version, the operating system family and the processor architecture. No file path, user name or host name is sent, and the simulator holds no patient data.
- *What it is told.* The instructions tell it to treat the results as data, to use no other numbers, to give no clinical or treatment advice, not to override the classifier, and never to say that the classifier reads the test results, because it reads the node survey. Its output is captioned on the page as generated by a language model, possibly wrong, and not clinical advice.
- *The key.* The key is read from an environment variable or from a git-ignored file. It is handed to the SDK client, which sends it in the `authorization` header of each request; the code puts it in no prompt, on no page and in no file.
- *How it fails.* Every failure of the assistant ends as one plain sentence in its panel, never as a traceback (a page of program error text). A rejected key, a rate limit, a timeout and a lost connection each have their own sentence. One answer is limited to 8000 tokens (the units in which the service counts text), which includes the model's reasoning before the answer; an answer that reaches the limit ends with a note saying so. This covers the assistant panel only: an error elsewhere on the page still shows the dashboard framework's own error box.
- *Where it runs.* `make app` serves the dashboard to this computer only (`localhost`). The page has no login, which is why it is not served to the network: with a key present, anyone who can open the page can ask the assistant on the owner's key. The dashboard framework's usage statistics are switched off.
- *What was tested.* The assistant has been run against the real service 13 times, all on 25 December 2026 through the project's own code. The first was a test request on a results document written by hand for the check: it returned a complete answer of 1,743 characters in about 12 seconds (first text after about 6 seconds), which I read and found accurate and in plain language. The other twelve were two rounds of six recorded explanations for the explorer's prepared machines, each from the results of that machine. The first round was discarded, for the reason given under "AI integration and responsible use". The explorer shows the second round, recorded with model `claude-opus-5-5` at the 8000-token limit; none of its six answers was cut short, declined or taken over by a substitute model. This shows that the assistant works. It is not an evaluation: how well its instructions hold over many real answers was not measured. The hand-over of a declined request to the service's substitute model was tested with scripted events only.

## AI integration and responsible use

- **Simulated data only, and said so.** The classifier is trained and tested on data from the same simulator. Its accuracy measures how well it has learnt the simulator, not how it would do on a real machine. The dashboard says so under the classifier's answer, and the model card says so in its first lines.
- **No leakage between sets.** Training, validation and test sets come from separate random streams; an automated test checks that no test row occurs elsewhere. Every choice (network, pairs, threshold) was made on validation data.
- **A disclosed replication.** During development, the rule that groups confused faults was revised once after a test confusion matrix had been seen. I then froze the whole protocol and repeated the study on a new random seed. The reported numbers are from that repetition; they moved by 0.9, 0.4 and 0.1 points. The model card tells this story in full.
- **Independent audits corrected the analysis.** Separate automated reviewers audited the code and the first analysis with their own code. The audit of the classifier reproduced every number and found no leakage, but found four statements misleading: one pair had been called a limit of the measurement when it is a limit of this network; the only baseline was a linear model that cannot work on this problem; a table of fits had been read as proof that pairs are equivalent; and the abstention numbers were those of the full model only. All four are corrected in the model card and in this text, and no number of the frozen study changed. The audit of the coverage analysis overturned my most striking result (see "Results" and "Challenges").
- **It says when it does not know.** The classifier abstains below its threshold and reports a pair when it names a fault that it often confuses with another. The dashboard says which case applies: for the two equivalent pairs it says that a node survey cannot tell the two faults apart, and for the single-camera pair it says that this is a weakness of the classifier and not a limit of the survey. It also flags settings outside the range the classifier was trained on.
- **A model card.** `docs/model_card.md` gives the data, the protocol, per-class results, calibration, the smaller model of the dashboard, the known limits and what the report command does and does not regenerate.
- **Unflattering numbers are reported.** When the classifier says "no fault", it is wrong in about one case in five (80.9 % of those answers are right; 75.0 % for the dashboard's smaller model, which also leaves about two thirds of fault-free surveys unanswered). Its stated probabilities between 50 % and 90 % are 5.5 to 13.4 points too high. It was trained on single faults from a fixed catalogue; a fault outside the catalogue would be given the name of a known one.
- **The assistant is optional and labelled, and what it is sent is stated.** It is optional and off without a key. "AI implementation" lists exactly what a request holds. It is told to refuse clinical questions, and its text is labelled as generated.
- **Recorded answers are labelled as recorded, and a first round was discarded.** The explorer does not call the language model. The explanations it shows for the six prepared machines were recorded through the project's own code, and the page labels each as a recorded answer of a language model, with the model and the date. They are the second round. In the first round, most of the six answers said that the classifier reads the test results. It reads the node survey. The project's own instructions to the assistant had described the classifier as matching a fault to the test results. That wording was corrected, a sentence saying what the classifier reads and a sentence on confused pairs were added, the first round was discarded, and all six were recorded again. Each of the six answers shown says that the classifier reads the node survey. An independent automated reviewer then compared every number and statement of the six answers with the documents the model was given. The numbers agree; four answers contain a statement that is wrong or goes beyond its document, five statements in all. The recordings are left as recorded, and the page shows a reviewer's note under each answer.
- **Published guidance sets a higher bar than this project meets.** An AAPM task group report on computer-aided diagnosis in medical imaging states that most published machine-learning models for clinical decision support are not ready for clinical deployment and need rigorous validation first [15]; a commentary calls for acceptance testing, continuous monitoring and user training for AI tools [16]; ESTRO and AAPM have a joint guideline on developing, validating and reporting AI models in radiation therapy [17]. This classifier has had no acceptance test and no external validation.

## What makes it original

Stated only as far as my literature search supports it.

- The closest prior classifiers I found were trained on simulated patient-specific QA data for conventional delivery: planar dose measurements of intensity-modulated plans [7] and gamma maps for lung patients [8]. RadoTester trains on simulated machine-QA measurements of a generic robotic system.
- I found no published fault classifier for robotic radiosurgery machine QA, and no open-source end-to-end simulator combining robot kinematics, stereo X-ray locating, dose and routine QA tests. This is absence of evidence after targeted searches, not proof that none exists.
- Earlier simulation of geometric QA tests [9] and error-injection studies of QA systems [10][11] were done for conventional linear accelerators. For robotic systems, the work I verified is a detector-array test of beam-path constancy [12] and a dose simulation of pointing error in one delivery technique [13].
- Existing open-source QA software is documented as analysing images and data from QA equipment [14], and an open-source planning toolkit computes and optimises dose [19]. RadoTester simulates the delivery machine and its QA tests.
- The 2011 report says the daily checks cannot tell the source of a misalignment [1], and the risk-analysis task group notes the lack of hard data relating error size to its occurrence, severity and detectability scores [5]. The coverage matrix and the classifier address those two gaps, in simulation.
- The AI part is built to show its own limits: a replication on fresh data, pairs of confused faults found on validation data and reported as pairs, a statement of which pairs the measurement cannot separate and which one this network fails to separate, abstention, and a model card that states its weakest numbers plainly.

## Results

All results are findings of this model. None is a statement about a real machine.

**The machine in working order**

- **Nominal accuracy.** With every error source at its assumed everyday size, 4000 simulated end-to-end tests give a mean offset of 0.19 mm and a 95th percentile of 0.36 mm; none exceeds the 0.95 mm tolerance. This is below published results, which the 2011 report puts at 0.3 to 0.7 mm for a well-calibrated system [1]. Each error size was anchored to a published component figure and nothing was tuned to the total, so the gap is itself a finding. The likely reason, which was not tested, is that the model leaves out real contributors such as the set-up of film and test object, the resolution of the planning images, the dose calculation and mechanical play.
- **Error budget.** Taken alone, the largest contributors to the end-to-end offset are the mounting of the radiation source (0.118 mm root mean square, RMS), camera position (0.098 mm), joint angle sensors (0.094 mm) and camera tilt (0.094 mm). All sources together give 0.217 mm RMS. Each of these numbers is taken over 500 simulated deliveries; the tolerance of the test is 0.95 mm.
- **Shift against blur.** At equal size (2 mm), an error repeated on every beam moves the dose centre by 2.02 mm and leaves the edge width nearly unchanged (2.79 mm against 2.77 mm planned). An error that changes from beam to beam moves the centre by 0.09 mm and widens the edge to 3.11 mm. This reproduces, in the model, the published rule that systematic errors shift the dose and random errors blur it [18].

**What the five tests catch** (figures `coverage_matrix.png` and `undetected_faults.png`; in both, the row "stale path calibration" is drawn in the colour of the joint encoder offsets, with which the fault catalogue groups it)

- **How the analysis is run.** Each of the 17 faults is put on simulated machines drawn from the error budget, at ten sizes. On 100 machines all five tests are run together, each on the same machine with the same noise ("paired trials"). The three tests that need no film (ball-target check, laser check, path verification) get 400 further machines, so they have 500 trials and the two film tests (end-to-end test, delivery QA) have 100. A test is said to detect a fault at a size when it fails in at least 95 % of its trials. An asterisk in the figure marks a cell that the trials do not decide: the 95 % Wilson interval, the usual statistical range for a share counted from a limited number of trials, contains 95 % there, and another run could give another entry.
- **What passes all five tests costs under a point of target coverage on average.** For each fault I took the largest size at which no single test reaches the 95 % level, and looked only at the paired trials that pass all five tests. In them the dose moves by less than the 0.95 mm tolerance of the end-to-end test. That is so by construction, because the end-to-end test measures this shift on the same delivery; it is not a finding about the faults. The finding is the target coverage, the share of the target that receives its planned dose level: in the occurrences that pass all five tests, the target-coverage loss is under one point on average and a few points at most in a single occurrence (shipped run: 0.48 points on average and 1.10 at most; an independent check with 300 trials: 0.8 and 3.0). These are sample values that rest on few passing trials (4 and 37 of 100 in the shipped run, 9 of 300 in the check). They are not bounds.
- **An earlier and more alarming result was wrong.** My first version of this figure averaged over all trials, most of which a test catches, and showed a tilt of both cameras losing 8.4 points of target coverage (at 1.6 mrad, the size that version selected). An independent audit caught this. In the 10 of 100 trials that pass all five tests (at 1.2 mrad; a milliradian is about 0.057 degrees), the loss is 0.15 points on average and 0.46 at most; over all 100 trials at that size it is 5.20 points. The figure now draws only the occurrences that pass all five tests, with their count.
- **Faults that only an infrequent test catches.** Thermal growth of the arm is detected at the 95 % level by the annual path verification alone, from 21 K of warming (kelvin, the same step as a degree Celsius) on an entry that the run leaves undecided (478 of 500 trials at 21 K, all 500 at 24 K). At 30 K, the largest size, the daily check fails in 9 of 500 trials and the monthly end-to-end test in 3 of 100. A wrong angle sensor on joint 3 is hardly seen by the daily check (12 of 500 trials at the largest size); the monthly end-to-end test is the most frequent test that reaches the level. An out-of-date arm calibration is caught by the annual path verification from a fifth of its full size; the daily check reaches the level only at the full size, on an undecided entry (479 of 500 trials).
- **The thermal result depends on a choice of this model.** The simulated path verification fails as soon as one beam position misses by 0.5 mm or more. In the 2025 addendum that per-position limit belongs to the preferred level, and the acceptable level is a root mean square below 0.5 mm alone [2]. In a separate check outside the figures, 21 K of warming failed the test on 478 of 500 simulated machines with the per-position limit and on 11 of 500 when scored by the root mean square alone. A note under the matrix states the choice.
- **Faults that sit on the detection threshold.** A 3 mm shift of one X-ray camera, the largest size tried, is caught by the daily check in about nine of ten occurrences (457 of 500 trials in the shipped run; an independent check with 6000 trials gave 88.9 % [88.1 to 89.7]), and by the end-to-end test in 89 of 100. The rest are shifts close to the camera's own line of sight, which hardly change the target estimate or the dose: in the 11 of 100 trials that pass all five tests the dose moves 0.57 mm on average, and the largest shift among them is 0.86 mm. A larger shift would not close that gap for shifts along the line of sight itself. A 2 mrad tilt of one camera behaves the same way (daily check 472 of 500 trials, undecided; end-to-end test 93 of 100). These two are the only faults for which no test reaches 95 % at the largest size.
- **A fault that blurs the dose and passes the film tests.** Noisy target finding blurs the dose edge without moving its centre. The monthly end-to-end test and delivery QA fail in no trial at any size. Only the daily check reacts: it fails in 92.2 % of 500 trials at 1.6 mm, 94.6 % at 1.8 mm and 96.2 % at 2.0 mm, so whether it reaches the 95 % level within the range is not decided (the figure shows 2 mm, the end of the range, marked as undecided). In the 4 of 100 trials at 1.8 mm that pass all five tests, the dose edge is 0.74 mm wider than planned. What this test suite misses in dose terms is blur, not shift.
- **Two tests see little.** Delivery QA at 2 %/2 mm reaches the detection level for one fault at one size only (a wrong angle sensor on joint 1 at 2 mrad, 99 of 100 trials, undecided); its next highest share is 90 %. The laser check sees only the two faults of the radiation source's mounting, which the end-to-end test catches in 67 and 47 of 100 trials at their largest size.
- **False alarms.** Without a fault no test failed: 0 of 500 runs for each of the three film-free tests (false-alarm rate below 0.8 %) and 0 of 100 for each of the two film tests (below 3.7 %); an independent check found 0 of 6000 for each film-free test and 0 of 300 for all five. Each bound is the upper end of the 95 % Wilson interval. For a daily test, a rate of 0.8 % would still be about three false alarms a year, so the count is given with its bound.

**The classifier**

- **Accuracy.** 83.3 % [82.5 to 84.1] exact on 9,000 held-out simulated surveys, against 71.5 % [70.6 to 72.4] for a logistic regression on the numbers and their absolute values (13.8 % for a purely linear one, 5.6 % for chance). Fault or the other member of a pair this network confuses with it: 95.9 % [95.4 to 96.3] (91.7 % if the pair of one-camera faults, which the survey could separate, is not forgiven). Sensor faults on each joint, thermal growth, a changed arm segment and an out-of-date calibration are named with 96 % to 100 % recall (the share of the surveys with that fault that are named rightly).
- **Two negative results.** Accuracy saturates at about 8 measured beam positions out of 140. Choosing those positions with the model is no better than spreading them evenly.

## Challenges and what was learned

- **An audit overturned my most striking result.** The first coverage analysis said that some faults go unnoticed while costing several points of target coverage. An independent audit showed that those averages were taken over all trials, most of which a test catches, and that 100 trials per cell could not decide the cells near the 95 % line. I redid the analysis with paired trials, 500 trials for the film-free tests, intervals, and asterisks on undecided cells. The corrected finding is less dramatic and better founded: what passes all five tests costs under a point of target coverage on average, while several faults are caught only by infrequent tests or sit on the detection threshold. Lesson: an average over "the size no test reliably detects" says nothing about the cases that actually pass.
- **A pixel artefact in the blur metric.** The first version of the blur measurement read a pure shift of the dose as up to 0.06 mm of blur, an artefact of the film's pixel grid. An independent review with its own reference code caught it. The fix (sampling the dose profile through a smooth curve between pixels) changed a conclusion: camera errors, which had appeared to blur the dose, turned out not to, and the mounting of the radiation source now accounts for most of the blur variance (total-order Sobol index about 0.85). Lesson: have someone else try to break each metric with a case whose answer is known.
- **Faults that the network confuses.** Exact accuracy stays near 83 % for all four network sizes I tried (82.0 % to 83.4 % on validation data). Three pairs of faults are confused with each other, so I changed the question from "which fault" to "which fault or pair". I first described all three pairs as limits of the measurement, and the audit showed that this claimed too much. Two of the pairs are equivalent in kind in this survey, by a geometric argument given in the model card (consistent with that, one threshold on the size of the survey does as well as the network within them, and a classifier on the stereo-gap pattern is at coin level); for one of them, the shifted and the tilted radiation source, the model card names a measurement that would separate them: reading the beam axis at two distances. For the third pair, the shifted and the tilted single camera, the survey carries information on which of the two is present, and the network does not use it: boosted trees on the stereo-gap pattern reach 76.0 %, the network 59.7 %. Lesson: a confusion matrix (the table of which fault is taken for which) shows what a model mixes up, not what the data can separate.
- **A baseline that flattered the network.** My first comparison was with a linear model at 13.8 %, which cannot work on this problem. The fair comparison, added after the audit, is 71.5 %: the network adds 11.8 points over a simple model, far less than the first comparison suggested.
- **Keeping the test set honest.** I revised the grouping rule after seeing a test result, which spends the test set. The remedy was to freeze the protocol and repeat everything on a new seed, then report both runs. What the audit added later takes part in no choice of the study.
- **An abstention that never abstained.** At a 95 % target the classifier answered every survey. I raised the target to 99 % before the repeat run. It now declines often on healthy machines, which is an honest cost and is reported.
- **"Slips through" is weaker than "undetected".** At the sizes drawn in the second coverage figure, the best single test still fails in more than half of its trials for 14 of the 17 faults (the range is 6.8 % to 94.6 %). The figure therefore no longer ranks faults by a share of one test; it draws only the trials that pass all five tests, with their count.
- **The simulated accuracy is better than published measurements.** I did not tune it. I list what the model leaves out.

## Limitations

- It is a simulation. The sizes of all error sources, the fault ranges and the survey noise are assumptions, anchored where possible to published component figures. They are not measurements of a machine.
- The dose model is geometric. It is not accurate enough for dosimetry.
- The arm and the room are generic. No conclusion about any specific commercial system is supported.
- The end-to-end number is measured from the planned dose's own centre, which differs from the published film method that measures from the target's geometric centre.
- One plan, one target, one camera geometry. The effect of a fault in the radiation source's mounting depends on details of this plan.
- The coverage analysis takes one fault at a time, and its count of occurrences that pass all five tests treats the five tests as if they were run on the same day. In practice an occurrence that a monthly or annual test catches still goes unnoticed until that test is next run.
- The dose in the occurrences that pass all five tests is known from few trials (between 4 and 92 of 100, depending on the fault). The values are those of one run and an independent check, not bounds. Cells with an asterisk in the matrix are not decided by the trials that were run.
- The node survey that feeds the classifier is a hypothetical measurement, not a routine QA test.
- The classifier knows 17 single faults and nothing else, and has seen simulated data only. No baseline stronger than the logistic regression was run. The smaller model in the dashboard leaves about two thirds of fault-free machines unanswered.
- The assistant was run against the real service 13 times: one test request and two rounds of six recorded answers, the first of which was discarded. That is a small number of answers: how well its instructions hold over many real answers was not evaluated.
- Everything reported here was run on one macOS laptop. Local runs used Python 3.12. In a fresh clone on Python 3.11, where the lock file selects older NumPy and SciPy releases, the style check, the strict type check and all 2,393 tests also pass; the figures were not regenerated there. The continuous-integration workflow (automatic checks by GitHub Actions on every push to this branch, on Linux with Python 3.11 and 3.12, with a 90-minute limit) probably ran once after a push on 25 December; its result is not known to me, so Linux counts as untested.
- The findings on what each test catches and misses are hypotheses. They need checking against real QA records.

## What is next

- Check the hypotheses against real QA records with a clinical partner: are the faults that this model finds caught only by infrequent tests, or only in nine cases of ten, found late in real logs?
- Add respiratory motion, which this version leaves out.
- Replace the assumed error budget with a measured one.
- Give the classifier the pattern of the stereo gaps, which separates the single-camera pair in a probe, and add a measurement at two distances for the radiation source pair.
- Run stronger baselines, train the dashboard's model on more data, and calibrate the classifier's stated probabilities.

## Built with

Python 3.11+, NumPy, SciPy, MuJoCo (3D scene and rendering), Matplotlib, Pillow, pydantic and PyYAML (typed configuration files), SALib (Sobol sensitivity analysis), scikit-learn (the classifier), Streamlit (the dashboard), a static web page (the explorer), the Anthropic Python SDK (the optional assistant). Development: uv, pytest, Hypothesis, Ruff, mypy in strict mode, GitHub Actions. 2,393 automated tests. MIT licence.

## How to run it

The explorer needs no install where a hosted copy has been shared (see "Working demo: the explorer"). To run everything locally:

```bash
git clone -b SlayHacks https://github.com/AJAKsecretAgent/RadoTester.git
cd RadoTester
uv sync             # install (needs uv: https://docs.astral.sh/uv/)
make explorer       # serve the explorer page on this computer, at http://127.0.0.1:8765/
make app            # open the dashboard; the classifier trains once at start-up
make figures        # regenerate every figure in docs/assets (about 9 minutes)
make explorer-data  # regenerate the explorer's data from the configs and a seed
make test           # run the 2,393 tests (just under 4 minutes)
```

The times are for an idle ten-core laptop. The assistant panel stays off unless the environment variable `ANTHROPIC_API_KEY` is set before `make app`, or a key is in the git-ignored file `token.txt` in the project folder. On Linux without a display, `make figures` needs `MUJOCO_GL=egl` for offscreen rendering, as set in `.github/workflows/ci.yml`.

## Screenshots for the form

All of these files are in the repository. The three screenshots of the explorer come first, because the explorer is the working demo. They show the first screen of a view at 1440 by 1100 pixels in the dark theme, and were retaken at about 11:56 on 25 December on the current page, whose first view is the animated stage. A file that shows three columns or a column of buttons on the left is from before and has to be retaken first (`submission/checklist.md`, step 8).

| File | What it shows |
|---|---|
| `docs/explorer/screens/explorer_break.png` | The view "Break the machine" as it opens, on the prepared machine "A caught fault": the joint 1 angle sensor reads wrong by 1 mrad, the dose lands 1.57 mm off plan (fail), 3 of 5 routine tests catch it and the classifier names the right fault. Below that verdict line is the animated schematic of the machine early in its sweep: the joint 1 sensor ringed, the planned beam dashed and the delivered beam solid, the inset "Target, seen along each beam", the buttons "Inspect dose views" and "Metrics & paper details", and the five tests along the bottom, three marked Fail |
| `docs/explorer/screens/explorer_coverage.png` | The view "What the tests catch": the coverage matrix with the cell of "Arm warms up and grows" against the arm path check selected (21 K, marked with an asterisk as too close to call; 478 of 500 machines at that size; 365 days until caught) and its detection curve |
| `docs/explorer/screens/explorer_classifier.png` | The view "The classifier": 83.3 % for the exact fault, 95.9 % for the fault or its look-alike (the other fault of its pair), 71.5 % for the simple baseline, 37.4 % of fault-free machines left without an answer, and the bar chart against the baselines |
| `docs/screenshots/dashboard_overview.png` | The dashboard as it opens: 0.22 mm, pass, five of five checks pass |
| `docs/screenshots/dashboard_diagnosis.png` | The dashboard with the joint 1 angle sensor wrong by 1 mrad: 1.57 mm, fail, and the classifier right at 100 % |
| `docs/screenshots/dashboard_indistinguishable.png` | The dashboard with the radiation source shifted by 1 mm: all five checks pass, and the classifier answers "tilted" with the badge "Right group" |
| `docs/screenshots/dashboard_abstention.png` | The dashboard without a fault, at random draw number 1: the classifier gives no answer (82.0 % against the 91.3 % it needs; at the default draw number 0 the page reads 90.6 %) |
| `docs/assets/hero.png`, `coverage_matrix.png`, `undetected_faults.png`, `diagnosis_confusion.png` | The 3D room, the two coverage figures and the confusion matrix of the classifier |

## Links

- Working demo (the explorer, no install): the hosted copy named under "Working demo: the explorer", where one has been shared. Without one, the demo video shows the page and `make explorer` serves it locally.
- Source code and documentation: https://github.com/AJAKsecretAgent/RadoTester/tree/SlayHacks
- Model card of the classifier: https://github.com/AJAKsecretAgent/RadoTester/blob/SlayHacks/docs/model_card.md
- Demo video: (paste the link after upload)
- The dashboard runs locally with `make app`; there is no hosted copy of it. The video shows it in use.

## Disclosure of AI assistance

I designed the project (problem, architecture, models, tolerances, studies and acceptance checks; see "How I built it") and used an AI coding assistant (Anthropic's Claude, through Claude Code) to implement it and to help draft the documentation. The independent reviews and audits mentioned in this text were automated, run by separate AI agents; two of them changed results that had already been written up. No medical physicist has reviewed the model or its results. The optional assistant in the dashboard and the recorded explanations in the explorer are text generated by a language model (Anthropic's Claude) and are labelled as such.

The numbers printed on the figures can be regenerated with `make figures`, the explorer's data with `make explorer-data`, and the classifier numbers with `uv run python -m radotester.diagnose.report configs`; the model card lists the few numbers that were computed from the same study by separate scripts. Numbers marked as an independent check come from the auditing agents' own runs, which are not in the repository. The literature statements were checked against the cited sources, some of them against the abstract only.

---

## One-paragraph version

RadoTester is an open-source simulation of a generic robotic radiosurgery machine: a six-joint arm, two X-ray cameras, a dose model and five routine quality-assurance tests with published tolerances. It injects 17 kinds of fault and maps which test catches which, how small and how soon. In this model, no single test reaches my 95 % detection level for a 3 mm shift of one X-ray camera: the best catches it in about nine of ten occurrences, and the shifts that pass move the dose by less than the tolerance. A neural network trained on simulated measurements names the exact fault in 83.3 % of 9,000 held-out simulated cases (a simple baseline reaches 71.5 %) and declines to answer when unsure. A web explorer shows it all without an install. Research and teaching only; not clinical software.

## Three bullet version

- **What it is.** An open-source simulator of a generic robotic radiosurgery machine and five of its routine quality-assurance tests, with a web explorer that needs no install. It injects 17 faults and maps which test catches which, how small and how soon, and what the dose looks like in the cases that pass every test.
- **The AI.** A neural network trained on simulated measurements names the exact fault in 83.3 % [82.5 to 84.1] of 9,000 held-out simulated cases, against 71.5 % [70.6 to 72.4] for a simple non-linear baseline and 5.6 % for chance (95 % intervals in brackets). Counting a confusion within the three pairs of faults that it mixes up as right, it reaches 95.9 % [95.4 to 96.3]. It abstains when unsure and ships with a model card. An optional language model explains the results on the page; what it is sent is listed, and its text is labelled as generated.
- **The honest part.** Simulation only, with assumed error sizes; not checked against a real machine; not clinical software. Independent audits overturned my most striking coverage result and one claim about the classifier, and the text gives the corrected versions. What remains are hypotheses to test against real QA records.

---

## References

1. Dieterich S, Cavedon C, Chuang CF, et al. Report of AAPM TG 135: quality assurance for robotic radiosurgery. Med Phys. 2011;38(6):2914-36. doi:10.1118/1.3579139
2. Wang L, Descovich M, Wilcox EE, et al. AAPM task group report 135.B: Quality assurance for robotic radiosurgery. Med Phys. 2025;52(1):45-76. doi:10.1002/mp.17478
3. Solberg TD, Balter JM, Benedict SH, et al. Quality and safety considerations in stereotactic radiosurgery and stereotactic body radiation therapy: Executive summary. Pract Radiat Oncol. 2012;2(1):2-9. doi:10.1016/j.prro.2011.06.014
4. Shih JJ, Jain B, Patel R, et al. Stereotactic radiosurgery for brain metastases: evolving practice patterns from the national cancer database (2004-2020). J Neurooncol. 2025;175(3):1211-1225. doi:10.1007/s11060-025-05178-8
5. Huq MS, Fraass BA, Dunscombe PB, et al. The report of Task Group 100 of the AAPM: Application of risk analysis methods to radiation therapy quality management. Med Phys. 2016;43(7):4209-4262. doi:10.1118/1.4947547
6. Ford EC, Terezakis S, Souranis A, et al. Quality control quantification (QCQ): a tool to measure the value of quality control checks in radiation oncology. Int J Radiat Oncol Biol Phys. 2012;84(3):e263-9. doi:10.1016/j.ijrobp.2012.04.036
7. Potter NJ, Mund K, Andreozzi JM, et al. Error detection and classification in patient-specific IMRT QA with dual neural networks. Med Phys. 2020;47(10):4711-4720. doi:10.1002/mp.14416
8. Wolfs CJA, Canters RAM, Verhaegen F. Identification of treatment error types for lung cancer patients using convolutional neural networks and EPID dosimetry. Radiother Oncol. 2020;153:243-249. doi:10.1016/j.radonc.2020.09.048
9. Baran M, Rzecki K, Kabat D, et al. A simulation-based method for evaluating geometric tests of a linac c-arm in quality control in radiotherapy. J Appl Clin Med Phys. 2019;20(9):133-142. doi:10.1002/acm2.12698
10. Liang B, Liu B, Zhou F, Yin FF, Wu Q. Comparisons of volumetric modulated arc therapy (VMAT) quality assurance (QA) systems: sensitivity analysis to machine errors. Radiat Oncol. 2016;11:146. doi:10.1186/s13014-016-0725-4
11. Li Y, Netherton T, Nitsch PL, et al. J Appl Clin Med Phys. 2018;19(5):375-382. doi:10.1002/acm2.12391
12. Yang B, Wong WKR, et al. J Appl Clin Med Phys. 2019;20(5):109-119. doi:10.1002/acm2.12585
13. Bedford JL, Nill S, Oelfke U. Med Phys. 2020;47(4):1533-1544. doi:10.1002/mp.14090
14. Kerns JR. Pylinac: Image analysis for routine quality assurance in radiotherapy. J Open Source Softw. 2023;8(92):6001. doi:10.21105/joss.06001
15. Hadjiiski L, Cha K, Chan HP, et al. AAPM task group report 273: Recommendations on best practices for AI and machine learning for computer-aided diagnosis in medical imaging. Med Phys. 2023;50(2):e1-e24. doi:10.1002/mp.16188
16. Mahmood U, Shukla-Dave A, Chan HP, et al. Artificial intelligence in medicine: mitigating risks and maximizing benefits via quality assurance, quality control, and acceptance testing. BJR Artif Intell. 2024;1(1):ubae003. doi:10.1093/bjrai/ubae003
17. Hurkmans C, Bibault JE, Brock KK, et al. A joint ESTRO and AAPM guideline for development, clinical validation and reporting of artificial intelligence models in radiation therapy. Radiother Oncol. 2024;197:110345. doi:10.1016/j.radonc.2024.110345
18. van Herk M. Margins and margin recipes. AAPM Summer School 2011 (lecture slides). https://www.aapm.org/meetings/2011ss/documents/vanherk_aapmsummerschool2011.pdf ; restated in Marshall J, Poon J, Bergman A, et al. Margins to account for cardiac and respiratory motion in cardiac radioablation. Med Phys. 2025;52(10):e70041. doi:10.1002/mp.70041
19. Wieser HP, Cisternas E, Wahl N, et al. Development of the open-source dose calculation and optimization toolkit matRad. Med Phys. 2017;44(6):2556-2568. doi:10.1002/mp.12251

References 11, 12 and 13 are given without their titles because the titles name commercial products. Reference 15 concerns computer-aided diagnosis in medical imaging, not radiotherapy machine QA. References 6, 7, 8, 15, 17 and 19 were read at abstract level, reference 14 from the library's documentation, and reference 18 is a set of lecture slides with a peer-reviewed restatement.
