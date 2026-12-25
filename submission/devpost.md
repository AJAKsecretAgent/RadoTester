# RadoTester: submission text

Ready-to-paste text for the submission form. Each heading is one form field or one part of the project story. Numbers in square brackets such as [2] point to the reference list at the end; paste that list with any section that uses it.

Every simulation number below is printed on a figure in `docs/assets/`, stated in `docs/model_card.md`, or shown by the dashboard. Every statement about the literature is followed by its reference.

---

## Project name

RadoTester

## Tagline

Testing the tests: a simulator of robotic radiosurgery quality assurance with an AI fault classifier.

Alternative (also 15 words): An open-source simulator that tests quality checks of robotic radiosurgery, with an AI fault classifier.

## Elevator pitch

Robotic radiosurgery aims many thin radiation beams at one small target, and a schedule of routine quality-assurance (QA) tests is what tells the hospital physicist that the machine still aims true. RadoTester simulates a generic machine of this kind, breaks it in 17 different ways, and shows which of five QA tests notices each fault, how small and how soon, and which faults are not reliably caught. A machine-learning classifier trained on simulated measurements then names the likely fault, says when it cannot tell two faults apart, and declines to answer when it is unsure. It is a research and teaching simulation, not clinical software.

## Overview

RadoTester is an open-source Python simulator for "virtual QA" of robotic radiosurgery. In this form of radiation treatment a robot arm carries the radiation source around the patient, and two X-ray cameras locate the target so that each beam can be aimed at it [1][2].

The project models that whole chain for a generic machine: a six-joint arm, 140 beam positions, two X-ray cameras, a dose model, two virtual films, and five routine QA tests with their published tolerances. On top of the model sit three studies and two AI components:

- an error budget: how much each everyday inaccuracy contributes to the final targeting error;
- a coverage analysis: which QA test catches which of 17 faults, at what size, and after how many days;
- a comparison of errors that repeat on every beam with errors that change from beam to beam;
- a neural-network classifier that reads a simulated QA measurement and names the fault;
- an optional language-model assistant that explains the results on the screen in plain words.

A Streamlit dashboard lets anyone move the error sliders, inject a fault, and watch the dose, the QA tests and the classifier respond.

**This is not clinical software.** Every number is a statement about this simulation. Nothing has been checked against a real machine.

## The problem

**Who has it.** Medical physicists are responsible for showing, day after day, that a radiosurgery machine still delivers the dose where the plan says. Use of the technique has grown in at least one large patient group: in the US National Cancer Database, the share of irradiated brain-metastasis patients who received stereotactic radiosurgery rose from 8 % in 2004 to 54 % in 2020 [4]. That figure covers all radiosurgery machines, not robotic ones alone.

**Why it matters.** A professional-society safety paper states that a small error in locating the target in any one stereotactic treatment session risks undertreating parts of the tumour by 20 % or more [3].

**What the QA guidance gives, and what it leaves open.** The guidance for robotic radiosurgery is the 2011 task group report [1] and its 2025 addendum [2]. They set tolerances and intervals for the routine tests. For example, the monthly end-to-end test, a full rehearsal on a test object with films, must show the dose less than 0.95 mm from its planned place [2]. The points below show what that leaves open:

- The 2011 report says the daily checks give a broad check that cannot distinguish the source of a misalignment when they fail [1].
- It says there was no alternative way to check the pointing accuracy of individual beam positions quantitatively, and that the end-to-end test is "not sensitive enough" for that; in both reports the quantitative procedure needs a service engineer [1][2].
- We found no table in either report of which specific fault each test can detect.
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
- **A coverage analysis** that sweeps every fault through ten sizes, 100 simulated trials each, and records which test fails.
- **A fault classifier** with a model card, and **an optional assistant** that explains results.
- **A dashboard** that puts all of this behind sliders and one button.

Every figure in `docs/assets/` is regenerated by one command, `make figures`.

## How it works

1. **Build the machine.** Forward and inverse kinematics place the radiation source at each of 140 beam positions. Each error source perturbs the machine by a random amount drawn from its assumed spread.
2. **Find the target.** Two simulated X-ray cameras image four markers. The software estimates where the target is from the two views, including camera and image errors.
3. **Deliver the plan.** Each beam is re-aimed at the estimated target. A geometric dose model adds up the 140 beams and records the dose on two crossed films.
4. **Run the QA tests.** Five tests are computed on the same machine and compared with their published tolerances.
5. **Repeat many times.** A Monte Carlo study gives the spread of the end-to-end result (4000 simulated deliveries) and the error budget, with Sobol indices, a way to split the variance of a result among its inputs. A fault sweep (17 faults, ten sizes, 100 trials) gives the coverage matrix.
6. **Diagnose.** A "node survey" measures by how far the beam and the alignment laser miss at every beam position. A neural network reads the survey and names the fault, or a group of faults it cannot separate, or declines to answer. An optional language model explains the page in plain words.

## AI implementation

**The classifier (the AI centrepiece).**

- *Input.* One simulated node survey: at each of the 140 beam positions, the two components of the miss of the image-guided beam and of the alignment laser, plus one "stereo gap" per marker (how far the two cameras' lines of sight fail to meet). That is 564 numbers, with 0.1 mm of measurement noise added. The noise level is this project's assumption.
- *Classes.* Eighteen: "no fault" and the 17 faults.
- *Training.* 27,000 simulated surveys for training, 5,400 for validation, 9,000 held out for testing. Each is a machine drawn from the nominal error budget, plus one fault at 20 % to 100 % of its largest size. The model is a scikit-learn multilayer perceptron with two hidden layers (256 and 128 units), chosen among four candidates on the validation set.
- *Evaluation on the 9,000 held-out surveys* (95 % intervals in brackets): exact fault named in **83.3 % [82.5 to 84.1]**; fault or a member of its group named in **95.9 % [95.4 to 96.3]** (a group is a pair of faults that the network confuses, see below); right answer among the top two in 97.4 % [97.1 to 97.7].
- *Baselines.* Logistic regression: 13.8 %. Chance: 5.6 %. The same network without the stereo-gap inputs: 79.8 %. The linear baseline fails because most faults can occur with either sign, so the average survey of a fault class looks like "no fault". That makes it a weak yardstick: a linear model cannot see such faults by construction, so the distance from 13.8 % to 83.3 % overstates what the network adds over a simple model. A simple non-linear baseline is the fairer comparison, and none is in the numbers above.
- *What it cannot distinguish, and why.* Three pairs of faults are confused with each other: a shifted and a tilted radiation source; a shifted and a tilted single camera; a shift of both cameras and a constant bias in target finding. Within a pair the network picks the right member in 56 % to 63 % of cases, little better than the 50 % of a coin, so the dashboard reports the pair as a group. For the first and the third pair this is a limit of the measurement: the noise-free survey of either fault can be built from surveys of the other (the leftover is below one ten-billionth of a millimetre for signatures of 0.8 to 1.2 mm). That is necessary for two faults to be inseparable; it is not proof for every single case. For the single-camera pair the same calculation is not conclusive, and an independent check during review found that the stereo-gap inputs carry information on which of the two faults is present that this network does not use. That pair is a limit of this network. It has not been shown to be a limit of the measurement.
- *Abstention.* The classifier answers only when the probability of its top group reaches a threshold set on validation data, with a target of 99 % right among answered cases, fixed in advance. On the test set it answers 89.6 % of surveys and is right at group level in 98.9 % [98.7 to 99.1] of those, just under its target. The cost falls hardest on healthy machines: 37 % of fault-free surveys (187 of 500) get no answer.
- *In the dashboard.* A smaller version of the same model trains once at start-up (about 20 seconds on a ten-core laptop). On the same test set it reaches 81.7 % [80.9 to 82.5] exact and 94.4 % [93.9 to 94.8] at group level. It declines to answer more often than the full model: it answers 83.6 % [82.8 to 84.3] of the test surveys, against 89.6 %.

**The assistant (optional).** A language model (Anthropic's Claude, through the official Python SDK, model id `claude-opus-5-5`, streaming) explains the page to a reader who is not a physicist. It is grounded: it receives only the numbers shown on the page, as one JSON document, and is instructed to treat them as data, to add no numbers of its own, to give no clinical advice, and not to override the classifier. Its output is labelled on the page as generated text that may be wrong. It is off unless the user supplies an API key, and the simulator, the studies and the classifier do not depend on it.

## Responsible use of AI

- **Simulated data only, and said so.** The classifier is trained and tested on data from the same simulator. Its accuracy measures how well it has learnt the simulator, not how it would do on a real machine. The dashboard says so under the classifier's answer, and the model card says so in its first lines.
- **No leakage between sets.** Training, validation and test sets come from separate random streams; an automated test checks that no test row occurs elsewhere. Every choice (network, groups, threshold) was made on validation data.
- **A disclosed replication.** During development, the rule that groups confused faults was revised once after a test confusion matrix had been seen. We then froze the whole protocol and repeated the study on a new random seed. The reported numbers are from that repetition; they moved by 0.9, 0.4 and 0.1 points. The model card tells this story in full.
- **Unflattering numbers are reported.** When the classifier says "no fault", it is wrong in about one case in five (precision 80.9 %). Its stated probabilities between 50 % and 90 % are 5.5 to 13.4 points too high. It was trained on single faults from a fixed catalogue; a fault outside the catalogue would be given the name of a known one.
- **It says when it does not know.** It abstains below its threshold, reports a group when it cannot tell two faults apart, and the dashboard flags settings outside the range it was trained on.
- **Published guidance sets a higher bar than this project meets.** An AAPM task group report on computer-aided diagnosis in medical imaging states that most published machine-learning models for clinical decision support are not ready for clinical deployment and need rigorous validation first [15]; a commentary calls for acceptance testing, continuous monitoring and user training for AI tools [16]; ESTRO and AAPM have a joint guideline on developing, validating and reporting AI models in radiation therapy [17]. This classifier has had no acceptance test and no external validation.
- **The assistant is fenced in.** It is optional, sees only the page's numbers, is told to refuse clinical questions, and its text is labelled as generated.

## What makes it original

Stated only as far as our literature search supports it.

- The closest prior classifiers we found were trained on simulated patient-specific QA data for conventional delivery: planar dose measurements of intensity-modulated plans [7] and gamma maps for lung patients [8]. RadoTester trains on simulated machine-QA measurements of a generic robotic system.
- We found no published fault classifier for robotic radiosurgery machine QA, and no open-source end-to-end simulator combining robot kinematics, stereo X-ray locating, dose and routine QA tests. This is absence of evidence after targeted searches, not proof that none exists.
- Earlier simulation of geometric QA tests [9] and error-injection studies of QA systems [10][11] were done for conventional linear accelerators. For robotic systems, the work we verified is a detector-array test of beam-path constancy [12] and a dose simulation of pointing error in one delivery technique [13].
- Existing open-source QA software is documented as analysing images and data from QA equipment [14], and an open-source planning toolkit computes and optimises dose [19]. RadoTester simulates the delivery machine and its QA tests.
- The 2011 report says the daily checks cannot tell the source of a misalignment [1], and the risk-analysis task group notes the lack of hard data relating error size to its occurrence, severity and detectability scores [5]. The coverage matrix and the classifier address those two gaps, in simulation.
- The AI part is built to show its own limits: a replication on fresh data, groups of confused faults found on validation data and reported as groups, abstention, and a model card that states its weakest numbers plainly.

## Results

All results are findings of this model. None is a statement about a real machine.

- **Nominal accuracy.** With every error source at its assumed everyday size, 4000 simulated end-to-end tests give a mean offset of 0.19 mm and a 95th percentile of 0.36 mm; none exceeds the 0.95 mm tolerance. This is below published results, which the 2011 report puts at 0.3 to 0.7 mm for a well-calibrated system [1]. Each error size was anchored to a published component figure and nothing was tuned to the total, so the gap is itself a finding: the model leaves out real contributors such as the set-up of film and test object, the resolution of the planning images, the dose calculation and mechanical play.
- **Error budget.** Taken alone, the largest contributors to the end-to-end offset are the mounting of the radiation source (0.118 mm RMS), camera position (0.098 mm), joint angle sensors (0.094 mm) and camera tilt (0.094 mm). All sources together give 0.217 mm RMS. Each of these numbers is taken over 500 simulated deliveries; the tolerance of the test is 0.95 mm.
- **A fault that no single test catches in 95 % of trials.** A shift of one X-ray camera, at any size up to 3 mm, stays below our 95 % detection level in all five tests. At 3 mm the best single test fails in 89 % of trials. The mean displacement of the dose at that size is 1.8 mm (the end-to-end tolerance is 0.95 mm), but that mean is taken over all 100 trials, most of which a test catches. It is not the displacement in the trials that pass. The direction of the shift decides: some directions barely move the target estimate, and those are the shifts that pass.
- **Faults caught only once a year.** Thermal growth of the arm (from 21 K of warming) and an out-of-date arm calibration are detected only by the annual path verification. That result depends on a choice of this model: the test fails as soon as one beam position misses by 0.5 mm or more. In the 2025 addendum that per-position limit belongs to the preferred level, and the acceptable level is a root mean square below 0.5 mm alone [2]. In a one-off check outside the figures, 21 K of warming failed the test on 58 of 60 simulated machines with the per-position limit, and on none of the 60 when scored by the root mean square alone.
- **A fault the monthly tests pass.** Noisy target finding blurs the dose edge without moving its centre. The monthly end-to-end test and delivery QA pass at every size tried; only the daily two-beam check reaches the detection level, and only near the top of the range tried (the figure shows 1.6 mm of 2 mm; that cell sits on the 95 % line, 95 of 100 trials, and can move with other random draws).
- **Two tests see little.** Delivery QA at 2 %/2 mm reaches the detection level for one fault at one size only. The laser check sees only the two faults of the radiation source's mounting.
- **Shift against blur.** At equal size (2 mm), an error repeated on every beam moves the dose centre by 2.02 mm and leaves the edge width nearly unchanged (2.79 mm against 2.77 mm planned). An error that changes from beam to beam moves the centre by 0.09 mm and widens the edge to 3.11 mm. This reproduces, in the model, the published rule that systematic errors shift the dose and random errors blur it [18].
- **Classifier.** 83.3 % [82.5 to 84.1] exact and 95.9 % [95.4 to 96.3] at group level on 9,000 held-out simulated surveys, against 5.6 % for chance. Logistic regression reaches 13.8 %, but it is a weak yardstick (see "AI implementation"). Sensor faults on each joint, thermal growth, a changed arm segment and an out-of-date calibration are named with 96 % to 100 % recall.
- **Two negative results.** Accuracy saturates at about 8 measured beam positions out of 140. Choosing those positions with the model is no better than spreading them evenly.
- **No false alarms** in 100 fault-free trials per test. A count of 0 in 100 bounds the false-alarm rate only below about 3 % per test (95 % confidence).

## Challenges and what was learned

- **A pixel artefact in the blur metric.** The first version of the blur measurement read a pure shift of the dose as up to 0.06 mm of blur, an artefact of the film's pixel grid. An independent review caught it. The fix (sampling the dose profile through a smooth curve between pixels) changed a conclusion: camera errors, which had appeared to blur the dose, turned out not to, and the mounting of the radiation source now accounts for most of the blur variance (total-order Sobol index about 0.85). Lesson: have someone else try to break each metric with a case whose answer is known.
- **Faults that the network confuses.** Exact accuracy stays near 83 % for all four network sizes we tried (82.0 % to 83.4 % on validation data). Three pairs of faults are confused with each other. We changed the question from "which fault" to "which fault or group". For two of the pairs the signature analysis shows that the two faults span the same space of noise-free surveys, and for one of them, the shifted and the tilted radiation source, the model card names a measurement that would separate them: reading the beam axis at two distances. For the third pair, the shifted and the tilted single camera, a check during review showed that we had claimed too much: the survey carries information on which of the two is present, and the network does not use it. Lesson: a confusion matrix shows what a model mixes up, not what the data can separate.
- **Keeping the test set honest.** We revised the grouping rule after seeing a test result, which spends the test set. The remedy was to freeze the protocol and repeat everything on a new seed, then report both runs.
- **An abstention that never abstained.** At a 95 % target the classifier answered every survey. We raised the target to 99 % before the repeat run. It now declines often on healthy machines, which is an honest cost and is reported.
- **"Slips through" is weaker than "undetected".** At the sizes ranked in our blind-spot figure, the best test still fails in more than half of the trials for 13 of the 17 faults (the range is 8 % to 94 %). We print that percentage beside each bar and say "not reliably detected".
- **The simulated accuracy is better than published measurements.** We did not tune it. We list what the model leaves out.

## Limitations

- It is a simulation. The sizes of all error sources, the fault ranges and the survey noise are assumptions, anchored where possible to published component figures. They are not measurements of a machine.
- The dose model is geometric. It is not accurate enough for dosimetry.
- The arm and the room are generic. No conclusion about any specific commercial system is supported.
- The end-to-end number is measured from the planned dose's own centre, which differs from the published film method that measures from the target's geometric centre.
- One plan, one target, one camera geometry. The effect of a fault in the radiation source's mounting depends on details of this plan.
- The node survey that feeds the classifier is a hypothetical measurement, not a routine QA test.
- The classifier knows 17 single faults and nothing else, and has seen simulated data only.
- The assistant has been run only against a scripted stand-in for the language-model service. How well its instructions hold on real answers was not evaluated.
- The blind spots are hypotheses. They need checking against real QA records.

## What is next

- Check the blind-spot hypotheses against real QA records with a clinical partner: do the faults this model calls "not reliably detected" show up late in real logs?
- Add respiratory motion, which this version leaves out.
- Replace the assumed error budget with a measured one.
- Add measurements that could separate the confused pairs, for example reading the beam axis at two distances.
- Calibrate the classifier's stated probabilities.

## Built with

Python 3.11+, NumPy, SciPy, MuJoCo (3D scene and rendering), Matplotlib, Pillow, pydantic and PyYAML (typed configuration files), SALib (Sobol sensitivity analysis), scikit-learn (the classifier), Streamlit (the dashboard), the Anthropic Python SDK (the optional assistant). Development: uv, pytest, Hypothesis, Ruff, mypy in strict mode, GitHub Actions. More than 2,200 automated tests. MIT licence.

## How to run it

```bash
git clone -b SlayHacks https://github.com/AJAKsecretAgent/RadoTester.git
cd RadoTester
uv sync          # install (needs uv: https://docs.astral.sh/uv/)
make app         # open the dashboard; the classifier trains once, about 20 s
make figures     # regenerate every figure in docs/assets (about 9 minutes)
make test        # run the test suite (about 3 minutes on a ten-core laptop)
```

The assistant panel stays off unless the environment variable `ANTHROPIC_API_KEY` is set before `make app`. On Linux without a display, `make figures` needs `MUJOCO_GL=egl` for offscreen rendering, as set in `.github/workflows/ci.yml`.

## Links

- Source code and documentation: https://github.com/AJAKsecretAgent/RadoTester/tree/SlayHacks
- Model card of the classifier: https://github.com/AJAKsecretAgent/RadoTester/blob/SlayHacks/docs/model_card.md
- Demo video: (paste the link after upload)
- Working demo: the dashboard runs locally with `make app`; there is no hosted copy. The video shows it in use.

## Disclosure of AI assistance

AI coding assistance (Anthropic's Claude, through Claude Code) was used to write the code, the tests and the documentation of this project, under the author's direction. The independent reviews and checks mentioned in this text were made by separate AI reviewer agents, not by people. No medical physicist has reviewed the model or its results. The numbers printed on the figures can be regenerated with `make figures`, and the main classifier numbers with `uv run python -m radotester.diagnose.report configs`; the model card lists the few numbers that were computed from the same study by separate scripts. The literature statements were checked against the cited sources, some of them against the abstract only.

---

## One-paragraph version

RadoTester is an open-source simulation of a generic robotic radiosurgery machine: a six-joint arm, two X-ray cameras, a dose model and five routine quality-assurance tests with published tolerances. It injects 17 kinds of fault and maps which test catches which, how small and how soon. In this model, no single test catches a 3 mm shift of one X-ray camera in 95 % of trials; the best catches it in 89 %. A neural network trained on simulated measurements names the fault, or a pair it confuses, in 95.9 % (95 % interval 95.4 to 96.3) of 9,000 held-out simulated cases, and declines to answer when unsure. Research and teaching only; not clinical software.

## Three bullet version

- **What it is.** An open-source simulator of a generic robotic radiosurgery machine and five of its routine quality-assurance tests. It injects 17 faults and maps which test catches which, how small and how soon, and which faults are not reliably caught.
- **The AI.** A neural network trained on simulated measurements names the exact fault in 83.3 % [82.5 to 84.1] of 9,000 held-out simulated cases and the fault or its group of confused faults in 95.9 % [95.4 to 96.3], against 5.6 % for chance (95 % intervals in brackets). It abstains when unsure and ships with a model card. An optional language model explains results from the page's numbers only.
- **The honest part.** Simulation only, with assumed error sizes; not checked against a real machine; not clinical software. The blind spots it finds are hypotheses to test against real QA records.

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
