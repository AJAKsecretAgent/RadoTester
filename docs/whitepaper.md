# RadoTester: which machine faults slip through routine QA in robotic radiosurgery

*A simulation study of a generic robotic radiosurgery machine, five routine QA tests and a fault classifier.*

**Research simulation, not clinical software.** Every result below is a statement about this model, not about any real machine or patient. Figures taken from publications are cited as such.

## Abstract

Robotic radiosurgery delivers many narrow beams that must cross at a small target, so its QA tests have sub-millimetre tolerances. A test says pass or fail, not what is wrong, and little is known about which faults pass which tests. RadoTester is an open-source Python simulator of a generic six-joint arm that carries a radiation source to 140 planned beam positions (nodes), with two X-ray cameras that locate the target. It models five routine QA tests with the tolerances of the 2025 task group addendum [1]. Seventeen faults were put, at ten sizes each, on simulated machines drawn from an error budget. In this model 15 of 17 faults are caught by their designed test at the 95 % level; the shift and the tilt of one camera are not. A small neural network names the exact fault in 83.3 % [82.5 to 84.1] of 9000 held-out simulated surveys.

## 1 Problem

In robotic radiosurgery a linear accelerator (linac) is carried by a robot arm to fixed nodes, and two X-ray cameras locate the target so that each beam can be aimed at it [1, 2]. An error in locating the target in one session risks under-treating parts of the tumour by 20 % or more [3]. Clinics therefore run scheduled tests with published tolerances. In the end-to-end test a phantom with film inside is treated like a patient, and the centre of the dose must lie less than 0.95 mm from the centre of the target [1, 2].

Each test reports pass or fail. The 2011 task group report notes that the daily checks cannot distinguish the source of a misalignment [2], and a risk-analysis report notes the lack of hard data that relate the size of an error to its occurrence, severity and detectability [4]. The open question is concrete: which faults slip through which tests, from what size, and what dose error goes unnoticed? A second question follows: can a model name the fault from a richer measurement?

I found no open-source simulator that combines robot kinematics, stereo X-ray locating, dose and the routine QA tests, and no published fault classifier for the machine QA of robotic radiosurgery: absence of evidence, not proof. Open-source tools exist for QA image analysis [5] and dose calculation [6]. The closest classifiers I know of were trained on simulated patient-specific QA data for conventional delivery [15, 16].

## 2 System

The simulator is a forward model from machine errors to delivered dose. Every assumption is held as YAML in `configs/`, each value with a comment that names its source.

```mermaid
flowchart LR
    A[Error budget and fault] --> B[Arm kinematics and path calibration]
    A --> C[Two X-ray cameras and registration]
    B --> D[140 delivered beams]
    C --> D
    D --> E[Dose on two virtual films]
    D --> F[Node survey]
    D --> H[Five QA tests]
    E --> H
    E --> G[End-to-end offset and edge width]
    F --> I[Fault classifier]
```

**Kinematics.** A generic six-joint arm in the modified Denavit-Hartenberg convention visits 140 nodes at a source-to-target distance of 800 mm. Arm errors (encoder offsets, link geometry) move both the alignment laser and the beam. Tool errors (offset and tilt of the linac on its mount) move the beam only. Path calibration is done with the laser, so it removes an arm error that has not changed since calibration and never a tool error.

**Imaging and registration.** Two pinhole X-ray cameras image four fiducials in the phantom. The fiducials are triangulated, and a least-squares rigid fit to their known layout gives the target pose, to which each beam is re-aimed before its node.

**Dose and virtual film.** Each beam is a circular 30 mm field with a penumbra and attenuation. The dose is summed on two orthogonal films and in a 15 mm radius ball target. There is no scatter, tissue heterogeneity or dose error.

**End-to-end metric.** On each film the offset is the centroid of the delivered dose above the 70 % isodose level minus that of the planned dose; the total is the length of the three-dimensional offset. The blur is the distance between the 80 % and 50 % dose levels (2.77 mm in the plan). Target coverage is the share of the target at or above its planned dose level.

## 3 The QA test models and tolerances

The tolerances and schedules are those of the 2025 addendum [1]; the day counts are this project's conversion of daily, monthly, quarterly and annual.

| Test | Interval | What the model measures | Tolerance | Source |
|---|---|---|---|---|
| Daily ball-target check | 1 day | Miss of two beams aimed at a ball, from two nodes of the plan | < 0.95 mm from baseline | [1]; the 2011 report gives < 1 mm [2] |
| Static end-to-end test | 30 days | Offset of the dose centre on two films | < 0.95 mm | [1, 2] |
| Laser-to-radiation coincidence | 91 days | Distance between alignment laser and beam at 80 cm, at one node | < 0.5 mm preferred, < 1.0 mm acceptable | [1] |
| Path verification | 365 days | Miss of the laser at every node, without imaging | each node < 0.5 mm; RMS < 0.3 mm preferred, < 0.5 mm acceptable | [1]; the pass rule is this project's choice |
| Delivery QA | 30 days | Gamma analysis of delivered against planned films [13] | 2 %/2 mm, > 90 % of points pass | [1] |

The model fails path verification when any node misses by 0.5 mm or more or the RMS reaches 0.5 mm. The addendum's acceptable tier is the RMS alone [1], so this rule is the stricter one.

## 4 Methods

### 4.1 Error budget and Monte Carlo

The error budget gives the standard deviation of seven independent, zero-mean error sources of a machine in working order: encoder offsets, link geometry, tool pose, camera tilt, camera shift, detector noise and registration noise. No publication reports these directly, so each is an assumption, set so that its simulated component matches a published measurement or sits inside a tolerance. Arm pointing after calibration matches 0.1 ± 0.04 mm [7]; X-ray locating matches 0.2 mm and 0.2° [8]; the laser-to-beam offset, about 0.2 mm RMS, sits inside the recommended 0.5 mm at 80 cm [1]. Nothing was tuned to an end-to-end result. Contributions were measured with 500 deliveries per source and 500 with all sources, the offset distribution with 4000 deliveries, and Sobol indices with SALib on 4608 deliveries with bootstrap 95 % intervals.

### 4.2 Coverage study

Each of the 17 faults is put, at ten evenly spaced sizes, on simulated machines drawn from the error budget; each trial has its own machine, noise and way the fault occurs. All five tests run on the same 100 machines (paired trials), so it is known which occurrences pass the whole suite. The three film-free tests run on 400 more, giving 500 trials against 100 for the two film tests. The root seed is 0.

A test detects a fault at a size when it fails in at least 95 % of its trials, a level that is this project's choice. Each share carries a 95 % Wilson score interval, and an entry is marked undecided when that interval contains 95 %. With 500 trials a test is shown to reach the level from 485 failures and to stay below it up to 465.

### 4.3 Classifier

The classifier reads the node survey. At each of the 140 nodes it records the two components of the miss of the image-guided beam and of the alignment laser; once per survey it adds the stereo gap of each of the four fiducials. That gives 564 numbers, with an assumed noise of 0.1 mm per miss component. Such a survey is not a routine QA test; a detector-array test of beam-path constancy has been published for a robotic system [14].

There are 18 classes: "no fault" and the 17 faults, each at 20 to 100 % of its largest size on a machine drawn from the budget. The 27,000 training, 5,400 validation and 9,000 test surveys come from separate seed branches and share no machine, fault or noise draw. The network is a scikit-learn multilayer perceptron with hidden layers of 256 and 128 units, chosen among four candidates on validation data. Baselines are a logistic regression on the numbers and their absolute values, a linear one, and chance.

After development the protocol was frozen and the study repeated on a new root seed, 20261225, with the abstention target raised from 95 % to 99 % before any new result existed. Pairs of classes are joined when more than 15 % of the pair's validation samples are called by the other name. The classifier answers only when the summed probability of its best pair reaches 0.916, the smallest threshold at which at least 99 % of answered validation samples are in the right pair.

## 5 Results

### 5.1 Error budget

With all sources active the simulated RMS end-to-end offset is 0.217 mm, against 0.209 mm as the root sum of squares. Single sources range from 0.007 mm (detector noise) to 0.118 mm (tool error), and the tool error has the largest total Sobol share of the offset (about 0.5) and the blur (about 0.85). Over 4000 simulated deliveries the offset has a mean of 0.19 mm and a 95th percentile of 0.36 mm; none exceeds 0.95 mm. **This is lower than published measurements**: 0.3 to 0.7 mm [2], 0.29 ± 0.10 to 0.53 ± 0.16 mm [7], and 0.40 ± 0.18 to 0.55 ± 0.20 mm over more than 200 film tests [9]. The likely reason, not tested, is that real tests include film, phantom set-up, planning and dose calculation errors that the model leaves out.

A systematic error moves the dose; a random one blurs it [10, 11, 12]. A simulated 2 mm error in the target estimate, the same for every beam, moves the dose centre by 2.02 mm with an edge of 2.79 mm. Drawn anew per beam, it moves the centre by 0.09 mm and widens the edge to 3.11 mm, which a test that reads the dose centre does not see.

### 5.2 What the tests catch

![Coverage matrix of 17 faults against the five QA tests. Each cell gives the smallest fault size that the test fails in at least 95 % of its trials (500 for the three film-free tests, 100 for the two film tests), or, hatched, the largest share of trials it fails where it stays below 95 % over the whole range. An asterisk marks undecided entries. A last column gives the days to detection at the largest size: 1 for most faults, 30 for the encoder offset of joint 3, 365 for thermal growth of the links, and below 95 % for the shift and the tilt of one imager. Rows are coloured by error source.](assets/coverage_matrix.png)

*Figure 1. Simulated coverage matrix (shipped run, seed 0). The row "stale path calibration" is drawn in the colour whose key says "joint encoder offset", because the fault catalogue groups it with the encoder offsets.*

Without a fault no test failed: 0 of 500 runs for each film-free test (false-alarm rate below 0.8 %) and 0 of 100 for each film test (below 3.7 %).

| Simulated finding | Numbers of the shipped run |
|---|---|
| The shift and the tilt of one camera are the only faults for which no test reaches 95 % at the largest size | The daily check catches a 3 mm shift of one camera in about nine of ten occurrences (457 of 500 trials; 88.9 % [88.1 to 89.7] of 6000 trials in an independent check). A 2 mrad tilt of one camera fails the daily check in 94.4 % of 500 trials (undecided) |
| Thermal growth of the links is caught only by the annual path verification | From 21 to 24 K (95.6 % of 500 trials at 21 K, undecided; 100 % at 24 K), and only under the per-node limit: by the RMS alone the test fails in 11 of 500 trials at 21 K |
| A stale path calibration is caught by path verification from 0.2 of its full size | The daily check reaches 95 % only at the full size (95.8 % of 500, undecided); the end-to-end test fails in 94 of 100 trials at most (undecided) |
| Registration noise blurs the dose and passes both film tests at every size tried | At 1.4 mm it widens the dose edge by 0.47 mm and shifts the centre by 0.30 mm. The daily check fails in 92.2 % of 500 trials at 1.6 mm, 94.6 % at 1.8 mm and 96.2 % at 2.0 mm, so whether it reaches the 95 % level within the range is not decided |
| Delivery QA at 2 %/2 mm reaches the level in one cell | Encoder offset of joint 1 at 2 mrad (99 of 100 trials, undecided) |
| The laser test fails only for the two tool faults | The end-to-end test catches these in 67 and 47 of 100 trials at the largest size |

On machines at the error budget, 15 of 17 faults are caught by their designed test at the 95 % level. Registration noise is among the 15 on an entry that the shipped run leaves undecided (481 of 500 trials at 2 mm; 6000 independent trials gave 96.4 %). With 100 trials the 95 % interval of a share of 95 % runs from 89 to 98 %, so a film-test cell can move by two steps or more where a curve is flat.

### 5.3 Dose impact of what passes all tests

![Three panels for each of the 17 faults, taken at the largest size at which no single test fails in 95 % of its trials. Left: how many of 100 paired trials pass all five tests, from 4 for registration noise at 1.8 mm to 92 for an encoder offset of joint 1 at 0.2 mrad; hatched bars mark the shift and the tilt of one imager, taken at the end of their range. Middle: the dose shift in those trials, mean and largest, none above the dashed 0.95 mm tolerance. Right: their loss of target coverage, mean and largest, with the mean of all 100 trials printed in grey. Rows are coloured by error source.](assets/undetected_faults.png)

*Figure 2. Simulated occurrences that pass all five tests. Stale path calibration is again drawn in the colour of the joint encoder offsets.*

Each fault is taken at the largest size at which no single test reaches 95 % (there the best single test fails in 6.8 % to 94.6 % of its trials), and only paired trials that pass all five tests are kept. Their dose shift stays below 0.95 mm by construction, since the end-to-end test measures it. Their simulated loss of target coverage is under one point on average and a few points at most in a single occurrence (shipped run: 0.48 points on average and 1.10 at most; an independent check with 300 trials: 0.8 and 3.0). These are sample values from few trials, not bounds.

Averaging over all occurrences overstates what goes unnoticed. A tilt of both cameras at 1.2 mrad loses 5.20 points of coverage on average over all 100 paired trials, but 0.15 points on average and 0.46 at most in the 10 that pass all five tests. A caught occurrence still goes unnoticed until its test next runs.

### 5.4 Classifier

| On 9000 held-out simulated surveys | Result | 95 % interval |
|---|---|---|
| Exact fault named | 83.3 % | 82.5 to 84.1 |
| Fault or the other member of its confused pair | 95.9 % | 95.4 to 96.3 |
| Right fault among the top two | 97.4 % | 97.1 to 97.7 |
| Same network without the stereo gaps | 79.8 % | 79.0 to 80.6 |
| Baseline: logistic regression on numbers and absolute values | 71.5 % | 70.6 to 72.4 |
| Linear logistic regression | 13.8 % | 13.1 to 14.5 |
| Chance, 18 equal classes | 5.6 % | 5.1 to 6.0 |
| With abstention: surveys answered | 89.6 % | 88.9 to 90.2 |
| With abstention: right pair among the answers | 98.9 % | 98.7 to 99.1 |
| With abstention: fault-free surveys left unanswered | 37.4 % | 33.3 to 41.7 |
| "No fault" answers that are right | 80.9 % | 77.4 to 83.9 |
| Exact fault named, faults at 20 to 40 % of largest size | 76.8 % | 75.0 to 78.6 |

The network adds 11.8 points over the logistic regression on numbers and absolute values. The linear model fails because most faults occur with either sign and change the spread of a survey, not its mean; no stronger baseline was run. Stated probabilities between 0.5 and 0.9 are 5.5 to 13.4 points too high. Accuracy saturates at about 8 nodes, and choosing nodes with the model is no better than spreading them evenly.

![Confusion matrix of the fault classifier on 9000 simulated test surveys, 18 classes. The diagonal is 96 to 100 % for encoder offsets, thermal growth, link length and stale calibration. Three outlined two-by-two blocks mark the pairs that are confused with each other. Exact fault named in 83.3 %, fault or its group in 95.9 %.](assets/diagnosis_confusion.png)

*Figure 3. Simulated confusion matrix of the classifier, with the three confused pairs outlined.*

| Confused pair (right member named, of 1000 test surveys; a coin gives 50 %) | Equivalent in kind in this survey | Network | One threshold on survey size | Boosted trees on the gap pattern |
|---|---|---|---|---|
| Tool offset, tool tilt | yes | 56.6 % | 59.2 % | 47.6 % |
| Shift of both cameras, registration bias | yes | 63.4 % | 68.7 % | 51.0 % |
| Shift of one camera, tilt of one camera | no | 59.7 % [56.6 to 62.7] | 58.9 % | 76.0 % [73.3 to 78.5] |

The survey sees each beam at one distance from the source, so a tilt about the source and a sideways offset of it look alike. A shift of both cameras and a registration bias each displace the target estimate by one constant vector and leave the cameras in agreement. The one-camera pair is a limit of this network, not of the survey: the two faults open the stereo gaps in different patterns, which boosted trees use and the network does not. Counting that pair's confusions as errors turns 95.9 % into 91.7 %.

## 6 Validation

| Check | Result |
|---|---|
| Style and strict type checks | Clean on 137 files and on 80 source files |
| Test suite | 2,393 tests passed on Python 3.12 (3 minutes 48 seconds on the last run) and on Python 3.11 in a fresh clone, both on 25 December 2026 while the recording script was still in the repository. It has been kept out since, so a fresh clone now runs 2,375 tests and skips its 18. Linux is untested |
| Zero error | Offset of 3 × 10⁻¹³ mm (bound 10⁻⁶ mm), also with the phantom 7 mm and 2 to 3° off its plan |
| Rigid shift | Shifts of up to 2 mm read back to about 0.02 mm (bound 0.025 mm) |
| Quadrature | 0.217 mm for all sources against 0.209 mm root sum of squares |
| Independent reference code | Agreement to 2.4 × 10⁻¹¹ mm on the beams and 2 × 10⁻¹³ mm on offset and blur |
| Other seeds | No false alarm in 6000 film-free trials or 300 paired trials; in the 6000 trials no entry reported as decided crossed 95 % |
| Determinism | Seeded runs bit-identical for any number of workers; two builds of all 11 figures on 25 December 2026 byte-identical (macOS, Python 3.12) |

The reviewer that wrote its own reference code found that the blur metric read a pure shift as up to 0.06 mm of blur; after the fix the plan reads 2.77 mm, not 2.82 mm. Three independent audits (classifier, coverage, key handling and security) then overturned five things. The ranking of unnoticed harm had averaged over caught occurrences. Two coverage results sat on the 95 % threshold and did not hold with other seeds, which led to 500 film-free trials and the undecided marks. All three confused pairs had been called indistinguishable. The only baseline was a linear model. The dashboard listened on every network interface. Each fix was checked by a second agent. The classifier audit recomputed the study and found no leakage. After the freeze and repeat, headline numbers moved by 0.9 points or less; a discarded first run on the new seed (83.5 % exact, 95.9 % for the pairs) is reported because its test results were seen.

## 7 Limitations

- **The error sizes are assumptions.** The budget, fault ranges, survey noise and the 95 % level are this project's choices, marked `TODO(verify)` in `configs/`.
- **The model is geometric and generic.** No scatter, heterogeneity, dose error or target motion; the arm is no vendor's and the imaging geometry is illustrative.
- **The simulated end-to-end offset is lower than published measurements**, so real contributors are missing.
- **The end-to-end metric** measures from the planned dose's own centre, not the target's geometric centre, and cannot read a dose displaced by more than about 20 mm.
- **Coverage is one fault at a time**, and what passes all five tests rests on 100 paired trials.
- **The classifier knows only its simulator.** It names one of 18 classes even for an unseen fault, never saw two faults at once, and is tied to one plan and one room.
- **Machine faults are one part of the risk**; many errors are failures of workflow and process [4].

## 8 Use of AI

I designed the system: the problem, the three-layer architecture, the domain models, the QA tolerances from the task group reports, the studies and the acceptance checks of section 6. I implemented it against that design with an AI coding assistant (Claude Code), and had the results audited independently by automated reviewers, whose corrections are described in section 6. No medical physicist has reviewed the work.

The dashboard's optional assistant explains the page in everyday words. Each question sends one request to the Anthropic API, which the SDK repeats up to twice after a temporary failure, with model `claude-opus-5-5` and at most 8000 tokens per answer. It sends the page's results as JSON, the question and the conversation, but no file path, user name or host name. Its instructions forbid clinical advice and other numbers, and state that the classifier reads the node survey, not the test results.

The assistant was run against the real service 13 times on 25 December 2026: one test request, then two rounds of six recordings for the explorer. The first round was discarded because most answers said the classifier reads the test results; the project's own instructions had described it that way, and were corrected. A reviewer agent found the numbers in the six recorded answers correct, and five wrong or unsupported statements in four of them, shown as reviewer's notes. This shows that the assistant works; it is not an evaluation. Published guidance asks far more of clinical AI [17, 18], and this classifier has had no such validation.

## 9 Future work

- **Gravity sag of the arm**: joint and link deflection under the arm's own weight, not modelled yet. It would add a pose-dependent error source and needs a full rerun of the budget, coverage and classifier studies.
- **Validation against real QA records**: per-node pointing, daily and end-to-end results over time, and service events with known causes.
- **Review by a medical physicist** of the test models, tolerances, budget and conclusions.
- **Missing end-to-end contributors**: film and phantom set-up, planning resolution and dose calculation.
- **Separating the confused pairs**: the stereo-gap pattern for the one-camera pair, and the beam axis read at two distances for the tool pair.
- **Stronger baselines, two faults at once, and a verified Linux run.**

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
