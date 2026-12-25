# Model card: fault classifier of the node survey

Every number on this page is a statement about this project's simulator. None
of it has been checked against a real machine.

## What it is for, and what it is not for

The classifier reads one simulated QA measurement, the node survey, and names
the most likely single fault behind it, out of the faults of this project's
catalogue. It is a research demonstration of how far such a measurement can
separate fault classes.

It is not clinical software. It has not been validated on any real machine,
it must not be used to decide whether a real machine may treat, and it is no
substitute for any QA test.

## Input

The node survey of all 140 nodes of the plan, in millimetres:

- at each node, the two components of the miss of the image-guided radiation
  beam from the centre of a ball target (it carries the errors of the arm, of
  the tool, of the imagers and of the registration);
- at each node, the two components of the miss of the alignment laser from a
  fixed point, without imaging (it carries the errors of the arm only);
- once per survey, the stereo gap of each of the four fiducials: the distance
  between the two back-projected X-ray lines of sight, averaged over the 140
  acquisitions of the survey.

That is 4 x 140 + 4 = 564 numbers. Normal noise with a standard deviation of
0.1 mm is added to every miss component. This noise level is this project's
assumption and is not taken from a publication.

## Classes

Eighteen: "no fault" and the seventeen faults of `configs/faults.yaml`
(encoder offset of each of the six joints, thermal growth of the links, length
change of one link, tool offset, tool tilt, stale path calibration, shift of
one imager, shift of both, tilt of one imager, tilt of both, registration
noise, registration bias).

## Data

All data are simulated by `radotester`. A sample is a machine drawn from the
nominal error budget of `configs/errors.yaml`, to which the fault of its class
is added at a magnitude drawn uniformly between 20 % and 100 % of the fault's
largest magnitude of interest in `configs/faults.yaml`, in a direction, sign
or on a camera drawn at random; then its survey.

Training and test data come from the same simulator. The reported accuracy
therefore measures how well the network has learnt the simulator. It does not
measure the gap between the simulator and a real machine, which is unknown.

Every draw descends from one root seed, 20261225 (`configs/diagnosis.yaml`).

| set | samples per class | samples |
| --- | --- | --- |
| training | 1500 | 27000 |
| validation | 300 | 5400 |
| test | 500 | 9000 |

## Split and safeguards against leakage

- The three sets are generated from three different children of one root seed
  sequence, and every sample from its own grandchildren, so no machine, no
  fault draw and no noise draw is shared between sets. A test checks the spawn
  keys and that no feature row, and no single number, of the test set occurs
  in another set.
- The scaler and the network are fitted on the training set only. Early
  stopping uses a tenth of the training set, held out by the fit itself.
- Everything that is chosen is chosen on the validation set: the network among
  its candidates, whether to read the stereo gaps, the groups of classes, the
  abstention threshold and the ranking of the nodes.
- The test set is used once per reported number and for nothing else. A test
  checks that a different test set leaves the fitted parameters, the groups
  and the threshold unchanged.

## How the reported run was made

The rule that merges classes into groups was revised once during development,
after a test confusion matrix had been seen: the first rule (each class of a
pair mistaken for the other in more than 15 % of its samples) became the
present one (more than 15 % of the samples of the pair are called its other
member). The protocol was then frozen as it stood: features, classes, data
generation, candidate list, selection on validation, the group rule with its
level, and every evaluation step. The whole study was repeated once with a
new root seed, so that its training, validation and test sets are draws that
no decision had seen. Every number in this card is from that repetition.

Two settings were changed for the repetition, both fixed before any result of
it existed: the root seed (20261224 became 20261225) and the abstention
target (0.95 became 0.99, because at 0.95 the classifier had answered every
survey and the abstention never acted). A third setting followed from the
frozen rule of selection: on the new validation set the best candidate
network is the third of the list, not the second as in the development run,
so the third is shipped. The repetition was first started with the second
still recorded in the configuration; that run was discarded, and because its
test numbers were seen they are stated here: 83.5 % [82.7 to 84.3] exact and
95.9 % [95.5 to 96.3] at group level.

For comparison, the headline numbers of the development run were: exact
accuracy 82.4 % [81.6 to 83.2], group-level accuracy 95.5 % [95.1 to 95.9],
top-two accuracy 97.3 %. In the repetition they are 83.3 % [82.5 to 84.1],
95.9 % [95.4 to 96.3] and 97.4 %: they moved by 0.9, 0.4 and 0.1 points. The
same three groups were found, and on the new validation set the first rule
gives these three groups too (the confusion rates within the pairs lie
between 28 % and 43 %, all other pairs below 5 % on average), so the
group-level accuracy of this run does not depend on which of the two rules is
used.

## Model

A scikit-learn pipeline: standardisation, then a multilayer perceptron with
ReLU units, the Adam optimiser, early stopping and a fixed `random_state`.
A fit runs for at most 200 epochs and stops once 10 epochs in a row have not
improved the score on the tenth of the training set that it holds out;
`random_state` is 0; everything else is scikit-learn's default. The shipped
fit stopped after 23 epochs.

| candidate (hidden layers, L2 penalty) | validation accuracy |
| --- | --- |
| (128), 1e-4 | 82.4 % |
| (256, 128), 1e-4 | 83.1 % |
| **(256, 128), 1e-2, shipped** | **83.4 %** |
| (512, 256), 1e-3 | 82.0 % |

The candidates lie within 1.4 points of each other, and a validation accuracy
is known to about +/- 1 point, so the choice among them matters little. The
shipped candidate is the one with the highest validation accuracy, as the
protocol states.

Ablation of the stereo gaps, same network: validation accuracy 83.4 % with
them and 80.1 % without; test accuracy 83.3 % [82.5 to 84.1] with them and
79.8 % [79.0 to 80.6] without. The shipped model reads them.

## Results on the test set

9000 simulated surveys; 95 % Wilson score intervals in brackets.

| model | accuracy | balanced accuracy | top-two accuracy |
| --- | --- | --- | --- |
| network (shipped) | 83.3 % [82.5 to 84.1] | 83.3 % | 97.4 % [97.1 to 97.7] |
| same network without the stereo gaps | 79.8 % [79.0 to 80.6] | 79.8 % | 93.3 % [92.7 to 93.8] |
| logistic regression | 13.8 % [13.1 to 14.5] | 13.8 % | 20.5 % [19.6 to 21.3] |
| majority class | 5.6 % [5.1 to 6.0] | 5.6 % | 11.1 % [10.5 to 11.8] |

The classes are equally frequent, so the majority class is chance. The
logistic regression is weak because most faults occur with either sign or in
any direction: the mean survey of such a class is the same as that of "no
fault", and a linear model has nothing to separate them with.

Naming the fault or another member of its group (see below): 95.9 % [95.4 to
96.3].

| class | recall | precision |
| --- | --- | --- |
| no fault | 91.4 % [88.6 to 93.6] | 80.9 % [77.4 to 83.9] |
| encoder offset, joint 1 | 99.8 % [98.9 to 100.0] | 100.0 % [99.2 to 100.0] |
| encoder offset, joint 2 | 100.0 % [99.2 to 100.0] | 99.8 % [98.9 to 100.0] |
| encoder offset, joint 3 | 100.0 % [99.2 to 100.0] | 99.8 % [98.9 to 100.0] |
| encoder offset, joint 4 | 100.0 % [99.2 to 100.0] | 99.6 % [98.6 to 99.9] |
| encoder offset, joint 5 | 100.0 % [99.2 to 100.0] | 99.4 % [98.3 to 99.8] |
| encoder offset, joint 6 | 100.0 % [99.2 to 100.0] | 99.8 % [98.9 to 100.0] |
| thermal growth of the links | 99.6 % [98.6 to 99.9] | 98.8 % [97.4 to 99.5] |
| length change of one link | 99.8 % [98.9 to 100.0] | 99.0 % [97.7 to 99.6] |
| tool offset | 56.4 % [52.0 to 60.7] | 56.9 % [52.5 to 61.1] |
| tool tilt | 51.6 % [47.2 to 56.0] | 51.4 % [47.0 to 55.7] |
| stale path calibration | 96.4 % [94.4 to 97.7] | 99.4 % [98.2 to 99.8] |
| shift of one imager | 59.6 % [55.2 to 63.8] | 51.6 % [47.5 to 55.6] |
| shift of both imagers | 62.8 % [58.5 to 66.9] | 58.0 % [53.8 to 62.1] |
| tilt of one imager | 49.4 % [45.0 to 53.8] | 59.5 % [54.7 to 64.1] |
| tilt of both imagers | 91.0 % [88.2 to 93.2] | 93.2 % [90.7 to 95.1] |
| registration noise | 88.2 % [85.1 to 90.7] | 100.0 % [99.1 to 100.0] |
| registration bias | 53.6 % [49.2 to 57.9] | 56.5 % [52.0 to 60.9] |

The precision of "no fault" is the weakest number of the table for a QA
tool: 80.9 % [77.4 to 83.9]. Of the 565 test surveys called "no fault", 108
(19 %) have a fault: registration noise in 36, a tool tilt in 29, a shift of
one imager in 14, a tool offset in 14, a registration bias in 7, a tilt of
one imager in 5, thermal growth in 2 and a stale path calibration in 1.
Among the surveys that the classifier answers (see Abstention), 339 are
called "no fault" and 303 of them have none: 89.4 % [85.6 to 92.2].

### Fault size

Fault classes only, every node measured.

| fault size (share of largest magnitude) | exact fault named | fault or its group named |
| --- | --- | --- |
| 20 to 40 % | 76.8 % [75.0 to 78.6] | 91.1 % [89.8 to 92.2] |
| 40 to 60 % | 84.9 % [83.3 to 86.3] | 96.8 % [96.0 to 97.5] |
| 60 to 80 % | 84.8 % [83.2 to 86.2] | 98.0 % [97.3 to 98.5] |
| 80 to 100 % | 84.9 % [83.3 to 86.4] | 98.6 % [98.0 to 99.1] |

### Number of nodes measured

One network refitted per choice of nodes; exact-class test accuracy. "Even" is
farthest-point selection on the beam directions, "ranked" keeps the nodes with
the highest permutation importance in the full model on the validation set,
"random" is the mean of three draws.

| nodes | even | ranked | random (range of the draws) |
| --- | --- | --- | --- |
| 1 | 47.8 % [46.7 to 48.8] | 47.9 % [46.8 to 48.9] | 52.9 % (52.5 to 53.7) |
| 2 | 75.7 % [74.8 to 76.6] | 74.4 % [73.5 to 75.3] | 69.5 % (59.2 to 76.9) |
| 4 | 82.8 % [82.0 to 83.5] | 83.3 % [82.5 to 84.1] | 81.9 % (80.8 to 82.8) |
| 8 | 83.4 % [82.6 to 84.1] | 83.7 % [82.9 to 84.4] | 82.9 % (82.6 to 83.2) |
| 16 | 83.7 % [83.0 to 84.5] | 84.2 % [83.4 to 84.9] | 83.9 % (83.6 to 84.1) |
| 32 | 84.0 % [83.2 to 84.7] | 83.6 % [82.9 to 84.4] | 83.8 % (83.5 to 84.3) |
| 64 | 83.7 % [82.9 to 84.4] | 83.8 % [83.0 to 84.5] | 83.5 % (83.4 to 83.7) |
| 140 (all) | 83.3 % [82.5 to 84.1] | 83.3 % [82.5 to 84.1] | 83.3 % |

Three plain findings.

- **The accuracy saturates at a small number of nodes: about eight in this
  run.** From 8 nodes on, every way of choosing them gives between 82.9 % and
  84.2 % (single random draws 82.6 % to 84.3 %), within one point of the
  83.3 % of all 140 nodes. Four evenly spread nodes already give 82.8 %; two
  give 75.7 %.
- **Ranking the nodes with the model gives no benefit over spreading them
  evenly.** Ranked minus even is +0.1, -1.3, +0.5, +0.3, +0.4, -0.3 and +0.1
  points at 1, 2, 4, 8, 16, 32 and 64 nodes, against intervals of about
  +/- 0.8 points on each number. From eight nodes on a random choice is
  within one point of both. With a single node, each of the three random
  nodes drawn did better (52.5 % to 53.7 %) than the evenly chosen and the
  top-ranked node (47.8 % and 47.9 %).
- **Measuring all 140 nodes is no better than measuring 8 to 64.** The
  all-node model reaches 83.3 %, the models with 8 to 64 nodes 82.9 % to
  84.2 %; the differences are inside the intervals. In the development run
  the all-node model was one to two points below those models; this run does
  not show that. The shipped model reads all nodes because the dashboard
  measures all of them.

### Calibration

Expected calibration error of the largest class probability, ten bins: 0.035.

The stated probabilities are overconfident in the middle range. For 2950 of
the 9000 test surveys (33 %) the largest class probability lies between 0.5
and 0.9, and there it is 5.5 to 13.4 points higher than the share of surveys
whose fault was named rightly:

| largest class probability | stated (mean) | observed accuracy | surveys |
| --- | --- | --- | --- |
| 0.3 to 0.4 | 36.0 % | 22.9 % | 83 |
| 0.4 to 0.5 | 45.6 % | 37.6 % | 226 |
| 0.5 to 0.6 | 54.8 % | 49.3 % | 952 |
| 0.6 to 0.7 | 64.8 % | 56.5 % | 871 |
| 0.7 to 0.8 | 74.6 % | 61.2 % | 668 |
| 0.8 to 0.9 | 84.6 % | 76.0 % | 459 |
| 0.9 to 1.0 | 99.5 % | 99.0 % | 5729 |

The 12 surveys below 0.3 are too few for a rate. Only at the top, where 64 %
of the surveys lie, do the stated probabilities match what was observed.

## Groups of classes that the survey cannot tell apart

Found on the validation set; three groups. For each, the noise-free survey of
an otherwise perfect machine with the fault at its largest magnitude was
computed for 24 random ways the fault can occur, and the signatures of one
fault were fitted, in least squares, by linear combinations of the signatures
of the other.

| fault explained | from signatures of | residual (RMS) | signature (RMS) |
| --- | --- | --- | --- |
| tool offset | tool tilt | 2.1e-14 mm | 1.00 mm |
| tool tilt | tool offset | 2.2e-14 mm | 0.80 mm |
| shift of one imager | tilt of one imager | 7.6e-11 mm | 0.62 mm |
| tilt of one imager | shift of one imager | 4.9e-11 mm | 1.06 mm |
| shift of both imagers | registration bias | 1.5e-13 mm | 1.22 mm |
| registration bias | shift of both imagers | 1.4e-13 mm | 0.81 mm |

All three are limits of the measurement, not of the classifier:

- **Tool offset and tool tilt.** The survey records where each beam axis
  passes the target, at one distance from the source. A tilt of the radiation
  axis about the source moves that point sideways by the same amount at every
  node, in the beam's own frame, exactly as a sideways offset of the source
  does. Telling them apart needs the beam axis measured at two distances. A
  known limit applies to everything said about tool faults here: the plan
  fixes each beam's axis but not the roll of the tool about it, so how a tool
  fault appears in room coordinates depends on the rolls that the planner's
  inverse kinematics happened to choose, and the tool signatures are specific
  to this plan.
- **Shift of both imagers and registration bias.** Each displaces the
  estimated target by one constant vector and leaves the two lines of sight
  consistent, so the stereo gap stays closed. No measurement made relative to
  the target that the same imaging system has localised can separate them.
- **Shift of one imager and tilt of one imager.** A small tilt of a camera
  about its X-ray source moves its line of sight sideways at the target, as a
  shift of that camera does; both displace the estimated target and open the
  stereo gap in the same patterns. The signatures differ in size at the
  largest magnitudes (0.62 mm against 1.06 mm), which is a handle the
  network has.

A residual of zero shows that the two faults span the same space of noise-free
surveys. That is necessary for them to be indistinguishable; it does not
prove it for every single occurrence, since sizes and constraints still
differ.

The test set shows that the equivalence is indeed only partial, for the
one-imager pair and for the other two alike. Among the test surveys of a pair
for which the network names one of its two members, it names the right one in

- 56.5 % [53.3 to 59.6] of 956 surveys for tool offset and tool tilt,
- 59.5 % [56.3 to 62.6] of 916 for shift and tilt of one imager,
- 62.9 % [59.8 to 66.0] of 925 for shift of both imagers and registration
  bias,

against 50 % for a coin. The survey therefore carries a little information on
which member of a pair is present, and about as little in each pair. It may
come from the different sizes that the catalogue gives the two faults of a
pair rather than from a difference in kind; this was not examined. In the
development run the network named "shift of one imager" for most surveys of
either one-imager fault (recall 70.0 % and 28.4 %); in this run it does not
(59.6 % and 49.4 %).

Two equivalences that might have been expected were not found. An encoder
offset of the last joint is not confused with a tool fault (recall 100.0 %):
in this arm the beam axis is perpendicular to the axis of joint 6, so that
offset swings the beam and the laser alike. A tilt of both imagers is not
confused with a shift of both (recall 91.0 %): the same rotation of two
cameras about their own, different sources is not a common motion, and it
opens the stereo gap.

## Abstention

The classifier answers when the summed probability of the group of its most
probable class reaches a threshold. The threshold is the smallest for which
at least 99 % of the answered validation samples are put in the right group;
the target of 99 % was fixed before the run. The validation set reaches it
at a threshold of 0.916, where 89.0 % of the validation surveys are answered
and 4757 of those 4805 answers (99.0 %) are in the right group.

On the test set at that threshold the classifier answers 89.6 % [88.9 to
90.2] of the surveys and puts 98.9 % [98.7 to 99.1] of them in the right
group: 7975 of 8061, which is 0.07 points short of the target, with the
target inside the interval. Without abstention the group-level accuracy is
95.9 %.

The abstention falls unevenly on the classes. It leaves unanswered 37.4 % of
the test surveys without a fault (187 of 500), 21.0 % to 26.8 % of those with
registration noise, registration bias or a fault of one imager, 15.4 % of
those with a shift or a tilt of both imagers, at most 7.4 % of those with a
tool, link, thermal or path-calibration fault, and at most 1.0 % of those
with an encoder offset. The classifier thus declines to answer for more than
a third of machines that have no fault.

## Known limits and failure modes

- **Small faults.** Below 40 % of the largest magnitude one fault in eleven
  (8.9 %) is put in the wrong group. Faults below 20 % were never shown to
  the network.
- **"No fault" is wrong in one case in five.** Its precision is 80.9 % over
  all surveys and 89.4 % over those the classifier answers; and more than a
  third of the fault-free surveys are not answered at all.
- **Faults outside the catalogue.** The network always names one of its
  eighteen classes. A fault it has never seen is given the name of a class
  it knows, possibly with high stated probability.
- **Two faults at once.** Every training sample has at most one fault. The
  behaviour for combinations was not evaluated.
- **Another error budget.** The background of every sample is the nominal
  budget of this project. A real machine whose ordinary errors are larger,
  smaller or differently distributed is outside the training distribution;
  the accuracy there is unknown, and "no fault" in particular is defined
  relative to this budget.
- **The measurement noise is assumed.** The 0.1 mm of noise per miss
  component is this project's assumption. More noise lowers every number.
- **The measurement itself is hypothetical.** A survey of the image-guided
  beam and of the laser at all 140 nodes is not a routine QA test.
- **Overconfidence.** Stated probabilities between 0.5 and 0.9 are 5.5 to
  13.4 points too high (see Calibration); a third of the surveys fall there.
- **Members of a group.** Within each of the three groups the network names
  the right member in 56 % to 63 % of the cases, little better than a coin;
  the name of a single member of a group should not be relied on.
- **One plan, one room.** The network is tied to the node set, the arm and
  the camera geometry of this configuration.
- **Reproducibility.** Every fit and every draw is seeded, and two runs on
  the same machine gave identical output. Bit-identical results across
  platforms, processors or library versions are not claimed.

## Regenerating the numbers

    uv run python -m radotester.diagnose.report configs

simulates the three data sets, fits every model and prints the numbers of
every table above except that of the calibration, with the headline numbers
(about one and a half to two minutes on ten cores). The settings are in
`configs/diagnosis.yaml`. A few numbers quoted in the text are not printed by
that command; they were computed from the same study and the same data sets:
the calibration bins and the counts of the confusion matrix (fields
`calibration` and `confusion` of the study), the number of epochs, the
validation numbers of the abstention, the unanswered share and the
"no fault" answers per class, the shares within the groups, and the numbers
of the dashboard's model below.

The dashboard trains a smaller model at start-up: the shipped candidate on
600 training and 150 validation samples per class, 15 s to 23 s on the shared
machine used here. On the same test set that model reaches 81.7 % [80.9 to
82.5], and 94.4 % [93.9 to 94.8] at group level, 1.6 and 1.5 points below
the full model. It finds the same three groups; its threshold is 0.913, at
which it answers 83.6 % [82.8 to 84.3] of the test surveys and puts 98.8 %
[98.5 to 99.0] of them in the right group.

## Related work

- Potter et al. trained neural networks on simulated measurements with errors
  and noise introduced, to detect and classify error sources in
  patient-specific IMRT QA, and reported fivefold overall accuracies of
  98.3 +/- 0.7 % and 95.6 +/- 1.5 % for their two networks. They write that
  such a tool "could be used in complement with the gamma analysis to
  potentially shift the IMRT QA paradigm from passive pass/fail analysis to
  active error detection and root cause identification". (Abstract read
  only.) Potter NJ, Mund K, Andreozzi JM, Li JG, Liu C, Yan G. Error detection
  and classification in patient-specific IMRT QA with dual neural networks.
  Med Phys 2020;47(10):4711-4720. doi:10.1002/mp.14416
- Wolfs et al. trained convolutional networks on gamma maps of simulated
  treatment errors and reported training/test accuracies of 99.5 %/96.1 %,
  92.5 %/86.8 % and 82.0 %/72.9 % for their three classification levels.
  (Abstract read only.) Wolfs CJA, Canters RAM, Verhaegen F. Identification
  of treatment error types for lung cancer patients using convolutional
  neural networks and EPID dosimetry. Radiother Oncol 2020;153:243-249.
  doi:10.1016/j.radonc.2020.09.048
- A review of machine learning in radiotherapy QA lists machine-QA studies
  and states that they "showed that machine learning techniques can give
  physicists insights into past QA data and to predict potential machine
  failures". Chan MF, Witztum A, Valdes G. Integration of AI and Machine
  Learning in Radiotherapy QA. Front Artif Intell 2020;3:577620.
  doi:10.3389/frai.2020.577620
- For robotic radiosurgery, Yang et al. describe a detector-array test of the
  constancy of the beam path of individual nodes and report: "All introduced
  systematic position errors range from 0.3 to 2 mm were detected
  successfully." The errors were introduced by shifting the alignment centre
  of the phantom, not by perturbing the robot. Yang B, Wong WKR, et al. A novel method for monitoring the
  constancy of beam path accuracy in CyberKnife. J Appl Clin Med Phys
  2019;20(5):109-119. doi:10.1002/acm2.12585
- The literature search behind this project found no published fault
  classifier for the machine QA of robotic radiosurgery. That is absence of
  evidence, not proof that none exists.

Those accuracies come from other tasks, data and class definitions and cannot
be compared with the numbers on this page.

## Good practice that a real tool would have to meet

- AAPM Task Group 273: "most of these machine learning models are not ready
  for clinical deployment. It is of paramount importance to ensure that a
  clinical decision support tool undergoes proper training and rigorous
  validation of its generalizability and robustness before adoption for
  patient care in the clinic." (Abstract read only; the report concerns
  computer-aided diagnosis in medical imaging.) Hadjiiski L, Cha K, Chan HP,
  et al. AAPM task group report 273: Recommendations on best practices for AI
  and machine learning for computer-aided diagnosis in medical imaging. Med
  Phys 2023;50(2):e1-e24. doi:10.1002/mp.16188
- A joint ESTRO and AAPM guideline on the development, clinical validation
  and reporting of AI models in radiation therapy formulates 19 statements;
  its topics include training, validation and testing of model parameters and
  model quality assurance after updates. (Abstract read only.) Hurkmans C,
  Bibault JE, Brock KK, et al. A joint ESTRO and AAPM guideline for
  development, clinical validation and reporting of artificial intelligence
  models in radiation therapy. Radiother Oncol 2024;197:110345.
  doi:10.1016/j.radonc.2024.110345
- Vandewinckele et al. put the emphasis "on the commissioning, implementation
  and case-specific and routine QA of AI models needed for a methodical
  introduction in clinical practice". (Abstract read only.) Vandewinckele L,
  Claessens M, Dinkla A, et al. Overview of artificial intelligence-based
  applications in radiotherapy: Recommendations for implementation and
  quality assurance. Radiother Oncol 2020;153:55-66.
  doi:10.1016/j.radonc.2020.09.008
- Mahmood et al. call for quality assurance of AI tools with "(1) acceptance
  testing (AT) before clinical use, (2) continuous QC monitoring, and (3)
  adequate user training", and warn: "Even AI tools that received regulatory
  clearance for clinical use may underperform when deployed in new clinical
  settings due to poor generalization or off-label use." Mahmood U,
  Shukla-Dave A, Chan HP, et al. Artificial intelligence in medicine:
  mitigating risks and maximizing benefits via quality assurance, quality
  control, and acceptance testing. BJR Artif Intell 2024;1(1):ubae003.
  doi:10.1093/bjrai/ubae003

Against these, this classifier has had no acceptance test, no external
validation and no monitoring: it has only been tested on held-out data from
the simulator that trained it.
