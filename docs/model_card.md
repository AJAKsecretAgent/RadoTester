# Model card: fault classifier of the node survey

Every number on this page is a statement about this project's simulator. None
of it has been checked against a real machine.

## What it is for, and what it is not for

The classifier reads one simulated QA measurement, the node survey, and names
the most likely single fault behind it, out of the faults of this project's
catalogue. It is a research demonstration of how far one network that reads
such a measurement separates fault classes. That is a lower bound on what
the measurement allows: for one pair of faults the survey holds more than
this network uses (see Groups).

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
gives these three groups too: within the three pairs each class is called
the other in 28.0 % to 43.3 % of its validation samples; for every other
pair of classes the mean of the two rates is at most 5.00 % (reached by
"no fault" and tool tilt, with 5.7 % and 4.3 %), and no single rate is above
8.0 %. The group-level accuracy of this run therefore does not depend on
which of the two rules is used.

After the run an independent audit recomputed the numbers of this run with
its own code, found them all reproduced, and found no leakage between the
three sets. It also found four statements of the first version of this card
misleading. They are corrected in this version, and no number of the study
was changed:

- the pair of one-imager faults was called a limit of the measurement; it is
  a limit of this network (see Groups);
- the network was compared with a linear regression only, which cannot work
  on this problem; a simple non-linear baseline is now in the table (see
  Results);
- the table of signature residuals was read as showing equivalence; it is
  necessary and not sufficient evidence (see Groups);
- the numbers of the abstention were those of the full model only; the
  smaller model that the dashboard trains is clearly weaker on fault-free
  machines (see its section).

What was added to the study for this (the second regression, the gap probe,
the conditioning of the signature fits and their controls, the evaluation of
the dashboard's model) was added after the test set had been seen. None of
it takes part in a choice: the network, its selection, the group rule, the
groups and the abstention threshold are those of the frozen run, and the
report command prints every earlier line unchanged.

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
| logistic regression on the numbers and their absolute values | 71.5 % [70.6 to 72.4] | 71.5 % | 82.5 % [81.7 to 83.2] |
| logistic regression on the numbers alone (linear) | 13.8 % [13.1 to 14.5] | 13.8 % | 20.5 % [19.6 to 21.3] |
| majority class | 5.6 % [5.1 to 6.0] | 5.6 % | 11.1 % [10.5 to 11.8] |

**What the network adds is measured against the second regression, not the
linear one.** A logistic regression that is given every number of the survey
followed by its absolute value, otherwise fitted exactly like the linear one
(same training set, same standardisation, same solver and limit), names the
exact fault in 71.5 % of the test surveys. The network reaches 83.3 %: 11.8
points more, with intervals that do not overlap, and 97.4 % against 82.5 %
in top-two accuracy. That is the size of the network's advantage over a
simple model in this study.

The linear regression at 13.8 % is in the table as an explanation and not as
a yardstick. Most faults occur with either sign or in any direction, so the
mean survey of such a class is the same as that of "no fault": the fault
changes the spread of the numbers, not their mean, and a model that is
linear in the numbers has nothing to separate the classes with. Giving the
same model the sizes of the numbers lifts it from 13.8 % to 71.5 %. Comparing
the network with 13.8 % would overstate what it adds. Both regressions
stopped by themselves, without a convergence warning, well before the limit
of 1000 iterations: after 280 iterations for the linear one and 861 for the
other as this package fits them, and after 276 and 867 when a separate
short script fits the same two models on the same rows. The two fits differ
only in how the rows lie in memory, which changes the round-off of the
solver. The accuracies agree to the precision printed here: 1242 of the 9000
test surveys are named rightly by the linear one either way, and 6435
(package) and 6432 (script) by the other, both 71.5 %. The report command
does not print the count. The classes are equally frequent, so the majority
class is chance.

Naming the fault or the other member of a pair that this network confuses
with it (the "group" of the fault, see below): 95.9 % [95.4 to 96.3], 8628
of 9000. This is accuracy up to the three pairs that this network confuses.
It is not accuracy up to what the survey can separate: for one of the three
pairs the survey does hold the information (see Groups). Of the 8628
surveys, 371 are a fault of one imager that was given the name of the other
one-imager fault; counting those as wrong gives 8257 of 9000, 91.7 %.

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

## Groups: pairs of faults that this network confuses

A group is formed by a frozen, empirical rule on the validation set: two
classes are joined when the shipped network calls more than 15 % of the
samples of the pair by the name of the other class of the pair. A group
therefore says what this network confuses. It does not say that the survey
cannot separate the two faults, and an earlier version of this card was wrong
to present all three groups as limits of the measurement. Three pairs are
formed. Two of them are equivalent in kind in this survey; the third is not.

| pair | equivalent in kind in this survey | network made to choose between the two | one threshold on the size of the survey | boosted trees on the pattern of the stereo gaps |
| --- | --- | --- | --- | --- |
| tool offset / tool tilt | yes | 56.6 % [53.5 to 59.6] | 59.2 % [56.1 to 62.2] | 47.6 % [44.5 to 50.7] |
| shift of both imagers / registration bias | yes | 63.4 % [60.4 to 66.3] | 68.7 % [65.8 to 71.5] | 51.0 % [47.9 to 54.1] |
| shift of one imager / tilt of one imager | no | 59.7 % [56.6 to 62.7] | 58.9 % [55.8 to 61.9] | 76.0 % [73.3 to 78.5] |

Each number is the share of the 1000 test surveys of the pair (500 per
fault) for which the right member of the pair is named; a coin gives 50 %.

- *Network made to choose*: the member of the pair to which the shipped
  network gives the higher probability.
- *One threshold on size*: a single threshold on one number, the root mean
  square over the nodes of the beam miss less the laser miss. The threshold
  is set on the 3000 training surveys of the pair by a decision tree of depth
  one with the Gini criterion (scikit-learn's default). This is a separate
  check made for this card with a short script; the report command does not
  print it. The column depends a little on how the threshold is set. An
  independent verifier of this card took instead the threshold with the best
  accuracy on the same training surveys and found 60.9 % [57.8 to 63.9],
  69.6 % [66.7 to 72.4] and 62.2 % [59.2 to 65.2] for the three pairs, in
  the order of the table. That is again a separate check that the report
  command does not print, made with a script that is not in this repository.
  Nothing said below changes with it: the threshold still does as well as
  the network or better in the first two pairs, and it stays far below the
  76.0 % of the boosted trees in the third.
- *Boosted trees on the gap pattern*: scikit-learn's histogram-based
  gradient boosting with its default settings, trained on the 3000 training
  surveys of the pair and given four numbers only, the stereo gaps less
  their mean. The report command prints it ("gap probe"). It is a check, not
  a shipped model, and it takes part in no choice.

**Tool offset and tool tilt; shift of both imagers and registration bias.**
These two pairs are equivalent in kind in this survey, for the reasons given
below the next table. What the network has within them is the size of the
fault: the catalogue gives the two members of a pair different size ranges
(signatures of 1.00 mm against 0.80 mm, and 1.22 mm against 0.81 mm, at the
largest magnitudes). A single threshold on the size of the survey does as
well as the network or better (59.2 % and 68.7 % against 56.6 % and 63.4 %),
and the gap pattern is no better than a coin (47.6 % and 51.0 %). If the
size of the signature were known exactly, the size ranges alone would allow
62.5 % and about 71 % (arithmetic from the uniform ranges of 20 % to 100 %
and the four signature sizes). An independent audit of this study simulated
both pairs again with the size ranges matched and found pair accuracies of
48.7 % to 50.2 % (three results per pair). That simulation is the auditor's;
it is not part of this repository's report command and was not repeated
here.

**Shift of one imager and tilt of one imager.** This pair is confused by
this network, but the survey can separate it in principle. Boosted trees on
the pattern of the four stereo gaps name the right member in 76.0 % of the
1000 test surveys, against 59.7 % for the network, and the difference is one
of kind and not of size, since a threshold on size gives 58.9 %.

The threshold by itself would not settle that, because the pattern of the
gaps also grows with the fault: its amplitude (the norm of the four
numbers, one number per survey) gives 68.4 % [65.5 to 71.2] with the same
kind of trees. An independent verifier of this card therefore divided the
four numbers by the size of the miss (the root mean square of the threshold
column), so that the scale of the fault largely cancels. The gap pattern
then still names the right member in 71.4 % [68.5 to 74.1] of the 1000 test
surveys, against 59.6 % [56.5 to 62.6] for the same trees given the size of
the miss alone. The probe therefore does not measure size alone: with the
scale removed it stays well above the coin and above the size, and those
two intervals do not overlap. A part of its 76.0 % may still be size. These
three numbers of the verifier are a separate check on the study's own rows
that the report command does not print; the script is not in this
repository.

The audit made the same check as the probe on these rows with boosted trees
of its own and reports 77.6 % [74.9 to 80.1]; how its trees were set is not
recorded here, and its interval overlaps that of the 76.0 %
[73.3 to 78.5]. In its own simulation with the sizes matched it
reports 75.4 % [73.9 to 76.9] where a threshold on size gave 49.6 %. Neither
of the audit's numbers was reproduced here. The audit also notes what
this rests on: differences between the four gaps of 0.01 mm to 0.03 mm,
against a gap noise of about 0.009 mm in this simulator. That noise follows
from the detector noise of the error budget, whose size is this project's
assumption, so how separable the pair would be on a real machine is not
known. Why the network does not use the gap pattern was not examined; a
feature or a pair classifier that does is listed under future work.

### Signatures: necessary evidence, not sufficient

For each pair, the noise-free survey of an otherwise perfect machine with the
fault at its largest magnitude was computed for 24 random ways the fault can
occur, and the signatures of one fault were fitted, in least squares, by
linear combinations of the signatures of the other. Nothing is truncated
beyond numpy's default cutoff, which drops singular values below about
1.3e-13 of the largest (machine precision times the 564 numbers of a
survey).

| fault explained | from signatures of | residual (RMS) | signature (RMS) | largest weight of the fit | singular values that the fit used, relative to the largest |
| --- | --- | --- | --- | --- | --- |
| tool offset | tool tilt | 2.1e-14 mm | 1.00 mm | 0.199 | 1, 0.75, 3.4e-13 |
| tool tilt | tool offset | 2.2e-14 mm | 0.80 mm | 0.168 | 1, 0.88, 2.7e-13 |
| shift of one imager | tilt of one imager | 7.6e-11 mm | 0.62 mm | 190 | 1, 0.62, 0.47, 0.25, 1.1e-3, 6.3e-4, 1.1e-6, 1.3e-13 |
| tilt of one imager | shift of one imager | 4.9e-11 mm | 1.06 mm | 697 | 1, 0.85, 0.80, 0.38, 2.9e-3, 1.7e-6, 9.7e-7, 3.2e-13, 1.5e-13, 1.3e-13 |
| shift of both imagers | registration bias | 1.5e-13 mm | 1.22 mm | 0.376 | 1, 0.77, 0.67, 2.9e-13 |
| registration bias | shift of both imagers | 1.4e-13 mm | 0.81 mm | 0.14 | 1, 0.87, 0.72, 1.9e-13 |

A residual near zero shows that the signatures of one fault lie in the space
spanned by those of the other. That is necessary for two faults to be
indistinguishable. It is not sufficient, and the table must not be read as
proof of equivalence, for two reasons that the numbers show.

- *Conditioning.* For the tool pair and for the pair of both imagers and
  registration bias the fit is well conditioned: two and three directions of
  order one carry it (the last value listed is round-off just above the
  cutoff) and no weight exceeds 0.376. For the one-imager pair the residual
  is near zero only because the fit is ill conditioned: it also uses
  directions from about three hundred to a million times weaker than the
  strongest, with weights of up to 190 and 697 (the last values listed in
  those two rows are again round-off near the cutoff). Such a fit writes the
  signatures of one fault as large, nearly cancelling combinations of
  signatures of the other. It does not show that one occurrence of the
  first fault looks like one occurrence of the second, and the boosted
  trees of the first table tell the two apart in three cases out of four.
  When the fit is cut off at one thousandth of the largest singular value,
  it keeps five directions and no weight exceeds 0.56, and the residuals are
  1.4e-3 mm of 0.62 mm and 1.8e-3 mm of 1.06 mm: small, and not zero. For the
  other two pairs the same cut-off leaves the residuals below 3e-13 mm. (This
  cut-off fit is a separate check made with a short script; the report
  command does not print it.)
- *Pairs that pass the same test and are told apart.* The report command
  applies the same fit to every ordered pair of faults that are not in one
  group. Nine such pairs are fitted at least as closely, relative to the
  size of the signature, as the worst-fitted pair inside a group; five of
  them with weights of at most 1.21. The network tells the two faults of
  every one of these pairs apart: the largest test confusion between them
  is 5.0 %.
  Two examples: thermal growth of the links from the length change of one
  link (residual 1.0e-13 mm of 0.40 mm, largest weight 0.1; the two are
  confused in 0.0 % and 0.2 % of their test surveys), and a tilt of both
  imagers from a shift of one imager (1.0e-13 mm of 1.72 mm, largest weight
  1.21; 1.6 % and 0.4 %). A fit may combine signatures with weights and
  signs that no single fault of the other class produces.

The statements about the three pairs therefore rest on the pair checks of
the first table, on the audit and on these geometric arguments:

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
  shift of that camera does, and both displace the estimated target and open
  the stereo gap. They do not open it in the same pattern over the four
  fiducials: that pattern is what the boosted trees separate the two by. The
  geometry behind the difference was not worked out here.

Counted as in the first version of this card, on the test surveys of a pair
for which the network's answer is one of its two members, the network names
the right member in

- 56.5 % [53.3 to 59.6] of 956 surveys for tool offset and tool tilt,
- 59.5 % [56.3 to 62.6] of 916 for shift and tilt of one imager,
- 62.9 % [59.8 to 66.0] of 925 for shift of both imagers and registration
  bias,

against 50 % for a coin. For the first and the third pair this is the size
of the fault at work, as shown above. For the one-imager pair it is well
below what the survey allows. In the development run the network named
"shift of one imager" for most surveys of either one-imager fault (recall
70.0 % and 28.4 %); in this run it does not (59.6 % and 49.4 %).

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

## The smaller model that the dashboard trains

The dashboard does not load the model evaluated above. At start-up it trains
the shipped candidate on fewer simulated surveys: 600 training and 150
validation samples per class (10800 and 2700 surveys). On the shared machine
used here that took 15 s to 23 s when the dashboard was built and 13 s in
one run made for this revision. The fit stops after 25 epochs. The report
command scores that model on the same 9000 test surveys, which it has never
seen:

| | full model | dashboard's model |
| --- | --- | --- |
| exact fault named | 83.3 % [82.5 to 84.1] | 81.7 % [80.9 to 82.5] |
| fault or the other member of its pair named | 95.9 % [95.4 to 96.3] | 94.4 % [93.9 to 94.8] |
| abstention threshold | 0.916 | 0.913 |
| test surveys answered | 89.6 % [88.9 to 90.2] | 83.6 % [82.8 to 84.3] |
| right pair among the answered | 98.9 % [98.7 to 99.1] | 98.8 % [98.5 to 99.0] |
| fault-free surveys left unanswered | 37.4 % [33.3 to 41.7], 187 of 500 | 64.6 % [60.3 to 68.7], 323 of 500 |
| "no fault" answers that are right, all surveys | 80.9 % [77.4 to 83.9], 457 of 565 | 75.0 % [71.4 to 78.3], 456 of 608 |
| "no fault" answers that are right, answered surveys | 89.4 % [85.6 to 92.2], 303 of 339 | 84.8 % [79.2 to 89.1], 173 of 204 |

The dashboard's model finds the same three pairs. It is 1.6 and 1.5 points
below the full model in the two accuracies, and it is clearly worse on
machines without a fault: **it leaves about two thirds of the fault-free
test surveys unanswered (64.6 %)**, against 37.4 % for the full model, and
one in four of its "no fault" answers is wrong. It also declines to answer
43.8 % of the surveys with a registration bias, 36.8 % of those with
registration noise, 22.2 % to 33.4 % of those with an imager fault, 6.0 % to
10.6 % of those with a tool, thermal or path-calibration fault, 2.0 % of
those with a length change of one link and at most 2.8 % of those with an
encoder offset. A user of the dashboard meets this model, not the full one.

## Known limits and failure modes

- **Small faults.** Below 40 % of the largest magnitude one fault in eleven
  (8.9 %) is put in the wrong group. Faults below 20 % were never shown to
  the network.
- **"No fault" is wrong in one case in five.** Its precision is 80.9 % over
  all surveys and 89.4 % over those the classifier answers; and more than a
  third of the fault-free surveys are not answered at all. The dashboard's
  smaller model is worse on all three counts: 75.0 %, 84.8 % and about two
  thirds (see the section above).
- **The advantage over a simple model is 11.8 points.** A logistic
  regression on the numbers and their absolute values reaches 71.5 %; the
  network reaches 83.3 %. The distance to the linear regression (13.8 %)
  says that the problem is not linear, not that the network is strong. No
  stronger baseline, such as boosted trees on the whole survey, was run on
  the eighteen-class problem.
- **Group-level accuracy is relative to this network.** The 95.9 % counts
  as right every confusion within the three pairs that this network
  confuses. The pairs come from an empirical rule on the network's own
  validation errors. For two pairs the survey holds nothing that separates
  the members in kind; for the one-imager pair it does, so 95.9 % must not
  be read as accuracy up to what is physically indistinguishable. Counting
  the confusions within the one-imager pair as wrong gives 91.7 %.
- **Members of a pair.** Within each of the three pairs the network names
  the right member in 56 % to 63 % of the cases, little better than a coin;
  the name of a single member of a pair should not be relied on. For the
  one-imager pair this is a weakness of this network and not of the survey:
  boosted trees on the pattern of the stereo gaps reach 76.0 %.
- **The signature table proves no equivalence.** A near-zero residual is
  necessary and not sufficient, the fit of the one-imager pair is ill
  conditioned, and nine pairs of faults that the network tells apart pass
  the same test (see Groups).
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
- **One plan, one room.** The network is tied to the node set, the arm and
  the camera geometry of this configuration.
- **Three random draws share one stream.** The shuffle behind the ranking of
  the nodes, the random choices of nodes and the draws of the fault
  signatures each start at the beginning of the same random stream (the
  fourth child of the root seed), because the code builds a new generator
  from that child for each of them. The three are therefore not independent
  of each other. Each is a proper draw on its own, each reported number
  depends on one of them only (the "ranked" column on the shuffle, the
  "random" column on the node choices, the signature table on the signature
  draws), and the surveys they are scored on come from other seeds, so no
  single number is biased by this. The comparison of the "ranked" with the
  "random" column is made between two results that share the stream; no
  mechanism is known by which that would favour either, and it was not
  measured. The code was left as it is so that the numbers stay those of
  the frozen run.
- **Reproducibility.** Every fit and every draw is seeded, and two runs on
  the same machine gave identical output. Bit-identical results across
  platforms, processors or library versions are not claimed.

## Future work

- **A feature or a second stage for the one-imager pair.** The pattern of
  the four stereo gaps separates a shift from a tilt of one imager in about
  three cases out of four, and the network does not use it. Giving the
  network that pattern explicitly (the gaps less their mean, or their
  ratios), or a pair classifier that is asked when the network names a
  one-imager fault, should be tried under the same frozen protocol on new
  seeds, together with its sensitivity to the assumed detector noise.
- **A measurement that separates the tool pair.** Reading the beam axis at
  two distances from the source would tell a tool offset from a tool tilt;
  the survey of this project reads it at one.
- **Stronger baselines** on the full problem, and a larger training set for
  the dashboard's model, whose abstention on fault-free machines is its
  weakest point.

## Regenerating the numbers

    uv run python -m radotester.diagnose.report configs

simulates the three data sets, fits every model and prints the numbers of
this card for the present study: every table (but for the column "one
threshold on the size of the survey", see below), the calibration bins, the
confusion of the pairs on the validation set, the conditioning of the
signature fits with the pairs across groups that pass the same test, the
gap probe, the validation numbers of the abstention, the unanswered share
per class, the "no fault" answers, the shares within the pairs, the number
of epochs, and the evaluation of the dashboard's model. The settings are in
`configs/diagnosis.yaml`.

Not printed by that command, and stated as such where they appear: the
numbers of the development run and of the discarded first repetition (they
need the earlier seed and settings), the check with one threshold on the
size of the survey and the arithmetic of the size ranges in the section on
groups (a short script on the same data sets), the signature fits cut off
at one thousandth of the largest singular value (a short script on the same
signatures), the iterations of the two regressions, the training time of
the dashboard's model, the two checks of the independent verifier in the
section on groups (the threshold with the best training accuracy, and the
gap pattern divided by the size of the miss), and everything quoted from the
independent audit.

Run time: before the additions of this revision the command took 1 min 25 s
on the ten-core machine used here, with 455 s of processor time. The
additions are one more regression, fitted beside the other models, the
signatures of all seventeen faults, the three gap probes, and the
dashboard's model with a second drawing of the test set. The four runs made
after the change took between 3 min 50 s and 5 min 10 s, with 755 s to 810 s
of processor time, but on a machine that other jobs were loading heavily at
the time (load averages of 23 to 225 on ten cores in the two runs where
they were recorded). Such a load
lengthens both times, so these runs do not measure the added time, which
was not measured on a quiet machine.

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
