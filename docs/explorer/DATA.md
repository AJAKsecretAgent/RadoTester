# Data of the explorer page

This folder holds a static page and, under `data/`, the numbers it shows.
The page adds no result of its own: every number is computed by the package,
from the files in `configs/` and the seeds they hold, and written here as JSON.
The page only turns the stored counts into percentages and interval bounds.

This is a research and teaching simulation of a generic robotic radiosurgery
machine. It is not clinical software, and no number here is a measurement of
a real machine.

## How the files are made

```
make explorer-data     # computes everything and writes docs/explorer/data/
make explorer          # serves docs/explorer/ at http://127.0.0.1:8765/
```

`make explorer-data` runs `scripts/export_explorer.py`. It runs the
classifier study, the scenarios, the coverage analysis and the error budget
study, prints the time each part took, and writes the files below. Its
settings are in `configs/explorer.yaml`; the settings of the studies are in
the configuration files of the studies themselves.

Two runs on the same computer write the same bytes. Every file is one line of
JSON with sorted keys. Every real number is rounded to 4 decimal places
(`float_decimals` in `meta.json`), with one exception stated below. No file
holds a time, a path or the name of a computer.

The page must be served over HTTP, because a browser does not let a page
opened from a file read other files. `make explorer` serves it to this
computer only.

## Conventions

- Lengths are in mm. A probability or a share is a fraction of one, not a per
  cent. The passing rate of the delivery QA test is the one value in per cent,
  and its entry says so in `unit`.
- A share that was counted is written as a *proportion*:
  `{"successes": int, "total": int, "value": float, "low": float, "high": float}`.
  `value` is `successes / total`, and `low` and `high` are the ends of its
  Wilson interval at the confidence level of the file. All three are `null`
  when `total` is 0.
- A fault is named by its key, for example `tool_offset`. The class of the
  classifier for a machine without a fault has the key `no_fault`.
- A QA test is named by its key: `ball_target`, `end_to_end`,
  `laser_coincidence`, `path_verification`, `delivery_qa`. Wherever a list has
  one entry per test, it is in this order, which is also the order of `tests`
  in `meta.json`.
- An error source is named by its key, in the order of `error_sources` in
  `meta.json`.
- Room frame: the origin is the planned target centre, +z points up, +y toward
  the head end of the couch, +x to the side.

## Files

| File | Holds |
| --- | --- |
| `data/meta.json` | Names, units, limits and sources of the tests, the faults and the error sources; the nodes; which classifier answers |
| `data/scenarios.json` | One machine without a fault and with every fault at every magnitude of the grid: end-to-end result, five QA tests, node survey, classifier answer; the stories |
| `data/films/<fault>.json`, `data/films/no_fault.json` | The dose films of the scenarios, one file per fault |
| `data/coverage.json` | The detection matrix of the coverage analysis and what slips through |
| `data/classifier.json` | The classifier study: accuracies with intervals, baselines, confusion matrix, node curves, calibration, abstention, statements of the model card |
| `data/budget.json` | The error budget: each source alone, Sobol indices, the end-to-end histogram, a systematic against a random error |
| `data/assistant_documents.json` | For each story, the results document that the assistant is given |
| `data/assistant_answers.json` | The recorded answers of the assistant; an empty list until they are recorded |

### `meta.json`

```
package            {name, version, summary}
introduction       text: what the simulator is, in everyday words
disclaimer         text: research simulation, not clinical software
seeds              {scenario, figure, coverage, classifier}
float_decimals     4
reports            [{name, citation}]   the two reports that the sources cite
interval_note      text: how the day counts were converted
tests              [5 x {key, label, explanation, tolerance, unit, passes,
                         interval_days, interval, settings, sources}]
faults             [17 x {key, label, explanation, technical, unit,
                          unit_wording, max_magnitude, magnitudes, source}]
no_fault           {key, label, explanation, technical}
error_sources      [7 x {key, label, explanation, nominal, values}]
nodes              {frame, count, source_to_target_mm, source_mm,
                    ball_target_nodes, laser_coincidence_node}
classifier_model   which model answers the scenarios, with its held-out numbers
```

- `tests[i].tolerance` is in `tests[i].unit` (`mm` or `%`). `passes` is
  `below` when a value strictly below the tolerance passes, and `above` for the
  delivery QA, whose passing rate must be strictly above it. `interval_days`
  is how often the test is run; `interval` says the same in words. `settings`
  is the section of the test in `configs/qa_tolerances.yaml` as it stands
  there; it also holds the preferred level of the two tests that have one
  (`preferred_mm` of the laser test, `preferred_rms_mm` of the path
  verification), which `within_preferred` of a reading refers to. `sources`
  are passages quoted from the comments of `configs/qa_tolerances.yaml`; the
  short names in them, such as "the 2025 report", are resolved by `reports`.
- `faults[i].magnitudes` holds 11 values in `faults[i].unit`: step 0 is zero
  and step 10 is `max_magnitude`. `label` and `explanation` are the everyday
  words of the dashboard, `technical` the name used in the package. `source`
  is the key of the error source that the fault belongs to. Of these the page
  prints the `label` only.
- `error_sources[i].values` is a list of `{quantity, value, unit}` with the
  nominal standard deviations in the unit shown; `nominal` is the same as one
  text.
- `nodes.source_mm` has shape (140, 3): the position of the radiation source
  at each node in the room frame. Every beam is aimed at the origin.
  `ball_target_nodes` are the indices of the two nodes of the ball-target
  test, `laser_coincidence_node` the index of the node of the laser test.
  The stage of the first view moves the radiation source through these 140
  positions; the order in which it visits them is its own, because the data
  give no treatment order.
- `classifier_model` holds `about`, `seed`, `class_count`, `set_sizes`
  (`train`, `validation`, `test`), `answer_threshold`, and the proportions
  `exact` (the class named is the injected one), `group` (the class named is
  in the group of the injected one), `top_two`, `answered`,
  `right_group_among_answered`, `no_fault_unanswered`, `no_fault_calls_right`
  and `no_fault_answers_right`. All were measured on held-out simulated
  surveys, the test set of `configs/diagnosis.yaml`.

### `scenarios.json`

```
about        the disclaimer
seed         the scenario seed
scheme       text: how the scenarios were made
end_to_end   {tolerance_mm, planned_blur_mm, blur_levels}
films        the film encoding (see the film files)
film_files   {"no_fault": "films/no_fault.json", "<fault>": "films/<fault>.json"}
survey       {miss_step_mm, measurement_noise_mm, node_count, layout}
classifier   {about, model, answer_threshold, lower_fraction, groups}
stories      [{scenario, title, why}]
scenarios    [171 scenarios]
```

One machine is drawn from the nominal error budget with the scenario seed,
exactly as the dashboard draws its machine for that seed with every slider at
1. Every scenario is that machine with the same noise in its deliveries and
in its survey; only the fault and its magnitude differ. The direction or sign
that a fault leaves open is drawn from the seed and is the same at every
magnitude. This is one example machine. How often a result occurs over many
machines is what `coverage.json` says.

The scenarios are the machine without a fault, then every fault in the order
of `meta.json`, each at steps 1 to 10 of its grid. A scenario is:

```
id            "no_fault", or "<fault>-<step with two digits>": "tool_offset-05"
fault         key of the fault, or null
step          0 without a fault, otherwise 1 to 10
magnitude     in `unit`; equals meta faults[..].magnitudes[step]
unit          unit of the fault, or null
end_to_end    {readable, passed, total_mm, offset_mm, blur_mm, planned_blur_mm,
               blur_levels, tolerance_mm, problem, film_offsets_mm}
qa            [5 x {test, readable, passed, value, unit, tolerance,
                    within_preferred, rms_mm, rms_tolerance_mm, problem}]
failed_tests  keys of the tests that did not pass, in test order
survey        {beam, laser, stereo_gap_mm}, or null
classifier    {top, group, group_probability, abstains, injected, verdict,
               within_training_range}, or null
```

- `end_to_end.total_mm` is the distance between the centroid of the delivered
  and of the planned dose, read from the two films; it passes strictly below
  `tolerance_mm`. `offset_mm` is that offset as (x, y, z) in the room frame.
  `film_offsets_mm` gives, per film, its two in-plane components (along the u
  and the v axis of the film). `blur_mm` is the mean width of the dose
  fall-off between the two `blur_levels` (fractions of the largest dose on
  the film), and `planned_blur_mm` the same for the plan. When the films cannot
  be read, `readable` is false, the numbers are `null`, `problem` holds the
  simulator's reason, and the test counts as not passed.
- A reading in `qa` has its `value` and `tolerance` in `unit`. `passed` is
  false for a test that could not be read (`readable` false, `problem` set).
  `within_preferred`, `rms_mm` and `rms_tolerance_mm` are set only for the
  tests that have such a second limit, and are `null` otherwise. The readings
  are what the dashboard computes for the same settings.
- `survey.beam` and `survey.laser` each hold 280 whole numbers: for node 0 to
  139, the miss along the x and then the y axis of that beam's own source
  frame, both across the beam, in steps of `survey.miss_step_mm` (0.01 mm).
  Multiply by `miss_step_mm` for mm. `beam` is the miss of the image-guided
  radiation beam from the centre of a ball target, `laser` the miss of the
  alignment laser from a fixed point without imaging. Both include the
  measurement noise of the survey. `stereo_gap_mm` holds 4 values in mm, one
  per fiducial: the signed distance between its two X-ray lines of sight.
  These 564 numbers are what the classifier reads. The stage of the first
  view draws each delivered beam with its `beam` miss, 50 times larger.
- `classifier.top` holds the 3 most probable classes as
  `{key, probability}`, most probable first. `group` is the group of the
  first class: that class, then the classes that this network confuses with
  it. `group_probability` is the summed probability of the group. The
  classifier `abstains` when `group_probability` is below
  `classifier.answer_threshold` of the header. `injected` is the true class.
  `verdict` follows the rule of the dashboard: `no_answer` when it abstains,
  `right` when the first class is the injected one, `same_group` when the
  injected class is in the group of the first, and `wrong` otherwise.
  `within_training_range` is false at step 1: the classifier was trained on
  faults from `lower_fraction` (0.2) of the largest magnitude upward, and
  step 1 lies at 0.1.
- `classifier.groups` in the header lists the groups of more than one class.
  A group holds classes that this network confuses with each other. It is a
  statement about the network, not about what a survey could separate.
- A story names a scenario that shows one thing clearly, with a `title` and a
  sentence `why`. The export checks that each story's scenario still shows
  what `configs/explorer.yaml` says it shows, and stops if it does not. On
  the page the six stories are the five "Try" links and the option "Nothing
  broken" of the list of parts. The links carry short names of the page's own
  (`TRY_NAMES` in `js/view-break.js`) with `title` as their tooltip; `why` is
  not shown.

### Film files

`films/no_fault.json` and one `films/<fault>.json` per fault:

```
encoding    {planes, shape, pixel_mm, view_half_width_mm, film_half_width_mm,
             levels_per_unit, isodose_level, target_radius_mm, order}
fault       key of the fault, or null
planned     {axial, sagittal}            only in films/no_fault.json
scenarios   {"<scenario id>": {axial, sagittal} or null}
```

A film is base64 text of 61 x 61 bytes (`encoding.shape`), one byte per
pixel, row after row. A byte divided by `levels_per_unit` (200) is the dose
as a fraction of the largest planned dose in the target, so one count is
0.5 %. Rows run along the v axis of the film and columns along its u axis,
both from -30 mm to +30 mm in steps of 1 mm; draw row 0 at the bottom to have
+v point up. `encoding.planes` gives, per film, its `name`, its `u_axis` and
`v_axis` as unit vectors in the room frame, and `planned_centroid_uv_mm`, the
centroid of the planned dose above the isodose level on that film
(`isodose_level`, a fraction of the largest dose on the film;
`target_radius_mm` is the radius of the ball target). The axial
film has u = x and v = z, the sagittal film u = y and v = z. The films of the
simulator reach to 40 mm; the outer 10 mm, where the planned dose is at most
16 % of its largest value in the target, are not written. A scenario whose
delivery failed has `null` for its films.

The centroid of a delivered film, as the end-to-end test reads it, is
`planned_centroid_uv_mm` plus `end_to_end.film_offsets_mm` of the scenario.

### `coverage.json`

```
notes                    {detection, trials, undecided, days, slip}: texts
tests                    the 5 test keys
trial_counts             trials per test
paired_trial_count       trials in which all five tests ran on the same machine
interval_days            days between two runs of each test
detection_level          0.95
confidence_level         0.95
false_alarm              {count, rate, upper_bound}, one value per test
end_to_end_tolerance_mm
fault_free               dose effect of the machines without a fault
slip_order               fault keys, the largest undetected dose shift first
faults                   [17 x fault]
```

A fault is:

```
key, unit
magnitudes            11 values, step 0 is zero
failed                [11][5] trials in which the test failed or was unreadable
unreadable            [11][5] of those, the trials in which it was unreadable
probability           [11][5] failed / trials of the test
low, high             [11][5] Wilson interval of probability
passed_all            [11] paired trials in which all five tests passed
smallest_detectable   [5] smallest magnitude of the grid that the test detects, or null
highest_probability   [5] largest probability of the test over the grid
undecided             [5] whether the entry could change with other random draws
days_at_largest       days until the most frequent detecting test runs, or null
days_undecided        whether that number rests on an undecided entry
slip                  {magnitude, range_end, best_detection, passed_count,
                       passed, all_trials}
```

- A test detects a fault at a magnitude when `probability` is at least
  `detection_level`. Every trial is its own machine drawn from the nominal
  error budget.
- `slip` takes the fault at the largest magnitude of its grid at which no
  single test detects it (`magnitude`; `range_end` says whether that is the
  end of the grid, and `best_detection` is the largest probability of any
  test there). `passed` describes the `passed_count` paired trials that pass
  all five tests there, `all_trials` every paired trial. Each is a dose
  effect, or `null` when there is no such trial:
  `{delivery_count, shift_mm, largest_shift_mm, blur_rise_mm,
  coverage_loss_points, largest_coverage_loss_points, unreadable_count}`.
  `shift_mm`, `blur_rise_mm` and `coverage_loss_points` are means over the
  deliveries; the two `largest_*` values are the largest of this sample. They
  are sample values of this run, not bounds.
- `days_at_largest` is a delay until a test runs that detects the fault at
  its largest magnitude. It is not the longest time a fault can stay
  unnoticed. A fault that no test detects is "not reliably detected" by this
  suite at this size; it is not invisible.

### `classifier.json`

```
about, seed, confidence_level, set_sizes, reads_stereo_gaps, epochs
classes          [18 x {key, label, technical}], "no_fault" first
models           {network, network_other_stereo, logistic_absolute,
                  logistic_linear, majority}
group_accuracy   proportion
pairs            [3 x {classes, right_member, network_forced, gap_probe,
                       confused, group_accuracy_without}]
confusion        [18][18] counts: row = true class, column = class named
recall           [18] proportions
precision        [18] proportions
abstention       {threshold, target_accuracy, answered, right_group,
                  validation_answered, validation_right_group, unanswered,
                  no_fault_calls_right, no_fault_answers_right}
node_curve       {node_counts, even, ranked, random, random_low, random_high,
                  random_draw_count, chance}
by_fault_size    {fraction_edges, exact, group}
calibration      {expected_error, stated, observed, counts}
statements       [6 x {title, classes, text}]
```

- Everything is measured on the test set (9000 held-out simulated surveys,
  500 per class) unless its name says `validation`.
- A model entry is `{accuracy, balanced_accuracy, top_two}`; `accuracy` and
  `top_two` are proportions. `network` is the shipped network.
  `logistic_absolute` is logistic regression on the survey numbers and their
  absolute values: this is the baseline to compare the network with.
  `logistic_linear` is logistic regression on the numbers alone, `majority`
  always names one class, and `network_other_stereo` is the same network
  fitted with the other setting of `reads_stereo_gaps`.
- `group_accuracy` counts an answer as right when it names a class of the
  group of the true class. `pairs` are the groups of two classes. For each:
  `right_member` is the share of the test surveys of the pair, among those
  called a class of the pair, that are called their own class;
  `network_forced` is that share when the network must choose within the
  pair; `gap_probe` is that of boosted trees on the four stereo gaps;
  `confused` counts the test surveys of the pair called the other member; and
  `group_accuracy_without` is the group accuracy when those count as wrong.
- `abstention.unanswered` has one proportion per class: the share of its
  test surveys that the network does not answer. `answered` and `right_group`
  are over the whole test set at `threshold`, which was fixed on the
  validation set to reach `target_accuracy` there.
- `node_curve`: accuracy when only `node_counts[i]` nodes are measured: the
  nodes spread evenly (`even`), the nodes that the full model ranks highest
  (`ranked`), or nodes drawn at random (`random`, averaged over
  `random_draw_count` draws, with the smallest and the largest accuracy among
  the draws in `random_low` and `random_high`). The last count is the whole
  node set. `chance` is one in 18.
- `by_fault_size`: `exact` and `group` hold one proportion per bin of fault
  size, for the test surveys with a fault; the bins are bounded by
  `fraction_edges`, as fractions of the largest magnitude.
- `calibration`: the test surveys are sorted into 10 bins of equal width of
  the largest class probability, from zero to one. Per bin, `stated` is the
  mean of that probability, `observed` the share named right and `counts` the
  number of surveys; `expected_error` is the expected calibration error. A
  bin without a survey has 0 for `stated` and `observed`; check `counts`.
- `statements` are quoted from `docs/model_card.md`: what this network cannot
  tell apart, in the words of the model card. `classes` names the pair that a
  statement is about, and is empty for a statement about the classifier as a
  whole. The numbers inside the texts are those of the model card. The same
  quantities are in `pairs` and `group_accuracy`, computed by this export.

### `budget.json`

```
about, seed
alone                  {sample_count, sources, rms_mm, all_together_rms_mm,
                        root_sum_square_mm}
sobol                  {sources, evaluation_count, confidence_level, offset, blur}
histogram              {sample_count, bin_width_mm, edges_mm, counts, mean_mm,
                        sd_mm, median_mm, percentile_95_mm, tolerance_mm,
                        fraction_above, count_above}
systematic_vs_random   {magnitude_mm, bias_mm, film, blur_levels,
                        profile_start_mm, profile_step_mm, films, cases}
```

- `alone.rms_mm[i]` is the root mean square end-to-end offset when only
  source `i` acts; `all_together_rms_mm` when all act; `root_sum_square_mm`
  is the root of the sum of the squares of `rms_mm`.
- `sobol.offset` and `sobol.blur` each hold `first_order`,
  `first_order_conf`, `total_order` and `total_order_conf`, one value per
  source. A `*_conf` value is the half-width of the confidence interval of
  the index beside it. `offset` is for the end-to-end offset, `blur` for the
  blur of the dose.
- `histogram.counts[i]` is the number of deliveries whose total end-to-end
  offset lies between `edges_mm[i]` and `edges_mm[i + 1]`.
- `systematic_vs_random.cases` has `plan`, `systematic` and `random`: the
  plan without error, the same registration error at every node, and a
  registration error of the same size drawn afresh at every node. Each holds
  `shift_mm` (total end-to-end offset), `offset_mm` (x, y, z), `blur_mm`,
  `profile` (the dose, as a fraction of the largest planned dose, along the u
  axis of the film `film` through the target centre, starting at
  `profile_start_mm` in steps of `profile_step_mm`) and `film` (that film,
  encoded as the films of the scenarios; `films` is the encoding).
- These are the computations behind the project's figures, with the same
  settings and the same seed (`scripts/make_figures.py`).

### `assistant_documents.json`

A list with one entry per story: `{scenario, title, document}`. `document` is
the results document that the dashboard hands the plain-language assistant
for that machine, with the diagnosis of the classifier that answers the
scenarios. The numbers in this one file are not rounded, so that the
assistant is given what the dashboard would give it.

### `assistant_answers.json`

A list, empty until the answers are recorded. The export creates the file
when it is missing and never changes it afterwards. One entry per story:

```
scenario          id of the scenario
title             title of the story
question          the question that was asked
model             the model that the request named
recorded_on       the date given on the command line, YYYY-MM-DD
document_sha256   SHA-256 of the document as it was sent
answer            the text of the answer, or null
failure           null, or {reasons, shown} when there is no answer
```

The page should show an entry only when `answer` is not `null`, and should
say that the text is a recorded answer of a language model about this
scenario, with its model and date.

The answers are recorded by hand and never by the export. The file in this
folder holds the second recording; the first one was discarded (see
`README.md` in this folder). That script calls a paid service and is kept on the owner's machine only: it is not in the repository, and its tests are skipped where it is absent.

```
uv run python scripts/record_assistant_answers.py --dry-run
uv run python scripts/record_assistant_answers.py --date YYYY-MM-DD
```

The first command sends nothing and needs no key: it prints the documents and
the question. The second sends one request per story to the external service
of the assistant, with the API key that the dashboard would use, and writes
this file. A request that fails, an answer that the model declines or that is
cut short, an empty answer and an answer taken over by a substitute model are
recorded as failures, without an answer. After a new export changes a
scenario of a story, the answers must be recorded again; a test compares
`document_sha256` with the current documents.
