# RadoTester: demo video script

A screen recording with voice-over. Target length: 3 minutes 13 seconds without the optional assistant shot, 3 minutes 24 seconds with it (required: 2 to 4 minutes). The voice-over is 425 words without that shot and 447 with it, which works out at 110 to 145 words per minute in each shot.

Every dashboard action below was carried out in the running app on 25 December, with the default settings of the repository, and the numbers were read from the page. The same draw number and the same settings always give the same numbers. If a number on your screen differs from the script, say the number on your screen.

The dashboard uses everyday names. They map to the technical names like this: "Full treatment rehearsal" is the end-to-end test, "Quick aim check" is the daily ball-target check, "Arm path check" is the annual path verification, "Laser pointer check" is the laser-to-radiation coincidence test, "Dose pattern check" is delivery QA by gamma analysis.

## Shots

| # | Time | On screen | Voice-over |
|---|---|---|---|
| 1 | 0:00 to 0:21 | `docs/assets/hero.png` full screen (or `docs/assets/nodes.gif`, which shows the arm visiting its beam positions). Title text over it: "RadoTester. Research simulation, not clinical software." | In robotic radiosurgery, a routine test must show the dose landing less than a millimetre from plan. Such checks are how a hospital knows the machine still aims true. But which faults does each check actually catch? RadoTester asks that in simulation. It is a research tool, not clinical software. |
| 2 | 0:21 to 0:39 | The dashboard, just reset. Top of the page: "The treatment room" on the left, "Where did the dose land?" on the right showing **0.22 mm**, the green "Pass" box, "23% of the allowed distance used". Scroll down slowly to "Which routine checks notice?": **5 of 5 checks pass**. | This is the simulated treatment room: a six-joint arm, 140 beams, two X-ray cameras and a test ball. With every part at normal accuracy, the dose lands 0.22 millimetres from plan, against a limit of 0.95, and all five routine checks pass. |
| 3 | 0:39 to 0:59 | Sidebar, "How inaccurate is each part?". Drag the first slider, **Joint angle sensors**, from 1.00 x to **5.00 x**. Headline changes to **0.54 mm**, still "Pass", "57% of the allowed distance used". Scroll to the checks table: **Arm path check 0.74 mm, under 0.5 mm, Fail**; "4 of 5 checks pass". | Now make the joint angle sensors five times worse. The distance rises to 0.54 millimetres. Still a pass. The film pictures barely change at this scale; the numbers carry the story. But the yearly arm path check now fails: 0.74 against a limit of 0.5. |
| 4 | 0:59 to 1:21 | Press **Reset everything**. Under "Break something", open **Inject a fault** and choose **Target finding becomes jittery** (the size slider appears at 1.00 mm; leave it). Headline: **0.25 mm**, "Pass". "Blur of the dose edge": **3.02 mm**, "+0.25 mm against the plan". Checks table: **Quick aim check 1.62 mm, Fail**; the other four pass. | Next, break something. The software that finds the target becomes jittery. The centre of the dose hardly moves, so the monthly rehearsal passes at 0.25 millimetres. But the edge of the dose is a quarter of a millimetre more blurred, and only the daily aim check fails. |
| 5 | 1:21 to 1:35 | Scroll to "What is the likely cause?". Press **Run a node survey and diagnose**. The answer appears: **Target finding becomes jittery, probability 96%**, green badge **Right**, bar chart of the top five. | So which fault is it? A neural network, trained on simulated faults, reads a survey of all 140 beam positions. Its answer: jittery target finding, 96 percent. Right. |
| 6 | 1:35 to 1:59 | In **Inject a fault** choose **Radiation source shifted on its mount** (size 1.00 mm). Headline **0.51 mm**, "Pass". Checks table: **5 of 5 checks pass** (Quick aim check 0.94 mm; Laser pointer check 0.96 mm with the orange "Near limit" badge). Press **Run a node survey and diagnose**. Answer: **Radiation source tilted on its mount, probability 53%**, orange badge **Right group**, blue note "This survey cannot tell the answer apart from: Radiation source shifted on its mount. Together they have a probability of 100%." | A harder case. Shift the radiation source one millimetre on its mount. All five checks pass. The classifier says tilted, not shifted, and the page says why: this survey cannot tell those two faults apart. So it is scored as right group, not as right. |
| 7 | 1:59 to 2:15 | Press **Reset everything**, then **New random draw** ("Random draw number" becomes 1; headline 0.11 mm, 5 of 5 pass). Press **Run a node survey and diagnose**. Yellow box: "**Not confident enough to name a fault.** ... has a probability of 82%, below the 91% the classifier needs to answer." Grey badge **No answer**. | And on this healthy machine it declines to answer: 82 percent is below the 91 it needs. In the held-out test of the full-size model, 37 percent of fault-free machines got no answer. |
| 8 | 2:15 to 2:26 | Optional, only if the assistant is switched on (see the tips). Right-hand panel "Ask about these results": press **Explain these results**; the text streams in; the grey caption under it says it is generated and may be wrong. If the assistant is off, skip this shot and its words. | An optional language model explains the page in plain words. It sees only these numbers, and its text is labelled as generated. |
| 9 | 2:26 to 2:51 | `docs/assets/coverage_matrix.png` full screen for 14 seconds: point at the hatched row "shift of one imager" and at the rows "thermal growth of the links" and "stale path calibration", green only in the "path verification, annual" column. Then `docs/assets/undetected_faults.png` for 10 seconds: point at the hatched bar "shift of one imager ... best test fails in 89 %". | Run each of the 17 faults a hundred times at ten sizes, and you get this map: green where a check catches the fault, hatched where not. No single check catches a 3 millimetre shift of one X-ray camera in 95 percent of trials; the best manages 89. Thermal growth of the arm is caught only by the yearly check. |
| 10 | 2:51 to 3:08 | `docs/assets/diagnosis_confusion.png` full screen. Point at the caption at the bottom ("Exact fault named: 83.3 % [82.5 to 84.1]. Fault or one of its outlined group named: 95.9 % [95.4 to 96.3].") and at the three outlined blocks. | On 9,000 held-out simulated surveys, the classifier names the exact fault 83.3 percent of the time, with a 95 percent interval of 82.5 to 84.1, and the fault or its group 95.9 percent. Guessing would give 5.6. |
| 11 | 3:08 to 3:24 | The repository page on GitHub (branch SlayHacks), scrolled to the README's limitations section; or the first screen of `docs/model_card.md`. End on the repository address. | All of this is simulation with assumed error sizes; nothing has been checked on a real machine. Next: test these blind spots against real quality records with a clinical partner, add breathing motion, and measure the error budget. |

Without shot 8 the video ends at about 3:13.

## Where each spoken number comes from

| Spoken | Source |
|---|---|
| "a routine test must show ... less than a millimetre" | Tolerance of the monthly static end-to-end test, less than 0.95 mm (Wang et al., Med Phys 2025;52(1):45-76, doi:10.1002/mp.17478); `configs/qa_tolerances.yaml`. It is a test tolerance, not a measured accuracy. |
| 140 beams | Dashboard text "each of its 140 beam positions"; `docs/model_card.md`, Input |
| 0.22 mm, limit 0.95, five checks pass | Dashboard, default settings, draw number 0 (`docs/screenshots/dashboard_overview.png`) |
| 0.54 mm; arm path check 0.74 against 0.5 | Dashboard, "Joint angle sensors" at 5.00 x, draw number 0 |
| 0.25 mm; a quarter of a millimetre more blurred; only the daily check fails | Dashboard, fault "Target finding becomes jittery" at 1.00 mm: blur 3.02 mm, "+0.25 mm against the plan"; Quick aim check 1.62 mm, Fail |
| 96 percent, Right | Dashboard, survey of that machine |
| one millimetre; all five checks pass; tilted, not shifted; right group | Dashboard, fault "Radiation source shifted on its mount" at 1.00 mm (`docs/screenshots/dashboard_indistinguishable.png`) |
| 82 percent below 91 | Dashboard, no fault, draw number 1 (`docs/screenshots/dashboard_abstention.png`) |
| 37 percent of fault-free machines got no answer | `docs/model_card.md`, Abstention: 37.4 % (187 of 500), full model |
| 17 faults, a hundred times, ten sizes | `configs/faults.yaml` (17 faults); colour-bar label of `coverage_matrix.png` ("100 simulated trials"); `configs/coverage.yaml` (10 magnitude steps) |
| a 3 mm shift of one X-ray camera, no single check in 95 percent of trials; the best manages 89 | `coverage_matrix.png`, row "shift of one imager, up to 3 mm" (hatched in all five columns; the colour-bar label gives the 95 % level and the 100 trials); `undetected_faults.png`, "best test fails in 89 %" |
| thermal growth caught only by the yearly check | `coverage_matrix.png`, row "thermal growth of the links": 21 K in the annual column only |
| 9,000; 83.3 [82.5 to 84.1]; 95.9 | Caption of `diagnosis_confusion.png`; `docs/model_card.md`, Results |
| guessing 5.6 | `docs/model_card.md`, Results, majority class: 5.6 % [5.1 to 6.0]; the classes are equally frequent, so this is chance. The logistic regression (13.8 %) is left out of the video on purpose: a linear model cannot see faults that occur with either sign, so it is a weak yardstick. |

## Recording tips

**Before you record**

1. Start the app at least two minutes before recording: `make app`. Start it from a terminal window that will not be on screen.
2. Open the page and wait. On the first load the app trains the classifier. A spinner reads "Training the fault classifier on simulated faults...". This takes about 20 seconds on a quiet ten-core laptop; it took 42 seconds here while another job was running. Do not start recording until the button "Run a node survey and diagnose" is visible. The training happens once per start of the app, not once per page load.
3. Rehearse the whole sequence once. The app keeps the results of settings it has already seen, so during the real take each step appears in about a tenth of a second. A setting seen for the first time takes under a second. The survey answer appears about a third of a second after the click.
4. Press "Reset everything" as the last step of the rehearsal. The page must show 0.22 mm and draw number 0 when you start.
5. Close other tabs, hide the bookmarks bar and switch notifications off.

**Window and zoom**

- Record at 1920 by 1080. Put the browser in full-screen mode.
- The page is taller than the screen: about 1900 px at a width of 1600 px, and up to about 2800 px once a diagnosis is shown. It has three rows: room and headline number; films and checks table; diagnosis and assistant. Set the browser zoom to 80 % so that the headline number and the top of the checks table are close together, and scroll between rows with slow, single movements.
- The sidebar scrolls separately from the main area. The fault selector is at the bottom of the sidebar; scroll the sidebar down before shot 4 and leave it there.
- The dashboard follows the light or dark setting of your system. The stored screenshots are dark. The figures have white backgrounds in both cases. Pick one setting and keep it.

**How to do each action**

- Slider to 5.00 x (shot 3): drag the handle to the right end, or click the handle and press the right arrow key 16 times (each press is 0.25).
- Fault size (shots 4 and 6): do not touch it. Each fault starts at half of its largest size, which is 1.00 mm for both faults used here.
- Second fault (shot 6): use "Radiation source shifted on its mount" as written. For this pair the model card's signature analysis backs the page's sentence that the survey cannot tell the two faults apart. Do not swap in the single-camera pair ("One X-ray camera knocked out of place" and "One X-ray camera tilted"): a check during review found that those two are confused by this network but may be separable from the survey.
- "New random draw" (shot 7) adds one to the draw number. Use draw number 1 for the abstention. At draw number 0 the classifier also abstains, but the page then reads "91%, below the 91%" (90.6 % against a threshold of 91.3 %, both rounded), which is confusing on camera.
- A survey answer belongs to the settings it was run on. When you change any setting the answer disappears and the panel reads "No survey has been run for the machine now on the page." This is expected.
- Figures (shots 9 and 10): open the PNG files from `docs/assets/` in an image viewer in full screen, or show them in the README on GitHub.

**The assistant (shot 8)**

- The assistant panel is on only if the app finds an API key, either in the environment variable `ANTHROPIC_API_KEY` or in the git-ignored file `token.txt`. Never show that file, the key, or the terminal on camera.
- During the build the assistant was exercised only against a scripted stand-in for the service. No request was sent to the real service. Test it once before recording (checklist, step 5). If it shows an error sentence, record without shot 8.
- If it works, press "Explain these results" during the rehearsal too, so that you know how long the answer takes to stream. The conversation starts again whenever the results on the page change.

**Timing of each step in the take**

| Step | Time on screen |
|---|---|
| Hero image with title | 21 s |
| Default page, scroll to checks | 18 s |
| Slider to 5.00 x, scroll to checks | 20 s |
| Reset, choose fault, show headline, blur and checks | 22 s |
| Survey and answer | 14 s |
| Second fault, checks, survey, group note | 24 s |
| Reset, new draw, survey, abstention | 16 s |
| Assistant (optional) | 11 s |
| Coverage matrix, then blind-spot ranking | 25 s |
| Confusion matrix | 17 s |
| Limitations and repository address | 16 s |

Record the voice separately if you can, and cut the picture to it. If the take runs long, shorten shot 3 first; it carries the least.
