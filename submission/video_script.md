# RadoTester: demo video script

A screen recording with voice-over. Target length: 3 minutes 41 seconds (required: 2 to 4 minutes; aim to stay under 3:45). The voice-over is 499 words in twelve shots, spoken at 129 to 143 words per minute in each shot. If the take runs long, drop shot 3 (14 seconds, 32 words): it carries the least.

Every dashboard number below was read from the page of the current code on 25 December at about 03:00, with the default settings of the repository and the assistant off; the four screenshots in `docs/screenshots/` were retaken at about 02:50 and show the same wording. The same draw number and the same settings always give the same numbers. If a number on your screen differs from the script, say the number on your screen.

The dashboard uses everyday names. They map to the technical names like this: "Full treatment rehearsal" is the end-to-end test, "Quick aim check" is the daily ball-target check, "Arm path check" is the annual path verification, "Laser pointer check" is the laser-to-radiation coincidence test, "Dose pattern check" is delivery QA by gamma analysis.

## Shots

| # | Time | On screen | Voice-over |
|---|---|---|---|
| 1 | 0:00 to 0:16 | `docs/assets/hero.png` full screen (or `docs/assets/nodes.gif`, which shows the arm visiting its beam positions). Title text over it: "RadoTester. Research simulation, not clinical software." | In robotic radiosurgery, routine tests must show the dose landing less than a millimetre from plan. But which faults does each test actually catch? RadoTester asks that in simulation. It is a research tool, not clinical software. |
| 2 | 0:16 to 0:34 | The dashboard, just reset. Top of the page: "The treatment room" on the left, "Where did the dose land?" on the right showing **0.22 mm**, the green "Pass" box, "23% of the allowed distance used". Scroll down slowly to "Which routine checks notice?": **5 of 5 checks pass**. | This is the simulated treatment room: a six-joint arm, 140 beams, two X-ray cameras and a test ball. With every part at normal accuracy, the dose lands 0.22 millimetres from plan, against a limit of 0.95, and all five routine checks pass. |
| 3 | 0:34 to 0:48 | Sidebar, "How inaccurate is each part?". Drag the first slider, **Joint angle sensors**, from 1.00 x to **5.00 x**. Headline changes to **0.54 mm**, still "Pass". Scroll to the checks table: **Arm path check 0.74 mm, under 0.5 mm, Fail**; "4 of 5 checks pass". | Make the joint angle sensors five times worse. The dose lands 0.54 millimetres from plan, still a pass, but the yearly arm path check now fails: 0.74 against a limit of 0.5. |
| 4 | 0:48 to 1:09 | Press **Reset everything**. Under "Break something", open **Inject a fault** and choose **Target finding becomes jittery** (the size slider appears at 1.00 mm; leave it). Headline: **0.25 mm**, "Pass". "Blur of the dose edge": **3.02 mm**, "+0.25 mm against the plan". Checks table: **Quick aim check 1.62 mm, Fail**; the other four pass. | Next, break something. The software that finds the target becomes jittery. The centre of the dose hardly moves, so the monthly rehearsal passes at 0.25 millimetres. But the edge of the dose is a quarter of a millimetre more blurred, and only the daily aim check fails. |
| 5 | 1:09 to 1:22 | Scroll to "What is the likely cause?". Press **Run a node survey and diagnose**. The answer appears: **Target finding becomes jittery, probability 96%**, green badge **Right**, bar chart of the top five. | So which fault is it? A neural network, trained on simulated faults, reads a survey of all 140 beam positions. Its answer: jittery target finding, 96 percent. Right. |
| 6 | 1:22 to 1:43 | In **Inject a fault** choose **Radiation source shifted on its mount** (size 1.00 mm). Headline **0.51 mm**, "Pass". Checks table: **5 of 5 checks pass** (Quick aim check 0.94 mm; Laser pointer check 0.96 mm with the orange "Near limit" badge). Press **Run a node survey and diagnose**. Answer: **Radiation source tilted on its mount, probability 53%**, orange badge **Right group**, blue note "A node survey cannot tell the answer apart from: Radiation source shifted on its mount. Together they have a probability of 100%, so read the answer as one of these. This is a limit of the survey and not of the classifier: ..." | A harder case: shift the radiation source one millimetre on its mount. All five checks pass. The classifier says tilted, not shifted, and the page says why: a node survey cannot tell these two faults apart. So it is scored as right group, not as right. |
| 7 | 1:43 to 1:59 | Press **Reset everything** ("Random draw number" is 0; headline 0.22 mm, 5 of 5 pass). Press **Run a node survey and diagnose**. Yellow box: "**Not confident enough to name a fault.** ... has a probability of 90.6%, below the 91.3% the classifier needs to answer." Grey badge **No answer**. Then let the grey caption under the panel be readable: "... it gave no answer for about two thirds of the simulated machines without a fault." | And on the healthy machine it declines to answer: 90.6 percent is below the 91.3 it needs. This small model leaves about two thirds of fault-free machines unanswered in its test, and the page says so. |
| 8 | 1:59 to 2:12 | Right-hand panel "Ask about these results": press **Explain these results**; the text streams in; the grey caption under it says that it is generated by a language model, may be wrong and is not clinical advice. This needs the API key (see the tips). Without a key, show the panel's "off" note and speak the fallback line given in the tips. | A language model can explain the page in plain words. It is sent the results on this page and the question, and its text is labelled as generated and possibly wrong. |
| 9 | 2:12 to 2:32 | The explorer page (hosted link, or `make explorer` and http://127.0.0.1:8765/). Choose the fault **Joint 1 angle sensor reads wrong** and move its size slowly from the smallest step up to 1 mrad. Let the viewer see four things change: the two dose films against the plan, the five checks (all pass at the smallest size; then the arm path check fails, and from 0.6 mrad the quick aim check and the full rehearsal fail too), the map of the node survey, and the classifier's answer with its verdict. End on a scenario that has a recorded explanation, with its "recorded" label in view. | None of this needs an install. The explorer is a web page: pick one of the 17 faults, move its size, and watch the dose films, the five checks, the survey map and the classifier's answer change. Six cases come with a recorded explanation. |
| 10 | 2:32 to 3:08 | `docs/assets/coverage_matrix.png` full screen for 21 seconds. Point at the row "thermal growth of the links, up to 30 K": hatched "1 %" and "3 %" under the daily and monthly tests, green "21 K*" only under "path verification, annual", and "365" in the last column. Then the row "shift of one imager, up to 3 mm": hatched "91 %" and "89 %", and "below 95 %" in the last column. Then `docs/assets/undetected_faults.png` for 15 seconds: point at the right-hand panel, "their loss of target coverage", where every dot lies below 0.5 points, and at the row "shift of one imager, 3 mm" with its hatched bar and the count "11". | Put each fault on a hundred or more simulated machines, and you get this map: green where a check catches it 95 times in a hundred, hatched where it does not. Warming of the arm is caught only by the yearly check; a 3 millimetre shift of one camera, about nine times in ten. An audit overturned our first, more alarming version of the next figure. Corrected: cases that pass all five checks lose under one point of target coverage on average. |
| 11 | 3:08 to 3:25 | `docs/assets/diagnosis_confusion.png` full screen. Point at the caption at the bottom ("Exact fault named: 83.3 % [82.5 to 84.1]. Fault or one of its outlined group named: 95.9 % [95.4 to 96.3].") and at the three outlined blocks. | On 9,000 held-out simulated surveys, the classifier names the exact fault 83.3 percent of the time, interval 82.5 to 84.1. A simple baseline reaches 71.5, guessing 5.6. Counting its three confused pairs as right, it reaches 95.9. |
| 12 | 3:25 to 3:41 | The repository page on GitHub (branch SlayHacks), scrolled to the README's limitations section; or the first screen of `docs/model_card.md`. End on the explorer link and the repository address. | All of this is simulation with assumed error sizes; nothing has been checked on a real machine. Next: test these findings against real quality records with a clinical partner, add breathing motion, and measure the error budget. |

Without shot 3 the video ends at about 3:27.

## Where each spoken number comes from

| Spoken | Source |
|---|---|
| "routine tests must show ... less than a millimetre" | Tolerance of the monthly static end-to-end test, less than 0.95 mm (Wang et al., Med Phys 2025;52(1):45-76, doi:10.1002/mp.17478); `configs/qa_tolerances.yaml`. It is a test tolerance, not a measured accuracy. |
| 140 beams | Dashboard text "each of its 140 beam positions"; `docs/model_card.md`, Input |
| 0.22 mm, limit 0.95, five checks pass | Dashboard, default settings, draw number 0 (`docs/screenshots/dashboard_overview.png`) |
| 0.54 mm; arm path check 0.74 against 0.5 | Dashboard, "Joint angle sensors" at 5.00 x, draw number 0 |
| 0.25 mm; a quarter of a millimetre more blurred; only the daily check fails | Dashboard, fault "Target finding becomes jittery" at 1.00 mm: blur 3.02 mm, "+0.25 mm against the plan"; Quick aim check 1.62 mm, Fail |
| 96 percent, Right | Dashboard, survey of that machine |
| one millimetre; all five checks pass; tilted, not shifted; "a node survey cannot tell these two faults apart"; right group | Dashboard, fault "Radiation source shifted on its mount" at 1.00 mm (`docs/screenshots/dashboard_indistinguishable.png`). The model card finds this pair equivalent in kind in a node survey (section "Groups"). |
| 90.6 percent below 91.3 | Dashboard, no fault, draw number 0, after the survey. (At draw number 1 the page reads 82.0% and 91.3%; that is what `docs/screenshots/dashboard_abstention.png` shows.) |
| about two thirds of fault-free machines unanswered | `docs/model_card.md`, "The smaller model that the dashboard trains": 64.6 % [60.3 to 68.7], 323 of 500. The caption under the dashboard's diagnosis panel says "about two thirds". The full model of the card leaves 37.4 % (187 of 500) unanswered. |
| "sent the results on this page and the question"; "labelled as generated and possibly wrong" | The request holds the fixed instructions, the results on the page as one JSON document, the question and the earlier turns of the conversation (`src/radotester/assistant.py`; listed in `submission/devpost.md`, "AI implementation"). Caption in `app/assistant_panel.py`: "generated by a language model ... It may be wrong, and it is not clinical advice." |
| 17 faults; the explorer shows films, five checks, survey map, answer; six recorded explanations | `configs/faults.yaml` (17 faults); `docs/explorer/DATA.md`; the six stories in `configs/explorer.yaml`. Check against the finished page before recording. |
| a hundred or more simulated machines | `configs/coverage.yaml`: `paired_trial_count: 100` (all five tests), `film_free_trial_count: 500` (the three tests without film); third note under `coverage_matrix.png`. Ten sizes: `magnitude_steps: 10`. |
| green where a check catches it 95 times in a hundred, hatched where it does not | First note under `coverage_matrix.png`: a coloured cell is the smallest size at which the test fails in at least 95 % of its trials; a hatched cell stays below 95 % over the whole range. |
| warming of the arm caught only by the yearly check | `coverage_matrix.png`, row "thermal growth of the links": "21 K*" under path verification (the asterisk marks an undecided entry), hatched "1 %" and "3 %" under the daily and monthly tests, "365" days. It holds for this model's pass rule of path verification, stated in the last note under the matrix. |
| a 3 mm shift of one camera, about nine times in ten | `coverage_matrix.png`, row "shift of one imager, up to 3 mm": "91 %" (daily check, 457 of 500 trials) and "89 %" (end-to-end test). An independent check with 6000 trials, not in the repository, gave 88.9 % [88.1 to 89.7] for the daily check. |
| an audit overturned our first version of the next figure | The first version ranked faults by a mean over all trials, most of them caught by a test; `undetected_faults.png` now draws only the trials that pass all five tests. See `submission/devpost.md`, "Challenges". The audit was made by a separate AI agent. |
| under one point of target coverage on average | `undetected_faults.png`, right-hand panel: the largest mean is 0.48 points (registration noise at 1.8 mm, 4 passing trials of 100). An independent check with 300 trials gave 0.8 points for the same fault. These are sample values, not bounds; in a single occurrence the loss was up to 1.10 points in the shipped run and 3.0 in the check. |
| 9,000; 83.3 [82.5 to 84.1]; 95.9 | Caption of `diagnosis_confusion.png`; `docs/model_card.md`, Results |
| a simple baseline reaches 71.5; guessing 5.6 | `docs/model_card.md`, Results: logistic regression on the numbers and their absolute values, 71.5 % [70.6 to 72.4]; majority class 5.6 % [5.1 to 6.0], which is chance because the classes are equally frequent. The purely linear regression (13.8 %) is left out of the video on purpose: it cannot work on this problem and is not a yardstick. |
| three confused pairs | `docs/model_card.md`, "Groups". Without forgiving the one-camera pair, which the survey could separate, the 95.9 % becomes 91.7 %; say so if you have two more seconds. |

In both coverage figures the row "stale path calibration" is drawn in the colour whose key reads "joint encoder offset", because the fault catalogue groups it with the encoder offsets. Do not point at that row as an encoder fault.

## Recording tips

**Before you record**

1. Start the app at least two minutes before recording: `make app`. Start it from a terminal window that will not be on screen. It is served to this computer only.
2. Open the page and wait. On the first load the app trains the classifier. A spinner reads "Training the fault classifier on simulated faults...". This took about 20 seconds on a quiet ten-core laptop when the dashboard was built, and 24 to 36 seconds while other jobs were running. Do not start recording until the button "Run a node survey and diagnose" is visible. The training happens once per start of the app, not once per page load.
3. Rehearse the whole sequence once. The app keeps the results of settings it has already seen, so during the real take each step appears quickly.
4. Press "Reset everything" as the last step of the rehearsal. The page must show 0.22 mm and draw number 0 when you start.
5. Open the explorer in a second browser tab (the hosted link, or `make explorer` in a second terminal and then http://127.0.0.1:8765/), and choose the fault for shot 9 in advance.
6. Close other tabs, hide the bookmarks bar and switch notifications off.

**Window and zoom**

- Record at 1920 by 1080. Put the browser in full-screen mode.
- The page is taller than the screen: about 1900 px at a width of 1600 px, and up to about 2800 px once a diagnosis is shown. It has three rows: room and headline number; films and checks table; diagnosis and assistant. Set the browser zoom to 80 % so that the headline number and the top of the checks table are close together, and scroll between rows with slow, single movements.
- The sidebar scrolls separately from the main area. The fault selector is at the bottom of the sidebar; scroll the sidebar down before shot 4 and leave it there.
- The dashboard follows the light or dark setting of your system. The stored screenshots are dark. The figures have white backgrounds in both cases. Pick one setting and keep it.

**How to do each action**

- Slider to 5.00 x (shot 3): drag the handle to the right end, or click the handle and press the right arrow key 16 times (each press is 0.25).
- Fault size (shots 4 and 6): do not touch it. Each fault starts at half of its largest size, which is 1.00 mm for both faults used here.
- Second fault (shot 6): use "Radiation source shifted on its mount" as written. The model card finds this pair equivalent in kind in a node survey, and the page says for this pair that a node survey cannot tell the two faults apart. Do not swap in the single-camera pair ("One X-ray camera knocked out of place" and "One X-ray camera tilted") without changing the words: for that pair the page reads "This classifier confuses the answer with: ...", because the pair is separable from the survey in principle (76.0 % with boosted trees on the stereo-gap pattern, against 59.7 % for the network) and the confusion is a weakness of the classifier.
- Abstention (shot 7): "Reset everything" puts the draw number back to 0, and the survey of that machine gives "90.6%, below the 91.3%". The two numbers are printed with one decimal, so they no longer read alike. If you prefer a wider gap, press "New random draw" once (draw number 1): the page then reads "82.0%, below the 91.3%"; say "82 percent is below the 91.3 it needs".
- A survey answer belongs to the settings it was run on. When you change any setting the answer disappears and the panel reads "No survey has been run for the machine now on the page." This is expected.
- Figures (shots 10 and 11): open the PNG files from `docs/assets/` in an image viewer in full screen, or show them in the README on GitHub. Use the files of the current branch: `coverage_matrix.png` and `undetected_faults.png` were regenerated after the audit, and older copies show different numbers.

**The assistant (shot 8)**

- The assistant panel is on only if the app finds an API key, either in the environment variable `ANTHROPIC_API_KEY` or in the git-ignored file `token.txt`. Never show that file, the key, or the terminal on camera.
- The assistant has been run against the real service: one request made on 25 December through the project's own code gave the first text after about 6 seconds and a complete answer after about 12 seconds. Press "Explain these results" during the rehearsal too, so that you know how long the answer takes on the day. The conversation starts again whenever the results on the page change.
- Each press sends the results on the page to Anthropic's API and uses your key.
- If the panel shows an error sentence on the day, or you record without a key, keep the shot but show the panel as it is and speak this fallback line in place of the line in the table (28 words, about the same length): "An optional language model can explain the page in plain words. It is switched off in this recording. The explorer shows answers recorded from it, labelled as recordings."

**The explorer (shot 9)**

- The explorer is a static page; it trains nothing and needs no key. Its exact controls may differ from the words in the shot table: use the fault list and the size control of the finished page.
- The fault "Joint 1 angle sensor reads wrong" is suggested because everything on the page changes visibly with its size. In the explorer's data, all five checks pass at 0.2 mrad and the classifier gives no answer; at 0.4 mrad the arm path check fails and the classifier names the fault; from 0.6 mrad three checks fail; at 1 mrad the dose is 1.57 mm from plan (`docs/explorer/data/scenarios.json`). Nothing of this is spoken, so the shot does not depend on these numbers.
- The classifier in the explorer is the full model of the model card; the dashboard trains a smaller one. For the same fault and size the two can answer differently. Example: for "Target finding becomes jittery" at 1 mm the dashboard answers at 96 %, and the explorer's model gives no answer. Do not show that fault in both without saying so.
- The six recorded explanations are answers of the language model that were recorded once and are labelled as recordings on the page. If the page shows none, leave out the last sentence of the voice-over ("Six cases come with a recorded explanation.").

**Timing of each step in the take**

| Step | Time on screen | Words |
|---|---|---|
| 1. Hero image with title | 16 s | 37 |
| 2. Default page, scroll to checks | 18 s | 42 |
| 3. Slider to 5.00 x, scroll to checks | 14 s | 32 |
| 4. Reset, choose fault, show headline, blur and checks | 21 s | 47 |
| 5. Survey and answer | 13 s | 28 |
| 6. Second fault, checks, survey, pair note | 21 s | 46 |
| 7. Reset, survey, abstention, caption | 16 s | 36 |
| 8. Assistant | 13 s | 31 |
| 9. Explorer | 20 s | 44 |
| 10. Coverage matrix, then what passes all five tests | 36 s | 82 |
| 11. Confusion matrix | 17 s | 37 |
| 12. Limitations, explorer link and repository address | 16 s | 37 |
| Total | 221 s (3:41) | 499 |

Record the voice separately if you can, and cut the picture to it. If the take runs long, drop shot 3 first, then shorten shot 2.
