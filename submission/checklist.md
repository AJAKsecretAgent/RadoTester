# RadoTester: what is left to do before submitting

Deadline: today, 5 PM US Eastern. The steps below take about two hours and a quarter in total. Aim to press "submit" by 4 PM, so that a failed upload or a rule question still leaves an hour.

The branch on GitHub ends at commit `20cc075` ("Pass on Python 3.11, check the explorer and align the documents"), which you pushed on the morning of 25 December. After that commit the explorer was rebuilt at your request to make it simpler: one list, one slider, one sentence and three columns on the first view, and far fewer words on the others. Its numbers did not change. The rebuilt page and the documents that describe it are in local commit `421a636` ("Rebuild the explorer to a simpler layout") and any later one (`git log --oneline -5` and `git status --short` show what is local), and the assistant updated the private page on your Claude account to the new version at about 11:26. Around noon on 25 December the explorer's first view was rebuilt a second time at your request, around an animated stage of the machine, with the dose films in a dialog and the details in a side panel that is closed by default; its numbers did not change either, and that version is in a later local commit. The private page on your Claude account (https://claude.ai/artifact/92mVM2qEUvSAnTV6Ao2ZhT) was updated to that version at about 11:57. These later commits have not been pushed. The assistant that prepared these files does not push, does not make anything public and does not submit: everything in this list is yours to do. Until the push of step 5, the branch on GitHub shows the older explorer and the documents that describe it.

| # | Step | Time |
|---|---|---|
| 1 | Read the hand-over note in the chat | 5 min |
| 2 | Open the explorer locally and click through it | 10 min |
| 3 | Choose how the judges reach the explorer, and paste the link | 10 min |
| 4 | Run the checks if anything was edited | 10 min |
| 5 | Commit what is left, push the branch, and look at it on GitHub | 15 min |
| 6 | Look at the Actions tab | 2 min |
| 7 | Record and upload the video | 50 min |
| 8 | Choose the screenshots | 5 min |
| 9 | Paste the text into the form and submit | 20 min |
| 10 | Two rule checks that only you can make | 10 min |

Step 10 is last because nothing else depends on it, but it could change what you submit. Read the hackathon's rules while the tests of step 4 are running, or before step 7 if you skip step 4.

## 1. Read the hand-over note in the chat (5 min)

- The last message of the assistant in the chat says what was done overnight, what was measured at the end and what is still open. Where that note and this file disagree, the note is newer.
- If the explorer was published as a private page on your Claude account, the note gives its address (step 3, option A).
- The note gives the result of the run on Python 3.11. The sentence about it in `README.md` and `submission/devpost.md` was written after that run, and the placeholder `<!-- PY311 -->` that stood there is gone. Check with this command:

```bash
grep -n "PY311" README.md submission/devpost.md
```

- It should print nothing. If it prints lines, replace the sentence there with what the note says, or delete the sentence, and delete the marker.

## 2. Open the explorer locally and click through it (10 min)

```bash
cd ~/Downloads/RadoTester
export PATH="$HOME/.local/bin:$PATH"
make explorer
```

- Open http://127.0.0.1:8765/ in a browser. The page is served to this computer only. Stop it with Ctrl-C when you are done.
- The page opens on its first view, "Break the machine", with "Broken part" on "Joint 1 angle sensor reads wrong" and "Size" at 1 mrad. The banner under the controls reads: "Fail 1.57 mm off plan (limit 0.95 mm)", "3 of 5 tests catch it", "Classifier names the right fault". Below it the stage: a schematic of the machine whose radiation source sweeps through the 140 beam positions in about 9 seconds, the planned beam dashed and the delivered beam solid, the joint 1 sensor ringed, and the five tests along the bottom. At 1920 by 1080 the controls, the banner and the stage fit on the screen without scrolling. The animation was checked only in headless Chrome: watch that it runs smoothly in your browser.
- Drag the slider "Size", and pick two or three other parts from the list "Broken part" (also with the keyboard: Tab to the list, then the arrow keys; the assistant could not test the list's arrow keys in its headless browser). Check that the banner, the delivered beam's miss, the ring on the broken part and the five tests on the stage change, and that nothing on the page looks broken. Click "Inspect dose views" once: the dialog "Dose views" shows the films "End view" and "Side view"; close it. Click "Metrics & paper details": the side panel opens with "Tests" and "Classifier"; open "What the classifier measured" once (two maps of the 140 beam positions).
- Follow each of the five links after "Try" ("A caught fault", "Only the yearly test", "A look-alike pair", "No classifier answer", "Blur without a shift"), then pick "Nothing broken" in the list. For each of these six, open "A language model's recorded explanation of this machine" in the side panel, and check that it starts with "Recorded answer of the language model claude-opus-5-5, recorded on 2026-12-25." and ends with a reviewer's note. For any other machine that section is not shown.
- Open the other four views from the list "Deep dive" at the bottom of the side panel: "What the tests catch" (the coverage matrix; select a cell to see its detection curve), "The classifier", "Error budget", "Trust and limits". Each starts with "Back to the machine". Each explanation sits behind a closed line such as "How to read this".
- You will be asked about this page. It is the working demo of the submission.

## 3. Choose how the judges reach the explorer, and paste the link (10 min)

Option A or option B is enough. You do not need both. Option C is what remains if there is no time for either.

**Option A: the page on your Claude account.** The assistant published the explorer as a private page on your Claude account: https://claude.ai/artifact/92mVM2qEUvSAnTV6Ao2ZhT. Only you can open a private page. It was updated to the animated version at about 11:57 on 25 December. Open it and look at the first view: the list "Broken part" is at the top and the animated machine below it. If you see three columns or a column of buttons instead, reload the page once. To let the judges open it, open its Share menu and make a public link. Copy that link.

**Option B: GitHub Pages.** This works only if the repository is public. After the push of step 5, on GitHub go to the repository's Settings, then Pages. Under "Build and deployment" choose "Deploy from a branch", branch `SlayHacks`, folder `/docs`, and save. After a minute or two the explorer is served under `/explorer/` of the repository's Pages address, which for this repository has the form https://ajaksecretagent.github.io/RadoTester/explorer/ (the Pages settings page prints the address of the site once it is built; add `explorer/` to it). The file `docs/.nojekyll`, which tells GitHub to serve the files unchanged, is already in place.

**With either option, open the link in a private browser window**, where you are not logged in to anything, to confirm that it loads. Follow one of the "Try" links and drag the slider "Size". If the page works there, it works for a stranger. If it asks you to log in or shows an error, the judges would see the same: fix the sharing setting or use the other option.

**Then paste the link** in three places:

```bash
grep -n "EXPLORER_LINK" README.md submission/devpost.md
```

- Replace the whole line `<!-- EXPLORER_LINK -->` with the link, in `README.md` (the line under the links row at the top) and in `submission/devpost.md` (section "Working demo: the explorer"). The sentence before the line says that the address of a hosted copy is on the next line.
- Put the same link into the demo-link field of the form (step 9).
- With option B the address is known before the push, so you can paste it now and confirm it after step 5. With option A, commit and push the two files in step 5.

**Option C: neither is done in time.** The form asks for a demo link or a demo video. The demo video of step 7 and the local commands in the README (`make explorer`, `make app`) then meet that requirement. Leave the two marker lines as they are: each is an HTML comment and shows nothing on GitHub, and the sentences before them promise no link. Do not paste the marker line into the form.

## 4. Run the checks if anything was edited (10 min)

If you changed nothing but the link line in `README.md` and `devpost.md`, you can skip this step: the hand-over note gives the last full run. If you edited code, configs or tests, all three commands must end without an error:

```bash
export PATH="$HOME/.local/bin:$PATH"
make lint && make typecheck && make test
```

- The assistant's full runs on the quiet machine at about 04:00 on 25 December: `make lint` clean (137 files), `make typecheck` clean (80 source files), `make test` with 2,393 tests passed in 3 minutes 46 seconds. After the four code edits for Python 3.11, at about 04:30, the three commands were run again and passed (2,393 tests in 3 minutes 54 seconds), and `make figures` wrote the same 11 files byte for byte. A last run at about 05:05, after one more change to a test file, passed again (2,393 tests in 3 minutes 48 seconds).
- `make test` therefore takes just under 4 minutes on an idle ten-core laptop and should report 2,393 tests passed. If the count differs, change "2,393" in `README.md` (the section "Built in three days") and in `submission/devpost.md` (the table of judging criteria, "Limitations", "Built with" and "How to run it"). The explorer's view "Trust and limits" also prints the count (`FINAL_RUN` in `docs/explorer/js/view-trust.js`).

## 5. Commit what is left, push the branch, and look at it on GitHub (15 min)

```bash
cd ~/Downloads/RadoTester
git log --oneline -5                 # commits above 20cc075 are on this Mac only
git status --short                   # files listed here are not committed yet
git diff --stat origin/SlayHacks     # everything the push will publish
```

- Look at what the push will publish. If you have already pushed up to `20cc075`, it is the rebuilt explorer and the documents that describe it. New since the first pushed commit of 01:37: the explorer (`docs/explorer/`, `configs/explorer.yaml`, `scripts/export_explorer.py`, `src/radotester/explorer.py`, their tests), the corrected coverage figures and model card, the retaken screenshots, the rewritten `README.md` and `submission/` files, and smaller code changes (among them the sentence added to the assistant's instructions and the four edits for Python 3.11).
- Confirm that the private files are ignored. This command must print three lines, `token.txt`, `PROPOSAL.md` and the name of the PDF in the project folder, and `git status` must not list any of them, nor any other file you do not mean to publish:

```bash
git check-ignore token.txt PROPOSAL.md *.pdf
```

- If `git status --short` lists files (for example the rebuilt explorer under `docs/explorer/`, `README.md` and `submission/devpost.md` after you pasted the link in step 3, or last edits of the documents), commit them. Then push. The assistant leaves the push to you.

```bash
git add -A
git status            # last look: only files you mean to publish; no token.txt, no PROPOSAL.md, no PDF
git commit -m "Simplify the explorer, add its link and the final documents"    # only if files were listed
git push origin SlayHacks
```

- Open https://github.com/AJAKsecretAgent/RadoTester/tree/SlayHacks in a private browser window. If it does not open, the repository is private: on GitHub go to Settings, General, "Danger Zone", "Change repository visibility", and make it public.
- Check that the README renders: the animation at the top, the explorer screenshots from `docs/explorer/screens/`, the figures from `docs/assets/` and the two screenshots from `docs/screenshots/` are displayed, the explorer link works if you pasted one, and the link to `docs/model_card.md` opens.
- A judge who opens the bare repository address sees the default branch. Either submit the `/tree/SlayHacks` link above, or make `SlayHacks` the default branch under Settings, Branches. Check which README a logged-out visitor sees first.
- Optional, 10 minutes and about 1 GB of free disk space (check with `df -h ~` first; the disk of this Mac is nearly full): confirm that a stranger can install and test the project from the public repository, then delete the clone.

```bash
export PATH="$HOME/.local/bin:$PATH"
CHECK="$(mktemp -d)" && cd "$CHECK" \
  && git clone --depth 1 -b SlayHacks https://github.com/AJAKsecretAgent/RadoTester.git \
  && cd RadoTester && uv sync && make lint && make typecheck && make test
rm -rf "$CHECK"
```

## 6. Look at the Actions tab (2 min)

- The workflow in `.github/workflows/ci.yml` now starts on a push to `SlayHacks`. It runs the linter, the type checker, the tests and `make figures` on Linux, once with Python 3.11 and once with Python 3.12, with a limit of 90 minutes.
- The commit pushed at 01:37 already held this trigger, so that push probably started a first run; the assistant does not open GitHub and does not know its result. Your push of step 5 starts another one. Every result quoted in the text was produced on this Mac; see the hand-over note for the run on Python 3.11.
- Expect a red cross on the Python 3.11 job of that first run. The commit pushed at 01:37 does not have the four code edits for Python 3.11, and without them part of the tests failed on Python 3.11 on this Mac. Commit `20cc075`, which you pushed later that morning, carries the edits, so the run it started is the first one that can pass on both Python versions.
- Do not wait for it. A red cross there on Linux or on Python 3.11 is a known open risk and does not block the submission. The "Limitations" section of `submission/devpost.md` and the section "Run it" of `README.md` already say that the workflow probably ran once, that its result is not known to me and that Linux counts as untested.
- If the run of your own push has finished and is green when you fill in the form, you may change those sentences to say that the checks pass on Linux with both Python versions. If it failed or is still running, leave them as they are. A result of the earlier run says nothing about the code you push in step 5.

## 7. Record and upload the video (50 min)

- **Two-minute check of the assistant first.** Run `make app`, wait for the page, and in the panel "Ask about these results" press "Explain these results" or ask one question. The key must be in place (the environment variable `ANTHROPIC_API_KEY`, or the git-ignored file `token.txt`). The assistant was run against the real service during the night (13 requests in all) and worked. If an error sentence appears now, record shot 8 with the fallback line given in the script. This sends the results on the page to Anthropic's API and uses your key. Never show `token.txt` or the key on screen.
- Follow `submission/video_script.md`: the shot table, then the recording tips. Read the voice-over once aloud with a timer.
- Start the app two minutes early and wait until the button "Run a node survey and diagnose" is visible, so that the classifier's start-up training is not on camera. Have the explorer open in a second tab for shot 9; it opens on the machine that the shot uses.
- Rehearse once, press "Reset everything", then record.
- Check the length: it must be between 2 and 4 minutes. The script runs to about 3 minutes 41 seconds, and to about 3 minutes 27 seconds without shot 3.
- Watch the take once. Check that no key, no private file name and no unrelated browser tab is visible.
- Upload it to the service the submission form asks for. Check in the form which hosts are accepted and whether the video must be public or may be unlisted. Open the link in a private browser window to confirm that it plays without logging in.
- Paste the link into `submission/devpost.md` under "Links" (and commit and push again if you want the repository to carry it).

## 8. Choose the screenshots (5 min)

Four screenshots of the dashboard are in `docs/screenshots/`, each 1600 px wide, taken from the running app with every accuracy slider at 1.00 x and no API key. They were retaken during the night and show the current wording.

| File | What it shows |
|---|---|
| `dashboard_overview.png` | The page as it opens: the 3D room, the headline 0.22 mm with "Pass", the planned and delivered dose films, the table of five checks (all pass), the diagnosis panel before a survey with the caption that says the page's classifier is the smaller model, the assistant panel with its "off" note. |
| `dashboard_diagnosis.png` | Fault "Joint 1 angle sensor reads wrong" at 1 mrad: headline 1.57 mm with "Fail", two of five checks pass, the classifier answers "Joint 1 angle sensor reads wrong" at 100 % with the badge "Right". |
| `dashboard_indistinguishable.png` | Fault "Radiation source shifted on its mount" at 1 mm: all five checks pass, the classifier answers "tilted" at 53 % with the badge "Right group" and the blue note "A node survey cannot tell the answer apart from: Radiation source shifted on its mount. ... This is a limit of the survey and not of the classifier ...". |
| `dashboard_abstention.png` | No fault, random draw number 1: the classifier's "Not confident enough to name a fault" box (82.0% against the 91.3% it needs) and the badge "No answer". |

- Three screenshots of the explorer are in `docs/explorer/screens/`, each 1440 by 1100 px in the dark theme, retaken on the animated version at about 11:56 on 25 December: `explorer_break.png` (the view "Break the machine" as it opens: joint 1 angle sensor wrong by 1 mrad, the banner with "Fail" and 1.57 mm, and the animated machine early in its sweep with the joint 1 sensor ringed and the five tests along the bottom), `explorer_coverage.png` (the view "What the tests catch" with the cell of the warming arm against the arm path check selected) and `explorer_classifier.png` (the view "The classifier" with its four headline numbers). Put `explorer_break.png` first: the explorer is the working demo. The section "Screenshots for the form" of `submission/devpost.md` lists all of these files with a line each.
- Open `explorer_break.png` before you use it. If the picture shows three columns or a column of buttons on the left, it is an older page: retake all three with `make explorer` running in another terminal (or take them by hand at any size). The assistant tested this command in this form on this Mac, against another port and folder; it takes the light theme also when the system is dark:

```bash
cd ~/Downloads/RadoTester
for v in break coverage classifier; do
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --hide-scrollbars \
    --user-data-dir="$(mktemp -d)" --window-size=1440,1100 --virtual-time-budget=10000 \
    --blink-settings=preferredColorScheme=1 \
    --screenshot="docs/explorer/screens/explorer_$v.png" "http://127.0.0.1:8765/#$v"
done
```

- The current three files are in the dark theme, and the documents describe them so. The command above takes the light theme; to keep the dark theme, write `preferredColorScheme=0` in place of `preferredColorScheme=1` (not tested by the assistant), or change "dark theme" to "light theme" in `submission/devpost.md` and `docs/explorer/README.md` after a light retake. The stage itself is dark in both themes.
- The README shows `explorer_coverage.png` and `explorer_classifier.png` in its screenshots table, so if you retake the files, do it before the push of step 5.
- Add the figures from `docs/assets/` that tell the story fastest: `hero.png`, `coverage_matrix.png`, `undetected_faults.png`, `diagnosis_confusion.png`.
- Optional, taken by hand: the assistant answering. None of the four dashboard screenshots shows it, because they were taken without a key. Run `make app` with your key set, choose the fault "Target finding becomes jittery", press "Run a node survey and diagnose", then "Explain these results". When the text has finished, capture the lower part of the page (on a Mac: Shift-Command-4, then drag over the panels "What is the likely cause?" and "Ask about these results"). Keep the grey caption that says the text is generated and may be wrong in the picture.

## 9. Paste the text into the form and submit (20 min)

`submission/devpost.md` is long (about 9,700 words with its references). Paste section by section, and use the short versions where a field is tight.

| Form item | Section of `devpost.md` |
|---|---|
| Project name | "Project name" |
| Tagline or short description | "Tagline"; for a longer field, "One-paragraph version" or "Three bullet version" |
| Overview | "Elevator pitch" and "Overview" |
| Problem and solution | "The problem", "The solution", "How it works" |
| Working demo link | The public explorer link of step 3; "Working demo: the explorer" describes the page. Without a link (step 3, option C), the demo video meets the form's "demo link or demo video" requirement |
| Demo video | The video link from step 7 |
| AI implementation, AI integration and responsible use | "AI implementation" and "AI integration and responsible use" |
| What is original, results, challenges, limits, next steps | The sections of those names |
| How the entry meets the judging criteria | "How this entry addresses the judging criteria" (innovation and originality 25 %, technical implementation 25 %, real-world impact 20 %, AI integration and responsible use 15 %, user experience and presentation 15 %) |
| Built with | "Built with" |
| Screenshots | Step 8; "Screenshots for the form" |
| Source repository with documentation and setup | https://github.com/AJAKsecretAgent/RadoTester/tree/SlayHacks ; "How to run it" |
| AI tools disclosure | "Disclosure of AI assistance", placed where the rules ask (step 10) |

- If a section cites references such as [1] or [5], paste the "References" list at the end of the same field, or remove the bracketed numbers.
- Keep the sentence "It is a research and teaching simulation, not clinical software" somewhere near the top of the form.
- Read what you paste. You will be asked about it. Change anything that does not sound like you, but do not change a number without its source (table below).
- Do not paste an HTML comment into the form. `grep -n "<!--" submission/devpost.md` lists the lines that hold one (the explorer marker of step 3, as long as it has not been replaced).
- Before submitting, open the preview and click every link, the explorer link first.
- Submit, then check the confirmation page or e-mail.

## 10. Two rule checks that only you can make (10 min)

These two points must be checked in the hackathon's own rules or with its organisers. This file does not know what the rules say.

- **Work done before the event start.** Find out whether projects, or parts of them, may have been started before the official start. The facts to compare with the rule: the repository's first commit is dated 23 December 2026, 20:26 local time, and the commits that built the simulator are dated 24 and 25 December (`git log --date=iso`). If the rules require it, say in the form what existed before the start.
- **Disclosure of AI tools.** Find out whether, where and how the use of AI tools must be disclosed. `submission/devpost.md` has a disclosure section ("Disclosure of AI assistance"): it says that the code, the tests, the explorer and the documentation were written with AI coding assistance under your direction, that the reviews and audits were made by AI agents and not by people, and that no medical physicist has reviewed the work. Confirm that it describes every AI tool you used, and put it wherever the rules ask for it. If the rules restrict AI-written code, raise that with the organisers before submitting.

## Which number comes from which file

If a figure, the model card or the explorer's data is regenerated after this list was written, compare these again before you record and before you paste. This command lists every commit that touched them:

```bash
git log --format="%ad %h %s" --date=iso -- docs/assets docs/model_card.md docs/explorer/data configs
```

| Number in the text | Where to read the current value |
|---|---|
| "21 K*" for thermal growth under the annual test only; "2 mm*" for jittery target finding; "91 %" and "89 %" for the shift of one camera; "94 %*" and "93 %*" for the tilt of one camera; "2 mrad*" as the one cell of delivery QA; the laser check's two faults; the days to detection; 0 of 500 and 0 of 100 false alarms with the bounds 0.8 % and 3.7 % | `docs/assets/coverage_matrix.png`, cells and notes |
| The counts of trials that pass all five tests (4, 11, 10, 37 and the others); the mean loss of target coverage in them, whose largest value in this run is 0.48 points (a sample value, not a bound); "all trials: 5.20" for the tilt of both cameras | `docs/assets/undetected_faults.png` |
| The exact counts: 457 of 500 and 89 of 100 (shift of one camera), 472 of 500 (tilt of one camera), 478 of 500 (thermal growth at 21 K), 479 of 500 (out-of-date calibration), 92.2 %, 94.6 % and 96.2 % (jittery target finding at 1.6, 1.8 and 2.0 mm), 0.57 mm and 0.86 mm, 0.15 and 0.46 points, 1.10 points, "14 of the 17 faults", "6.8 % to 94.6 %" | `docs/explorer/data/coverage.json` (fields `failed`, `passed_all`, `slip`) |
| 500 and 100 trials, ten sizes, the 95 % level | `configs/coverage.yaml` |
| 88.9 % [88.1 to 89.7] of 6000 trials; 0.8 and 3.0 points from 300 trials; 0 of 6000 and 0 of 300 false alarms; 11 of 500 with the root mean square alone; the 8.4 points of the first version | Independent checks and the earlier version; not in the repository. The text marks each as such. |
| 83.3 % [82.5 to 84.1], 95.9 % [95.4 to 96.3] | Caption of `docs/assets/diagnosis_confusion.png` |
| Every other classifier number: the baselines 71.5 %, 13.8 % and 5.6 %; 91.7 %; the three pairs with 56.6 %, 63.4 %, 59.7 %, 59.2 %, 68.7 %, 47.6 %, 51.0 % and 76.0 %; the abstention shares; the dashboard's model with 81.7 %, 94.4 %, 83.6 %, 98.8 %, 64.6 % and 75.0 % | `docs/model_card.md` |
| The error budget, the end-to-end histogram, shift against blur | `docs/assets/error_budget.png`, `e2e_histogram.png`, `systematic_vs_random.png` |
| The dashboard numbers in the video script (0.22, 0.54, 0.74, 0.25, 3.02, 1.62, 96 %, 53 %, 90.6 % and 91.3 %) | The running app (step 7) |
| The explorer's numbers in shot 9 of the video script (1.57, 0.46, 0.73 and 1.01 mm; the tests that fail; the classifier's verdicts) | `docs/explorer/data/scenarios.json` |
| What a request to the language model holds; the limit of 8000 tokens; the model id | `src/radotester/assistant.py` |
| The 13 live requests of 25 December: one test request (first text after about 6 seconds, complete after about 12 seconds, 1,743 characters) and two rounds of six recorded explanations, the first of which was discarded | The hand-over note. The six answers of the second round are in `docs/explorer/data/assistant_answers.json`; the test request and the discarded round are not in the repository |
| "2,393 tests", "just under 4 minutes" (3 minutes 46 seconds), "about 9 minutes" (all 11 figures in 9 minutes 5 seconds) | The assistant's full runs on the quiet machine at about 04:00 on 25 December; the hand-over note. The last line of `make test` prints the count |

## After the submission: later work

Nothing here is needed for the submission. Do these after it, one at a time.

- [ ] **Gravity sag as an error source.** The arm's joints and links bend a little under the arm's own weight and the weight of the radiation source, so the source sits lower than the kinematics say, by an amount that depends on the pose. It is not modelled yet. Add it on `main`, as part of the kinematics milestone, with stiffness values read from `configs/` with a source comment, or `TODO(verify)` and a conservative placeholder where no source is found, plus tests. On `SlayHacks` it would change every simulated number (error budget, coverage study, classifier study, explorer data), so it belongs in the redo on `main`, not in the submission.
- [ ] **Redo milestones M3 to M7 on `main`**, one at a time with a stop and report after each, using `SlayHacks` as a draft.
- [ ] **The recording script stays local.** `scripts/record_assistant_answers.py` is ignored by git from 25 December on, but earlier pushed commits still hold it. Rewrite the history only if it must disappear from GitHub entirely; nothing in it is secret.
