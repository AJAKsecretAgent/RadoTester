# RadoTester: what is left to do before submitting

Deadline: today, 5 PM US Eastern. The steps below take about two hours and a quarter in total. Aim to press "submit" by 4 PM, so that a failed upload or a rule question still leaves an hour.

The last commit (`57e24dc`, "CI SlayHacks", 25 December, 01:37) is already on GitHub: this clone records its push at 01:37. Nothing has been committed or pushed since. Everything changed after that commit is in the working tree, and the assistant that prepared these files leaves committing, pushing, sharing a public link and submitting to you: everything in this list is yours to do. The pushed commit holds an earlier `README.md` and earlier `submission/` files with claims that were corrected later in the night, so the branch on GitHub shows the outdated text until the push of step 5.

| # | Step | Time |
|---|---|---|
| 1 | Read the hand-over note in the chat | 5 min |
| 2 | Open the explorer locally and click through it | 10 min |
| 3 | Choose how the judges reach the explorer, and paste the link | 10 min |
| 4 | Run the checks if anything was edited | 10 min |
| 5 | Commit, push the branch, and look at it on GitHub | 15 min |
| 6 | Look at the Actions tab | 2 min |
| 7 | Record and upload the video | 50 min |
| 8 | Choose the screenshots | 5 min |
| 9 | Paste the text into the form and submit | 20 min |
| 10 | Two rule checks that only you can make | 10 min |

Step 10 is last because nothing else depends on it, but it could change what you submit. Read the hackathon's rules while the tests of step 4 are running.

## 1. Read the hand-over note in the chat (5 min)

- The last message of the assistant in the chat says what was done overnight, what was measured at the end (the number of tests, the run times, the Python 3.11 check) and what is still open. Where that note and this file disagree, the note is newer.
- If the explorer page was published privately on your Claude account, the note also gives its address (step 3, option A).

## 2. Open the explorer locally and click through it (10 min)

```bash
cd ~/Downloads/RadoTester
export PATH="$HOME/.local/bin:$PATH"
make explorer
```

- Open http://127.0.0.1:8765/ in a browser. The page is served to this computer only. Stop it with Ctrl-C when you are done.
- Pick two or three faults and move the size. Check that the dose films, the five checks, the map of the node survey and the classifier's answer change, and that nothing on the page looks broken.
- Open the other views: the coverage matrix with its detection curves, the classifier's evaluation, the error budget, the limits.
- Open one of the six scenarios that has an explanation from the assistant, and check that it is labelled as a recorded answer. If no scenario shows an explanation, the answers were not recorded (`docs/explorer/data/assistant_answers.json` is then an empty list). In that case take the sentences about recorded answers out of `submission/devpost.md` ("Working demo: the explorer", "What was tested", the bullet "Recorded answers are labelled as recorded", the Limitations bullet on the assistant, and the words "and the recorded explanations in the explorer" in "Disclosure of AI assistance"), and leave out the last sentence of shot 9 in the video.
- You will be asked about this page. It is the working demo of the submission.

## 3. Choose how the judges reach the explorer, and paste the link (10 min)

Either option is enough. You do not need both.

**Option A: the page on your Claude account.** This option exists only if the hand-over note gives the address of a private page with the explorer on your Claude account. Open that page, open its share menu, and share it as a public link. Copy the link.

**Option B: GitHub Pages.** After the push of step 5, on GitHub go to the repository's Settings, then Pages. Under "Build and deployment" choose "Deploy from a branch", branch `SlayHacks`, folder `/docs`, and save. The repository must be public. After a minute or two the explorer is served at the `/explorer/` path of the site, which for this repository has the form https://ajaksecretagent.github.io/RadoTester/explorer/ (the Pages settings page prints the address of the site once it is built; add `explorer/` to it). If the page opens without its data, add an empty file named `.nojekyll` to `docs/`, commit, push and try again.

**Paste the link** in the two places where this line stands:

```bash
grep -n "EXPLORER_LINK" README.md submission/devpost.md
```

- Replace the whole line `<!-- EXPLORER_LINK -->` with the link, in `README.md` and in `submission/devpost.md` (section "Working demo: the explorer"). The line is an HTML comment and shows nothing on GitHub, so a line that was not replaced leaves the judges without a link.
- With option B the address is known before the push, so you can paste it now and confirm it after step 5.
- **Before you submit, open the link in a private browser window**, where you are not logged in to anything. Pick a fault and move the size. If the page works there, it works for a stranger. If it asks you to log in or shows an error, the judges would see the same: fix the sharing setting or use the other option.

## 4. Run the checks if anything was edited (10 min)

If you changed nothing but the link line in `README.md` and `devpost.md`, you can skip this step: the hand-over note gives the last full run. If you edited code, configs or tests, all three commands must end without an error:

```bash
export PATH="$HOME/.local/bin:$PATH"
make lint && make typecheck && make test
```

- `make test` takes about 4 minutes on an idle ten-core laptop and should report more than 2,300 tests passed. If the count has fallen below 2,300, change "More than 2,300 automated tests" in `submission/devpost.md` and the count in `README.md`.

## 5. Commit, push the branch, and look at it on GitHub (15 min)

```bash
cd ~/Downloads/RadoTester
git status
git diff --stat
```

- Look at what changed and what is new. New since the last commit: the explorer (`docs/explorer/`, `configs/explorer.yaml`, `scripts/export_explorer.py`, `scripts/record_assistant_answers.py`, `src/radotester/explorer.py`, their tests), the corrected coverage figures and model card, the retaken screenshots, and the rewritten `README.md` and `submission/` files.
- Confirm that the private files are ignored. This command must print two lines, `token.txt` and the name of the PDF in the project folder, and `git status` must not list either of them, nor any other file you do not mean to publish:

```bash
git check-ignore token.txt *.pdf
```

- Then commit and push. The assistant leaves both to you.

```bash
git add -A
git status            # last look: only files you mean to publish; no token.txt, no PDF
git commit -m "Add the explorer, the audit corrections and the submission pack"
git push origin SlayHacks
```

- Open https://github.com/AJAKsecretAgent/RadoTester/tree/SlayHacks in a private browser window. If it does not open, the repository is private: on GitHub go to Settings, General, "Danger Zone", "Change repository visibility", and make it public.
- Check that the README renders: the Mermaid diagram near the top is drawn as a diagram and not shown as code, the figures from `docs/assets/` and the two screenshots from `docs/screenshots/` are displayed, the explorer link works, and the link to `docs/model_card.md` opens.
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
- The commit pushed at 01:37 already held this trigger, so that push probably started a first run; the assistant does not open GitHub and has not seen its result. Your push of step 5 starts another one. Every result quoted in the text was produced on this Mac; see the hand-over note for what the assistant could check for Python 3.11.
- Do not wait for it. A red cross there on Linux or on Python 3.11 is a known open risk and does not block the submission. The "Limitations" section of `submission/devpost.md` already says that no result of the workflow had been seen and that Linux and Python 3.11 count as untested.
- If the run of your own push has finished and is green when you fill in the form, you may change that sentence to say that the checks pass on Linux with both Python versions. If it failed or is still running, leave the sentence as it is. A result of the earlier run says nothing about the code you push in step 5.

## 7. Record and upload the video (50 min)

- **Two-minute check of the assistant first.** Run `make app`, wait for the page, and in the panel "Ask about these results" press "Explain these results" or ask one question. The key must be in place (the environment variable `ANTHROPIC_API_KEY`, or the git-ignored file `token.txt`). The assistant was run against the real service during the night and worked. If an error sentence appears now, record shot 8 with the fallback line given in the script. This sends the results on the page to Anthropic's API and uses your key. Never show `token.txt` or the key on screen.
- Follow `submission/video_script.md`: the shot table, then the recording tips. Read the voice-over once aloud with a timer.
- Start the app two minutes early and wait until the button "Run a node survey and diagnose" is visible, so that the classifier's start-up training is not on camera. Have the explorer open in a second tab for shot 9.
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

- If the folder `docs/explorer/screens/` exists, it holds screenshots of the explorer. Put one of them first: the explorer is the working demo.
- Add the figures from `docs/assets/` that tell the story fastest: `hero.png`, `coverage_matrix.png`, `undetected_faults.png`, `diagnosis_confusion.png`.
- Optional, taken by hand: the assistant answering. None of the four dashboard screenshots shows it, because they were taken without a key. Run `make app` with your key set, choose the fault "Target finding becomes jittery", press "Run a node survey and diagnose", then "Explain these results". When the text has finished, capture the lower part of the page (on a Mac: Shift-Command-4, then drag over the panels "What is the likely cause?" and "Ask about these results"). Keep the grey caption that says the text is generated and may be wrong in the picture.

## 9. Paste the text into the form and submit (20 min)

`submission/devpost.md` is long (about 8,600 words with its references). Paste section by section, and use the short versions where a field is tight.

| Form item | Section of `devpost.md` |
|---|---|
| Project name | "Project name" |
| Tagline or short description | "Tagline"; for a longer field, "One-paragraph version" or "Three bullet version" |
| Overview | "Elevator pitch" and "Overview" |
| Problem and solution | "The problem", "The solution", "How it works" |
| Working demo link | The explorer link you pasted in step 3; "Working demo: the explorer" describes it |
| Demo video | The video link from step 7 |
| AI implementation, AI integration and responsible use | "AI implementation" and "AI integration and responsible use" |
| What is original, results, challenges, limits, next steps | The sections of those names |
| How the entry meets the judging criteria | "How this entry addresses the judging criteria" (innovation and originality 25 %, technical implementation 25 %, real-world impact 20 %, AI integration and responsible use 15 %, user experience and presentation 15 %) |
| Built with | "Built with" |
| Screenshots | Step 8 |
| Source repository with documentation and setup | https://github.com/AJAKsecretAgent/RadoTester/tree/SlayHacks ; "How to run it" |
| AI tools disclosure | "Disclosure of AI assistance", placed where the rules ask (step 10) |

- If a section cites references such as [1] or [5], paste the "References" list at the end of the same field, or remove the bracketed numbers.
- Keep the sentence "It is a research and teaching simulation, not clinical software" somewhere near the top of the form.
- Read what you paste. You will be asked about it. Change anything that does not sound like you, but do not change a number without its source (table below).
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
| The explorer's scenario numbers in the recording tips | `docs/explorer/data/scenarios.json` |
| What a request to the language model holds; the limit of 8000 tokens; the model id | `src/radotester/assistant.py` |
| The live request of 25 December (first text after about 6 seconds, complete after about 12 seconds, 1,743 characters) | The hand-over note; the record is not in the repository |
| "More than 2,300 automated tests", "about 4 minutes", "about 10 minutes" | The last line of `make test`; the hand-over note |
