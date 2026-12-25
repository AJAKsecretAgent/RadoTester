# RadoTester: what is left to do before submitting

Deadline: today, 5 PM US Eastern. The steps below take about two and a half hours in total. Aim to press "submit" by 4 PM, so that a failed upload or a rule question still leaves an hour.

Nothing in this list has been done for you. The assistant that prepared these files never commits, pushes or publishes.

| # | Step | Time |
|---|---|---|
| 1 | Check two hackathon rules | 10 min |
| 2 | Read the submission text | 15 min |
| 3 | Review, check, commit and push the branch | 20 min |
| 4 | Make the repository reachable for judges | 5 min |
| 5 | Test the assistant once (optional) | 5 min |
| 6 | Record the video | 45 min |
| 7 | Upload the video | 15 min |
| 8 | Choose the screenshots | 5 min |
| 9 | Fresh-clone check | 10 min |
| 10 | Fill in the form and submit | 20 min |

## 1. Check two hackathon rules (10 min)

These two points must be checked in the hackathon's own rules or with its organisers. This file does not know what the rules say.

- **Work started before the event.** Find out whether projects, or parts of them, may have been started before the official start. The facts to compare with the rule: the repository's first commit is dated 23 December 2026, 20:26 local time, and the commits that built the simulator are dated 24 and 25 December (`git log --date=iso`). If the rules require it, say in the form what existed before the start.
- **Disclosure of AI tools.** Find out whether, where and how the use of AI coding tools must be disclosed. `submission/devpost.md` ends with a disclosure paragraph ("Disclosure of AI assistance"). Put it wherever the rules ask for it. If the rules restrict AI-written code, raise that with the organisers before submitting.

## 2. Read the submission text (15 min)

- Read `submission/devpost.md` from top to bottom. You will be asked about it. Change anything that does not sound like you.
- Read `submission/video_script.md` once aloud with a timer.
- Check that `README.md` on the branch is the full project README and not a short placeholder. It was being finished separately while these files were written.
- Check whether the figures or the model card changed after these files were checked. A review of the coverage study and of the classifier was being applied to the code while this list was written, and it may regenerate both. The numbers in `devpost.md` and in the video script were compared with the figures of 25 December, 00:26 to 00:34, and with the model card of 00:04. This command lists every later commit that touched them:

```bash
git log --since="2026-12-25 00:35" --format="%ad %h %s" --date=iso -- docs/assets docs/model_card.md configs
```

  If it prints nothing and `git status` shows none of those files as modified, the numbers stand. If it prints a commit, compare these again before recording:

| Number in the text | Where to read the current value |
|---|---|
| 21 K, "only by the annual path verification", 1.6 mm for jittery target finding, "one fault at one size" for delivery QA, the laser check's two faults | `docs/assets/coverage_matrix.png` |
| 89 %, 1.8 mm, "13 of the 17 faults", "8 % to 94 %" | `docs/assets/undetected_faults.png` |
| 83.3 % [82.5 to 84.1], 95.9 % [95.4 to 96.3] | caption of `docs/assets/diagnosis_confusion.png` |
| every other classifier number, the baselines, the three pairs and what is said about them, the abstention shares | `docs/model_card.md` |
| 100 trials, ten sizes, 95 % level | `configs/coverage.yaml` |
| the dashboard numbers in the video script | the running app (step 6) |

## 3. Review, check, commit and push the branch (20 min)

```bash
cd ~/Downloads/RadoTester
git status
git diff --stat
```

- Look at what changed and what is new. New from this step of the work: `submission/` (three files) and `docs/screenshots/` (four PNG files).
- Run the checks on the tree you are about to commit. Other files (`README.md`, `src/radotester/assistant.py`, `tests/test_assistant.py`) were still being edited while this list was written, so the last full test run is older than the tree. All three commands must end without an error:

```bash
export PATH="$HOME/.local/bin:$PATH"
make lint && make typecheck && make test
```

- Confirm that the private files are ignored and will not be committed. This command must print two lines: `token.txt` and the name of the PDF in the project folder. `git status` must not list either of them, nor any other file you do not mean to publish.

```bash
git check-ignore token.txt *.pdf
```

- Then commit and push:

```bash
git add -A
git status            # last look: only files you mean to publish; no token.txt, no PDF
git commit -m "Add the submission pack and dashboard screenshots"
git push origin SlayHacks
```

## 4. Make the repository reachable for judges (5 min)

- Open https://github.com/AJAKsecretAgent/RadoTester/tree/SlayHacks in a private browser window, not logged in. If it does not open, the repository is private: on GitHub go to Settings, General, "Danger Zone", "Change repository visibility", and make it public.
- A judge who opens the bare repository address sees the default branch. If the default branch is not `SlayHacks`, either submit the `/tree/SlayHacks` link above, or change the default branch under Settings, Branches. Check which README a logged-out visitor sees first.
- Check that the README's figures and `docs/model_card.md` display on GitHub.
- Do not expect a green tick from the "Actions" tab. The workflow in `.github/workflows/ci.yml` starts on a push to `main` and on a pull request only, so a push to `SlayHacks` alone does not run it. If a pull request from `SlayHacks` is open, note whether its checks passed. Step 9 is the check that counts either way.

## 5. Test the assistant once (optional, 5 min)

The language-model assistant was built and tested against a scripted stand-in for the service. No request has been sent to the real service so far. If you want it in the video:

```bash
make app
```

- Wait for the page, press "Explain these results" in the panel "Ask about these results", and read the answer.
- If an error sentence appears (for example that the key was not accepted, or the model was not found), record the video without shot 8. Nothing else depends on the assistant.
- If it works, change the bullet in the "Limitations" section of `submission/devpost.md` that says the assistant has been run only against a scripted stand-in: say that it was tried once against the real service, and keep the sentence that its answers were not evaluated.
- This sends the numbers on the page to Anthropic's API and uses your key. Never show `token.txt` or the key on screen.

## 6. Record the video (45 min)

- Follow `submission/video_script.md`: the shot table, then the recording tips.
- Start the app two minutes early and wait until the button "Run a node survey and diagnose" is visible, so that the classifier's start-up training (about 20 seconds, longer on a busy machine) is not on camera.
- Rehearse once, press "Reset everything", then record.
- Check the length: it must be between 2 and 4 minutes. The script runs to about 3 minutes 13 seconds without the assistant shot.
- Watch the take once. Check that no key, no private file name and no unrelated browser tab is visible.

## 7. Upload the video (15 min)

- Upload it to the service the submission form asks for. Check in the form which hosts are accepted and whether the video must be public or may be unlisted.
- Open the link in a private browser window to confirm that it plays without logging in.
- Paste the link into `submission/devpost.md` under "Links" (and commit and push again if you want the repository to carry it).

## 8. Choose the screenshots (5 min)

Four screenshots of the dashboard are in `docs/screenshots/`, each 1600 px wide, taken from the running app with its default settings and no API key:

| File | What it shows |
|---|---|
| `dashboard_overview.png` | The page as it opens: the 3D room, the headline 0.22 mm with "Pass", the planned and delivered dose films, the table of five checks (all pass), the diagnosis panel before a survey, the assistant panel with its "off" note. |
| `dashboard_diagnosis.png` | Fault "Joint 1 angle sensor reads wrong" at 1 mrad: headline 1.57 mm with "Fail", three of five checks fail, the classifier answers "Joint 1 angle sensor reads wrong" at 100 % with the badge "Right". |
| `dashboard_indistinguishable.png` | Fault "Radiation source shifted on its mount" at 1 mm: all five checks pass, the classifier answers "tilted" at 53 % with the badge "Right group" and the note that the survey cannot tell the two apart. |
| `dashboard_abstention.png` | No fault, random draw number 1: the classifier's "Not confident enough to name a fault" box (82 % against the 91 % it needs) and the badge "No answer". |

Add the figures from `docs/assets/` that tell the story fastest: `hero.png`, `coverage_matrix.png`, `undetected_faults.png`, `diagnosis_confusion.png`.

**Optional fifth screenshot, taken by hand: the assistant answering.** None of the four shows the assistant in use, because no live request was made while preparing them. To take one: run `make app` with your key set, choose the fault "Target finding becomes jittery", press "Run a node survey and diagnose", then "Explain these results". When the text has finished, capture the lower part of the page (on a Mac: Shift-Command-4, then drag over the panels "What is the likely cause?" and "Ask about these results"). Keep the grey caption that says the text is generated and may be wrong in the picture. Save it as `docs/screenshots/dashboard_assistant.png`.

## 9. Fresh-clone check (10 min)

After the push, check that a stranger can install and test the project from the public repository. This needs about 1 GB of free disk space for a second Python environment (the existing one is 757 MB), and the disk of this Mac is nearly full: check with `df -h ~` first.

```bash
export PATH="$HOME/.local/bin:$PATH"
CHECK="$(mktemp -d)" && cd "$CHECK" \
  && git clone --depth 1 -b SlayHacks https://github.com/AJAKsecretAgent/RadoTester.git \
  && cd RadoTester && uv sync && make lint && make typecheck && make test
echo "The clone is in $CHECK"
```

- Expected: the linter and the type checker report no problems, and the test suite passes. The last commit checked this way (73398aa, 25 December, 00:34) had 2209 tests, all passing; the run takes about 3 minutes on a quiet ten-core machine and took over 6 minutes while other jobs were running. If the count has fallen below 2,200, change "More than 2,200 automated tests" in `submission/devpost.md` and in the README.
- Optional: `make app` inside the clone. The clone has no `token.txt`, so the assistant panel shows its "off" note. That is what a judge will see.
- Afterwards free the space: `rm -rf "$CHECK"`.
- If the clone fails because the repository is private or the branch is missing, go back to steps 3 and 4.

## 10. Fill in the form and submit (20 min)

Paste from `submission/devpost.md`:

| Form item | Section of `devpost.md` |
|---|---|
| Project name | "Project name" |
| Tagline or short description | "Tagline"; for a longer field, "One-paragraph version" or "Three bullet version" |
| Overview | "Elevator pitch" and "Overview" |
| Problem and solution | "The problem", "The solution", "How it works" |
| AI implementation | "AI implementation" and "Responsible use of AI" |
| What is original, results, challenges, limits, next steps | The sections of those names |
| Built with | "Built with" |
| Working demo link or demo video | The video link. There is no hosted copy of the dashboard; it runs locally with `make app`. |
| Screenshots | Step 8 |
| Source repository with documentation and setup | https://github.com/AJAKsecretAgent/RadoTester/tree/SlayHacks ; "How to run it" |
| AI tools disclosure | "Disclosure of AI assistance", placed where the rules ask (step 1) |

- If a section cites references such as [1] or [5], paste the "References" list at the end of the same field, or remove the bracketed numbers.
- Keep the sentence "It is a research and teaching simulation, not clinical software" somewhere near the top of the form.
- Before submitting, open the preview and click every link.
- Submit, then check the confirmation page or e-mail.
