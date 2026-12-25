// View 5, "Trust and limits": how the work was checked, what it cannot
// say, how AI was used, and where to read more. The statements quote the
// project's README, model card and audit reports; the numbers that are not
// in the data files are the constants below, each with its source.

import { CORRECTED_ANSWERS } from "./view-break.js";
import { count, el, pct } from "./util.js";

// Every link out of this page goes to the repository on its branch; the
// documents it names are not among the files of the page.
const REPOSITORY = "https://github.com/AJAKsecretAgent/RadoTester/tree/SlayHacks";
const BRANCH = "SlayHacks";

// The last full run of the project's checks, made on 25 December 2026 on an
// idle 10-core laptop and reported with the hand-over of the project.
const FINAL_RUN = {
  date: "25 December 2026",
  tests: "2,393",
  testTime: "3 minutes 46 seconds",
  lintFiles: 137,
  typedFiles: 80,
  figures: 11,
  figureTime: "9 minutes 5 seconds",
};

// How the assistant's answers were recorded: one test request, then two
// rounds of one request per prepared machine. In the discarded first round
// four answers said that the classifier reads the test results and the other
// two that it matches a fault to them, so the page says "most".
const RECORDING = {
  requests: 13,
  testRequests: "one",
  rounds: "two",
  wrongInFirstRound: "Most",
  tokenLimit: "8,000",
};

// Small counts are written as words inside the sentences of this view.
const WORDS = ["none", "one", "two", "three", "four", "five", "six"];

function words(value) {
  return WORDS[value] || String(value);
}

function capital(text) {
  return text.replace(/^./, (letter) => letter.toUpperCase());
}

function link(path, text) {
  return el("a", { href: `${REPOSITORY}/${path}` }, text);
}

function item(title, ...body) {
  return el("li", {}, el("b", {}, title), " ", body);
}

export function createTrustView(root, data) {
  const { meta, classifier, scenarios } = data;
  const abstention = classifier.abstention;
  const recorded = (data.answers || []).filter((entry) => entry.answer !== null);
  const stories = words(scenarios.stories.length);
  const reports = meta.reports
    .map((report) => report.citation.replace(/^.*?\(\d{4}[^)]*\),\s*/, ""))
    .map((citation, index) => el("li", {}, `${capital(meta.reports[index].name)} behind the limits: `, citation));

  root.append(
    el("h1", {}, "Trust and limits"),
    el("p", { class: "lead" }, "A research and teaching simulation: not a medical device and not for clinical use."),
    el(
      "div",
      { class: "two-up" },
      el(
        "section",
        { class: "stack", "aria-labelledby": "checked-heading" },
        el("h2", { id: "checked-heading" }, "How this was checked"),
        el(
          "ul",
          { class: "points" },
          item(
            "Tests.",
            `${FINAL_RUN.date}: all ${FINAL_RUN.tests} tests pass in ${FINAL_RUN.testTime} on an idle 10-core laptop, property-based tests included. Style check clean on ${FINAL_RUN.lintFiles} files, strict type check on ${FINAL_RUN.typedFiles}.`,
          ),
          item(
            "Python 3.11.",
            `Local runs used 3.12. A fresh clone on 3.11, with the older NumPy and SciPy that the lock file selects, passes the style check, the type check and all ${FINAL_RUN.tests} tests. The figures were not regenerated there.`,
          ),
          item("GitHub.", "A workflow runs the same checks on this branch. Its result was not known when this page was written."),
          item(
            "Known answers.",
            "With every error off, the dose lands on the plan to 3 \u00d7 10\u207b\u00b9\u00b3 mm. A rigid shift of up to 2 mm is read back from the films to about 0.02 mm.",
          ),
          item(
            "Reference code.",
            "One reviewer's own kinematics, imaging, dose and metric code agreed with the package to 2.4 \u00d7 10\u207b\u00b9\u00b9 mm on the beams. It found that the blur measure read a pure shift as up to 0.06 mm of blur. Fixed: the plan now reads 2.77 mm, not 2.82 mm.",
          ),
          item(
            "Three audits",
            "of the classifier, the coverage study, and key handling and security overturned five things:",
            el(
              "ul",
              {},
              el("li", {}, "a ranking of unnoticed harm that averaged over occurrences a test catches;"),
              el("li", {}, "two coverage results on the 95 % threshold that did not hold with other seeds;"),
              el("li", {}, "the claim that all three confused pairs are limits of the survey: two are equivalent in kind, one is a limit of this network;"),
              el("li", {}, "a linear model as the only baseline;"),
              el("li", {}, "a dashboard that listened on every network interface."),
            ),
            "A second independent agent checked each fix.",
          ),
          item(
            "Other seeds.",
            "An independent coverage run: 6,000 trials of the three tests without film and 300 paired trials. In the 6,000, no entry reported as decided came out on the other side of 95 %.",
          ),
          item(
            "Replication.",
            "The pair rule was revised with a test confusion matrix in view. The protocol was then frozen and the classifier study repeated on a new seed: the headline numbers moved by 0.9 points or less.",
          ),
          item(
            "Recomputed.",
            el("code", {}, "make explorer-data"),
            ` recomputes this page's data from the configuration files and seeds (scenarios ${meta.seeds.scenario}, coverage ${meta.seeds.coverage}, figures ${meta.seeds.figure}, classifier ${meta.seeds.classifier}). `,
            `A fresh run matched all 24 computed data files; the 25th holds the recorded answers. All ${FINAL_RUN.figures} figures were regenerated in ${FINAL_RUN.figureTime} on the same laptop.`,
          ),
          item(
            "Not recomputed.",
            "The recorded language-model answers, and the few numbers marked as an independent check or as measured for an audit. Identical results on another operating system, processor or library version are not claimed.",
          ),
          item("Reviewers.", "All were separate AI agents, not people. Their scripts are not in the repository; the tests and corrections they led to are."),
        ),
      ),
      el(
        "div",
        { class: "stack" },
        el(
          "section",
          { class: "stack", "aria-labelledby": "limits-page-heading" },
          el("h2", { id: "limits-page-heading" }, "What this cannot tell you"),
          el(
            "ul",
            { class: "points" },
            item(
              "A generic machine.",
              "A generic six-joint arm of no manufacturer; the imaging geometry is illustrative. Nothing here supports conclusions about a specific system.",
            ),
            item("A simplified dose.", "Geometric only: no scatter, no differences between tissues, no error in the dose itself."),
            item("No patient motion.", "The target stands still."),
            item("Assumed sizes.", "The error budget, fault ranges, survey noise and 95 % detection level are this project's choices."),
            item("One fault at a time.", "Faults are never combined, and what passes all five tests is counted as if they ran on one day."),
            item(
              "A different end-to-end measure.",
              "The simulator measures from the planned dose's own centre; the published film method, from the target's geometric centre.",
            ),
            item(
              "A survey no clinic measures.",
              `The survey of all ${meta.nodes.count} beam positions is simulated, not a routine QA test. The classifier knows only its simulator; its accuracy says nothing about real machines.`,
            ),
            item(
              "No medical physicist reviewed this.",
              "All review was by AI agents. The findings are hypotheses; checking them needs real QA records.",
            ),
            item(
              "Not clinical software.",
              "Never use it to decide whether a real machine may treat, to plan or check a treatment, or in place of a QA test. It holds no patient data.",
            ),
          ),
        ),
        el(
          "section",
          { class: "stack", "aria-labelledby": "next-heading" },
          el("h2", { id: "next-heading" }, "Read more"),
          el(
            "ul",
            { class: "points" },
            el("li", {}, el("a", { href: REPOSITORY }, "The repository"), `, branch ${BRANCH}, ${meta.package.name} ${meta.package.version}: simulator, tests, and configuration files with a source for every value.`),
            el("li", {}, link("README.md", "The README"), ": results, figures, install and run, references."),
            el("li", {}, link("docs/model_card.md", "The model card"), " of the classifier."),
            el("li", {}, link("docs/frames.md", "Conventions and limits of the model"), ": frames, units, what the simulator leaves out."),
            el("li", {}, link("docs/explorer/DATA.md", "The data of this page"), ": every file and field."),
            el("li", {}, "The local dashboard: ", el("code", {}, "make app"), " gives every error source a slider and trains a classifier on the spot."),
            reports,
          ),
        ),
      ),
    ),
    el(
      "section",
      { class: "stack", "aria-labelledby": "ai-heading" },
      el("h2", { id: "ai-heading" }, "How AI was used"),
      el(
        "ul",
        { class: "points points-wide" },
        item(
          "A classifier that can decline.",
          `It answers only above a confidence level fixed in advance, leaving ${pct(1 - abstention.answered.value)} of test surveys and ${pct(abstention.unanswered[0].value)} of fault-free machines unanswered.`,
        ),
        item(
          "A model card",
          `states its purpose, its data (${count(classifier.set_sizes.train)} training, ${count(classifier.set_sizes.validation)} validation and ${count(classifier.set_sizes.test)} test surveys, all simulated), the guard against leakage, and where it fails.`,
        ),
        item(
          "Recorded explanations.",
          `The assistant ran against the real service ${RECORDING.requests} times through the project's own code: ${RECORDING.testRequests} test request and ${RECORDING.rounds} rounds of ${stories} explanations.`,
        ),
        item(
          "A discarded first round.",
          `${RECORDING.wrongInFirstRound} of its ${stories} answers said the classifier reads the QA test results. It reads the node survey. The project's instructions had described it as matching a fault to the test results.`,
          ` That wording was corrected, sentences on what the classifier reads and on confused pairs were added, and all ${stories} were recorded again.`,
        ),
        recorded.length
          ? item(
              "The second round",
              `is shown here: recorded on ${recorded[0].recorded_on} with `,
              el("b", {}, recorded[0].model),
              ` and a limit of ${RECORDING.tokenLimit} tokens. None was cut short, declined or taken over by a substitute model.`,
            )
          : null,
        item(
          "The reviewer's check.",
          `A reviewer (an AI agent, not a person) compared every number and statement of the ${stories} answers with the documents the model was given. The numbers agree.`,
          ` ${capital(words(CORRECTED_ANSWERS.length))} answers hold a statement that is wrong or goes beyond its document; each carries a reviewer's note under the text, which is left as recorded.`,
        ),
        item("No live model.", `This page never calls a language model. Two rounds of ${stories} answers are not an evaluation of the assistant.`),
        item(
          "The local dashboard's assistant",
          "is optional and off without a key. This page does not use it.",
          el(
            "details",
            {},
            el("summary", {}, "What it sends, and how the key is handled"),
            el(
              "p",
              {},
              "Each question is one request to the Anthropic API. The SDK repeats it up to twice after a temporary failure. It holds:",
            ),
            el(
              "ul",
              {},
              el("li", {}, "the assistant's fixed instructions, the question, and the earlier questions and answers of the conversation;"),
              el(
                "li",
                {},
                "the page's results as one JSON document: simulated numbers, pass or fail flags, labels, tolerances, slider settings, the injected fault, the seed, and the classifier's diagnosis if one was run;",
              ),
              el("li", {}, "whatever is typed into the question box, as typed;"),
              el("li", {}, "the SDK's own headers: its version, the Python version, the operating system family and the processor architecture."),
            ),
            el("p", {}, "No file path, user name or host name is sent. The simulator holds no patient data."),
            el(
              "p",
              {},
              "The key comes from an environment variable or a git-ignored file and travels only in the authorization header. The code puts it in no prompt, page or file.",
            ),
            el("p", {}, "The dashboard has no login, so it is served to its own computer only."),
          ),
        ),
        item(
          "Built with AI assistance.",
          "AI coding assistance wrote the code under the owner's direction, and all review was by AI agents. The README says both.",
        ),
      ),
    ),
  );

  return { show: () => {} };
}
