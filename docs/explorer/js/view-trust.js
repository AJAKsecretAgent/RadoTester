// View 5, "Trust and limits": how the work was checked, what it cannot
// say, how AI is used, and where to read more. The statements quote the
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
  wrongInFirstRound: "most",
  tokenLimit: "8,000",
};

// Small counts are written as words inside the sentences of this view.
const WORDS = ["none", "one", "two", "three", "four", "five", "six"];

function words(value) {
  return WORDS[value] || String(value);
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
    .map((citation, index) => el("li", {}, el("b", {}, `${meta.reports[index].name}: `), citation));

  root.append(
    el(
      "header",
      { class: "view-head" },
      el("h1", {}, "Trust and limits"),
      el(
        "p",
        { class: "lead" },
        "What stands behind the numbers on this page, what they cannot tell you, and how the project uses AI. ",
        "This is a research and teaching simulation. It is not a medical device and is not for clinical use.",
      ),
    ),
    el(
      "div",
      { class: "trust-layout" },
      el(
        "section",
        { class: "instrument", "aria-labelledby": "checked-heading" },
        el("h2", { id: "checked-heading" }, "How this was checked"),
        el(
          "ul",
          { class: "plain-list" },
          item(
            "Automated tests.",
            `On ${FINAL_RUN.date} the whole suite of ${FINAL_RUN.tests} tests passed in ${FINAL_RUN.testTime} on an idle 10-core laptop; it includes property-based tests. The style check was clean on ${FINAL_RUN.lintFiles} files and the strict type check on ${FINAL_RUN.typedFiles} source files. `,
            `Local runs used Python 3.12. In a fresh clone on Python 3.11, where the lock file selects older NumPy and SciPy releases, the style check, the strict type check and all ${FINAL_RUN.tests} tests also pass; the figures were not regenerated there.`,
            " A workflow for the same checks on GitHub exists for this branch; its result there was not known when this page was written.",
          ),
          item(
            "Two checks of the simulator against known answers.",
            "With every error switched off the simulated dose lands on the plan to 3 \u00d7 10\u207b\u00b9\u00b3 mm, and a rigid shift of up to 2 mm is read back from the films to about 0.02 mm.",
          ),
          item(
            "A first review with separate reference code.",
            "The reviewers were separate AI agents, not people. One reviewer wrote its own kinematics, imaging, dose and metric code, which agreed with the package to 2.4 \u00d7 10\u207b\u00b9\u00b9 mm on the beams. Its main finding: the blur measure read a pure shift as up to 0.06 mm of blur. That was fixed, and the plan now reads 2.77 mm where it read 2.82 mm.",
          ),
          item(
            "Three independent audits by AI reviewer agents,",
            "of the classifier, of the coverage study and of key handling and security. They overturned five things: a ranking of unnoticed harm that averaged over occurrences a test catches; two coverage results that sat on the 95 % threshold and did not hold with other seeds; the claim that all three confused pairs are limits of the survey, when two are equivalent in kind in this survey and the third is a limit of this network; a linear model as the only baseline; and a dashboard that listened on every network interface. Each fix was checked by a second independent agent.",
          ),
          item(
            "An independent run of the coverage study with other seeds.",
            "6,000 trials of the three film-free tests and 300 paired trials. In the 6,000 trials no entry that the shipped run reports as decided came out on the other side of 95 %.",
          ),
          item(
            "A replication of the classifier study.",
            "After the rule that forms the pairs had been revised with a test confusion matrix in view, the protocol was frozen and the study repeated on a new seed. The headline numbers moved by 0.9 points or less.",
          ),
          item(
            "Recomputed from the configuration and a seed.",
            "One command, ",
            el("code", {}, "make explorer-data"),
            `, recomputes the data files of this page from the configuration files and their seeds (scenarios ${meta.seeds.scenario}, coverage ${meta.seeds.coverage}, figures ${meta.seeds.figure}, classifier ${meta.seeds.classifier}). A fresh run of that export wrote files identical to all 24 computed data files of this page; the 25th file holds the recorded answers. `,
            `All ${FINAL_RUN.figures} figures of the project were regenerated in ${FINAL_RUN.figureTime} on the same idle laptop. `,
            "Not recomputed by any command: the recorded answers of the language model, which are recordings, and the few numbers on this page that are marked as an independent check or as measured for an audit. Identical results on another operating system, processor or library version are not claimed.",
          ),
        ),
        el("p", { class: "fine" }, "The reviewers' own scripts are not in the repository. The tests and corrections they led to are."),
      ),
      el(
        "section",
        { class: "instrument", "aria-labelledby": "limits-page-heading" },
        el("h2", { id: "limits-page-heading" }, "What this cannot tell you"),
        el(
          "ul",
          { class: "plain-list" },
          item("A generic machine.", "The arm is a generic six-joint arm and belongs to no manufacturer, and the imaging geometry is illustrative. Conclusions about a specific system are not supported."),
          item("A simplified dose model.", "The dose is geometric: no scatter, no differences between tissues and no error in the dose itself."),
          item("No patient motion.", "The target stands still."),
          item("Assumed error sizes.", "The error budget, the ranges of the faults, the noise of the survey and the 95 % detection level are this project's choices."),
          item("One fault at a time.", "The coverage study never combines faults, and it counts what passes all five tests as if they were run on the same day."),
          item("A different end-to-end measure.", "The simulator measures from the planned dose's own centre. The published film method measures from the geometric centre of the target."),
          item("A classifier input that no clinic measures.", `The survey of all ${meta.nodes.count} nodes is simulated and is not a routine QA test. The classifier knows only its simulator, and its accuracy says nothing about real machines.`),
          item("No review by a medical physicist.", "All review was by AI agents. The findings are hypotheses; checking them needs real QA records."),
          item("Not clinical software.", "It must not be used to decide whether a real machine may treat, to plan or check a treatment, or in place of any QA test. It contains no patient data."),
        ),
      ),
      el(
        "section",
        { class: "instrument", "aria-labelledby": "ai-heading" },
        el("h2", { id: "ai-heading" }, "Responsible use of AI"),
        el(
          "ul",
          { class: "plain-list" },
          item(
            "A classifier that can decline.",
            `It answers only above a confidence level fixed in advance, which leaves ${pct(1 - abstention.answered.value)} of the test surveys and ${pct(abstention.unanswered[0].value)} of fault-free machines without an answer. Both the benefit and the cost are on the classifier page.`,
          ),
          item(
            "A model card.",
            `It states what the classifier is for, how its data were made (${count(classifier.set_sizes.train)} training, ${count(classifier.set_sizes.validation)} validation and ${count(classifier.set_sizes.test)} test surveys, all simulated), how leakage was guarded against, and where it fails.`,
          ),
          item(
            "Recorded assistant answers, and a first round that was thrown away.",
            `The assistant was run against the real service ${RECORDING.requests} times, each time through the project's own code: ${RECORDING.testRequests} test request and ${RECORDING.rounds} rounds of ${stories} explanations. `,
            `The first round was discarded: ${RECORDING.wrongInFirstRound} of its ${stories} answers said that the classifier reads the results of the QA tests. It does not; it reads the node survey. The project's own instructions to the assistant had described the classifier as matching a fault to the test results. That wording was corrected, a sentence saying what the classifier reads and a sentence on confused pairs were added, and the ${stories} explanations were recorded again. `,
            recorded.length
              ? [
                  `The answers on this page are that second round, recorded on ${recorded[0].recorded_on} with the model `,
                  el("code", {}, recorded[0].model),
                  ` and a limit of ${RECORDING.tokenLimit} tokens; none was cut short, declined or taken over by a substitute model. `,
                ]
              : "",
            `A reviewer (an AI agent, not a person) then compared every number and statement of the ${stories} answers with the documents the model was given. The numbers agree. ${words(CORRECTED_ANSWERS.length).replace(/^./, (letter) => letter.toUpperCase())} of the ${stories} answers contain a statement that is wrong or goes beyond its document, and each of those carries a reviewer's note under the recorded text, which is itself left as recorded. `,
            `This page never calls a language model. Two rounds of ${stories} answers are not an evaluation of the assistant.`,
          ),
          item(
            "What the local dashboard's assistant sends.",
            "The assistant is optional and off without a key. Each question sends one request to the Anthropic API, which the SDK repeats up to twice after a temporary failure. The request holds the assistant's fixed instructions, the results on the page as one JSON document (simulated numbers, pass or fail flags, labels, tolerances, the slider settings, the injected fault, the seed, and the classifier's diagnosis when one has been run), the question, and the earlier questions and answers of the same conversation. Whatever is typed into the question box is sent as typed. The SDK adds its own headers: its version, the Python version, the operating system family and the processor architecture. No file path, user name or host name is sent, and the simulator holds no patient data.",
          ),
          item(
            "The key and the network.",
            "The key is read from an environment variable or a git-ignored file and is sent only in the authorization header of each request; the code puts it in no prompt, on no page and in no file. The dashboard is served to its own computer only, because it has no login.",
          ),
          item("Built with AI assistance, and said so.", "The code was written with AI coding assistance under the owner's direction, and all review was by AI agents. The README states both."),
        ),
      ),
      el(
        "section",
        { class: "instrument", "aria-labelledby": "next-heading" },
        el("h2", { id: "next-heading" }, "Where to go next"),
        el(
          "ul",
          { class: "plain-list" },
          el("li", {}, el("a", { href: REPOSITORY }, "The repository"), `, branch ${BRANCH}: the simulator, the tests and the configuration files with a source for every value.`),
          el("li", {}, link("README.md", "The README"), ": the results with their figures, how to install and run, and the references."),
          el("li", {}, link("docs/model_card.md", "The model card"), " of the classifier."),
          el("li", {}, link("docs/frames.md", "Conventions and limits of the model"), ": frames, units and what the simulator leaves out."),
          el("li", {}, "The local dashboard: after installing, ", el("code", {}, "make app"), " opens a page where every error source has a slider and a classifier is trained on the spot."),
          el("li", {}, link("docs/explorer/DATA.md", "The data of this page"), ": every file and field, and the command ", el("code", {}, "make explorer-data"), " that recomputes them."),
        ),
        el("h3", {}, "The two reports behind the tolerances"),
        el("ul", { class: "plain-list" }, reports),
        el("p", { class: "fine" }, `${meta.package.name} ${meta.package.version}. ${scenarios.about}`),
      ),
    ),
  );

  return { show: () => {} };
}
