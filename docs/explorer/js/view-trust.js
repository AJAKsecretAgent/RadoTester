// View 5, "Trust and limits": how the work was checked, what it cannot
// say, how AI is used, and where to read more. The statements quote the
// project's README, model card and audit reports.

import { count, el, pct } from "./util.js";

const REPOSITORY = "https://github.com/AJAKsecretAgent/RadoTester";
const BRANCH = "SlayHacks";

function link(path, text) {
  return el("a", { href: `${REPOSITORY}/blob/${BRANCH}/${path}` }, text);
}

function item(title, ...body) {
  return el("li", {}, el("b", {}, title), " ", body);
}

export function createTrustView(root, data) {
  const { meta, classifier, scenarios } = data;
  const abstention = classifier.abstention;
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
            "More than 2,300 tests, by the README's count, including property-based tests. With every error switched off the simulated dose lands on the plan to 3 \u00d7 10\u207b\u00b9\u00b3 mm, and a rigid shift of up to 2 mm is read back from the films to about 0.02 mm.",
          ),
          item(
            "A first review with separate reference code.",
            "The reviewers were separate AI agents, not people. One reviewer wrote its own kinematics, imaging, dose and metric code, which agreed with the package to 2.4 \u00d7 10\u207b\u00b9\u00b9 mm on the beams. Its main finding: the blur measure read a pure shift as up to 0.06 mm of blur. That was fixed, and the plan now reads 2.77 mm where it read 2.82 mm.",
          ),
          item(
            "Three independent audits by AI reviewer agents,",
            "of the classifier, of the coverage study and of key handling and security. They overturned five things: a ranking of unnoticed harm that averaged over occurrences a test catches; two coverage results that sat on the 95 % threshold and did not hold with other seeds; the claim that all three confused pairs cannot be told apart, which holds for two; a linear model as the only baseline; and a dashboard that listened on every network interface. Each fix was checked by a second independent agent.",
          ),
          item(
            "An independent run of the coverage study with other seeds.",
            "6,000 trials of the three film-free tests and 300 paired trials. No entry that the shipped run reports as decided came out on the other side of 95 %.",
          ),
          item(
            "A replication of the classifier study.",
            "After the rule that forms the pairs had been revised with a test confusion matrix in view, the protocol was frozen and the study repeated on a new seed. The headline numbers moved by 0.9 points or less.",
          ),
          item(
            "Reproducible from a seed.",
            `One command recomputes every number on this page from the configuration files and their seeds (scenarios ${meta.seeds.scenario}, coverage ${meta.seeds.coverage}, figures ${meta.seeds.figure}, classifier ${meta.seeds.classifier}). Two runs of the export wrote identical bytes for all 25 data files; a later run, after one note and one field were added, matched them in everything else.`,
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
            "Recorded assistant answers.",
            "The explanations on this page were recorded once through the project's own code path and are shown as recorded text with the model name and date. This page never calls a language model. The answers were read; they were not evaluated.",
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
          el("li", {}, el("a", { href: `${REPOSITORY}/tree/${BRANCH}` }, "The repository"), `, branch ${BRANCH}: the simulator, the tests and the configuration files with a source for every value.`),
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
