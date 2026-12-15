# Model Behavior Lab

> **Does your AI actually behave as configured?**

[![CI](https://github.com/cynkai/model-behavior-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/cynkai/model-behavior-lab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

Model Behavior Lab is a small, local-first toolkit for **reproducible experiments on AI
service settings** — which model is selected, which reasoning effort applies — and for
reporting **only what was actually observed, with its limits stated**.

The first experiment is about the ChatGPT mobile app. A default model can be chosen in
the model picker, and a different one can be chosen for a single message by
long-pressing the send button. When the two disagree (default *Instant*, per-message
*Pro*), which one does the response reflect? When both are the same (*Extra High* twice),
does anything change?

**This project does not assume an answer.** It keeps four kinds of statements apart —
documented facts, hypotheses, observations, and things that cannot be observed — and
every report says which is which.

![The dashboard's condition comparison page, showing synthetic demo data with a SYNTHETIC DEMO DATA banner](docs/images/dashboard-demo.png)

<sub>The dashboard on **synthetic demo data** (`mblab demo`). The values are random and describe no real model or service. The only observed results in the repository are the six runs of [Benchmark 01](#experimental-results).</sub>

[한국어 README](docs/README.ko.md) · [Methodology](docs/methodology.md) · [Experiment protocol](docs/experiment-protocol.md) · [Contributing](CONTRIBUTING.md)

---

## Contents

- [Why](#why) · [What it does — and does not](#what-it-does--and-does-not)
- [Quick start](#quick-start) · [Commands](#commands) · [Study directory](#study-directory)
- [The first experiment](#the-first-experiment) · [Experimental results](#experimental-results) · [Official-API studies](#official-api-studies-reasoning-effort) · [Dashboard](#dashboard)
- [Methodology in brief](#methodology-in-brief) · [Data, privacy, terms of service](#data-privacy-and-terms-of-service)
- [Known limitations](#known-limitations) · [Contributing](#contributing) · [Roadmap](#roadmap)

## Why

AI clients offer several ways to choose a model or a reasoning effort, and how those
settings interact is not always documented. Claims about them tend to be anecdotes
("it felt smarter"), and benchmarks usually compare *models*, not *settings* — without
recording the client, its version, or how a run was configured.

Answering "which setting was applied?" honestly needs a pre-registered protocol, a
randomized run order, structured records of what the client showed, conservative
statistics, and an explicit list of what the data cannot show. That is what this tool
provides.

## What it does — and does not

**It does**

- Define experiments in YAML: conditions, tasks, scoring rules, hypotheses, confounders.
  The definition is hashed and snapshotted when the run plan is generated, so later
  edits (for example to an answer key) are detected and reported.
- Generate a seeded, randomized run order (`4 conditions × 6 tasks × 3 repetitions = 72`
  runs for the first experiment), reproducible across Python versions.
- Record observations by hand — interactive CLI, a CSV you fill in a spreadsheet, or a
  form in the local dashboard — and validate them (duplicates, missing runs, prompt
  wording, confounders, client-version changes, mixed demo/real data, personal data).
- Score responses automatically (exact match, regex, numeric, date, ordered list of
  names) or by blind manual grading.
- Run the same tasks through the provider's **official API** (OpenAI Responses API) to
  compare reasoning-effort levels of one model, as a separate execution method with its
  own studies (`mblab run-api`).
- Summarise per condition with uncertainty (Wilson / Newcombe intervals, seeded
  bootstrap), compare per-message settings against reference conditions with an explicit
  decision table, and write a Markdown report and a local dashboard.
- Keep small benchmarks: a fixed task whose ground truth is computed independently, runs
  recorded by hand (unrecorded values stay null), and reports made from them
  (`mblab benchmark`, see [benchmarks/README.md](benchmarks/README.md)).

**It does not**

- Automate, scrape, or intercept the ChatGPT client, or use any private API.
- Infer server-side model identity, routing, or hidden reasoning tokens. Those are not
  observable in a UI experiment, and the reports say so. In an API study, the model id
  and token counts the API reports are recorded as returned — never filled in or guessed.
- Pool UI and API results. They are different environments, compared side by side only.
- Mix synthetic and observed data. Demo data is generated on your machine, is random,
  and is labelled **SYNTHETIC** everywhere it appears. The only observed data in this
  repository is Benchmark 01 (six runs, see [Experimental results](#experimental-results)),
  kept in its own format and never pooled with a study.

## Quick start

Requires Python 3.11 or newer.

```bash
git clone https://github.com/cynkai/model-behavior-lab.git
cd model-behavior-lab
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dashboard]"
mblab --version
```

With [uv](https://docs.astral.sh/uv/) instead: `uv sync --extra dashboard`, then prefix
commands with `uv run` (for example `uv run mblab --version`). `uv.lock` pins the exact
versions used in CI. `uv sync` keeps only the extras you name and removes the others, so
list every one you use: `uv sync --extra dashboard --extra api`.

model-behavior-lab is not published on PyPI. Install it from this repository as shown
(or `pip install "git+https://github.com/cynkai/model-behavior-lab"`), never with
`pip install model-behavior-lab`: a package of that name on PyPI would not be this project.
To install a release instead of the latest commit, add its tag — the current release is
`pip install "git+https://github.com/cynkai/model-behavior-lab@v0.2.0"` (see
[CHANGELOG.md](CHANGELOG.md)). A report's *Reproduction* section names the exact commit
that made it.

### 1. Try it on synthetic demo data

```bash
mblab demo demo-study            # random values, labelled SYNTHETIC everywhere
mblab validate -s demo-study
mblab analyze -s demo-study
mblab report -s demo-study       # writes demo-study/reports/report.md
mblab dashboard -s demo-study    # opens http://localhost:8501
```

Use `mblab demo demo-study --force --seed 42` to regenerate a synthetic demo with a
different seed. Observed records, grades, held API responses, or unreadable study data
require a new destination. Unrelated files in the directory are preserved.

### 2. Run the real experiment

```bash
mblab init my-study              # creates my-study/experiment.yaml from the template
# Edit my-study/experiment.yaml: set `platform`, and copy the option labels exactly
# as your app shows them.
mblab pilot -s my-study          # a separate 24-run pilot study: my-study-pilot/
mblab labels -s my-study-pilot   # review the observed labels before choosing aliases
# Fix labels and observed_label_aliases in my-study/experiment.yaml, then settle it.
mblab plan -s my-study           # 72 runs in a seeded random order
mblab next -s my-study --copy    # what to set in the app, plus the exact prompt (copied)
mblab record -s my-study         # type in what the app showed, run by run
mblab status -s my-study         # progress and the next run
mblab validate -s my-study
mblab analyze -s my-study
mblab report -s my-study
```

`mblab pilot -s my-study --force` refreshes the matching pilot before collection.
Once the pilot has observations, grades, or held API responses, use
`--out NEW-DIRECTORY` for another rehearsal.

Prefer a spreadsheet? `mblab template -s my-study` writes a CSV with one row per planned
run. Fill in rows, then run `mblab import my-study/exports/entry-template.csv -s my-study`.
Generating the same blank sheet again preserves the file. For another sheet, pass
`--out round-2.csv`. Use `--force` only to replace the existing contents.
The dashboard's *Run plan & recording* page has an entry form as well. The step-by-step
procedure — app settings, timing, what counts as a deviation — is in
[docs/experiment-protocol.md](docs/experiment-protocol.md).

## Commands

Most study commands take `--study/-s DIR`, defaulting to the current directory or
`$MBLAB_STUDY`. `mblab compare` takes two study directories, and `mblab benchmark`
takes a benchmark directory. `mblab <command> --help` lists all options.

| Command | What it does |
|---|---|
| `mblab init DIR [--task-pack FILE]` | Create `experiment.yaml` from a template, optionally replacing all tasks with a local JSON pack |
| `mblab tasks export -s STUDY [--task ID]` | Print the validated definition's ordered tasks as a JSON pack, optionally selecting specific IDs |
| `mblab tasks validate FILE [--template NAME]` | Check a local task pack and its scoring examples against a template without creating a study |
| `mblab tasks plugins` / `mblab tasks build NAME --out FILE` | List installed dataset plugins or run one to create a reusable task pack |
| `mblab pilot` | Create a separate pilot study (`<study>-pilot`, one repetition) to try the protocol and see which labels the client displays |
| `mblab labels [--json]` | Count verbatim labels from registered manual UI runs by condition and display location. Show current option matches, missing labels and omitted rows. |
| `mblab plan` | Generate the randomized run order (`plan.json`), with the definition hash and snapshot |
| `mblab status` | Count each planned run ID with a readable record once under its registered condition. Show the next run and validation summary. |
| `mblab next [--copy]` | Show the next run: what to set in the client and the exact prompt |
| `mblab record` | Record one run interactively (`--response-file`, `--paste`, `--run-id`, `--replace`) |
| `mblab run-api` | Send the pending runs of an official-API study through the OpenAI Responses API (`--dry-run`, `--limit N`, `--min-interval`, `--yes`, `--resend-run RUN_ID`, `--resend-unrecorded`). Sending needs the `api` extra and `OPENAI_API_KEY` |
| `mblab api-review -s STUDY [--json]` | Review held attempts, saved records and token coverage by run offline |
| `mblab cost -s STUDY --rates rates.json [--json]` | Estimate official-API token costs from a local rate card, with coverage counts. `--json` prints structured JSON to stdout |
| `mblab template` | Write a CSV entry template, one row per planned run |
| `mblab import FILE` | Import a filled CSV, a JSON array, or JSON lines — all rows valid or nothing is imported (`--dry-run`, `--replace`, `--default-tz`) |
| `mblab validate [--strict] [--json]` | Check definition, plan, records, and grades. Use `--strict` to fail on warnings and `--json` for coverage and issue counts by severity and code. |
| `mblab grade export` / `mblab grade import SHEET [--dry-run] [--resume]` | Export a blind grading sheet. Preview an import or continue a partially imported sheet by adding its new grades. |
| `mblab grade agreement -s STUDY` | Per-task manual grading coverage, exact point agreement, and pass/fail agreement |
| `mblab analyze [--json FILE]` | Score responses and summarise per condition, with uncertainty |
| `mblab replications STUDY STUDY… [--shared-tasks] [--json]` | Show each manual UI study’s condition counts and the median and range of the observed study rates |
| `mblab compare LEFT RIGHT [--shared-tasks] [--json]` | Read-only comparison of two compatible manual UI studies. `--json` prints structured JSON to stdout |
| `mblab api-trend -s STUDY [--shared-tasks] [--json]` | Inspect outcomes, task coverage and collection windows by the model ID returned in recorded API responses |
| `mblab trend -s STUDY [--shared-tasks] [--json]` | Read-only descriptive summaries by observed client version and condition within one manual UI study. `--json` prints structured JSON to stdout |
| `mblab change-point -s STUDY --condition ID [--metric NAME] [--min-side N] [--shared-tasks] [--json]` | Explore a boundary in accuracy or task success within one registered manual UI or API condition |
| `mblab export [--format csv\|json]` | Export per-run scores, protocol exclusions, displayed labels and their locations. Print counts of invalid and unreadable record rows omitted. |
| `mblab report` | Markdown report (`reports/report.md`); never replaces a report with different content unless `--force`, and `--check FILE` compares an existing report with a fresh one instead of writing |
| `mblab manifest [--out FILE \| --check FILE]` | Save or check the SHA-256 hashes of a study's input files. With no option, print the manifest as JSON. |
| `mblab dashboard` | Local web dashboard for a study or a benchmark directory (needs the `dashboard` extra) |
| `mblab demo DIR` | Create a synthetic demo study |
| `mblab benchmark show DIR [--batch NAME] [--json]` / `mblab benchmark report DIR [--report ID] [--check or --force]` | Score runs in the selected batches. Use `--json` for per-run scores and counts by condition and answer. Write or check one named report, or all reports if the ID is omitted. Replacing a differing report requires `--force`. |
| `mblab benchmark manifest DIR [--out FILE \| --check FILE]` | Print or save the SHA-256 hashes of the benchmark definition and run log, or verify a copy against a saved manifest. |

For CSV timestamps without a UTC offset, pass `--default-tz +09:00` or use a named zone
such as `--default-tz Asia/Seoul`. If a clock change repeats or skips a local time in a
named zone, check the recorded time and put the explicit UTC offset in that row.

In JSON files, give send, recording, planning and grading times as ISO 8601
strings with a UTC offset, such as `2026-11-20T10:00:00+09:00`. Numeric epochs
and strings such as `"20250301"` are rejected. Use `YYYY-MM-DD` for benchmark
`recorded_on`, documentation `accessed_on` and the `expected` target of a date
scoring rule, including in task packs. Times retain microsecond precision. An ISO timestamp
ending in `.123456000Z` fits exactly. One ending in `.123456001Z` needs more
precision and the import will identify the row so you can check the source. An offset
with seconds, such as `+00:09:21`, is stored as the equivalent UTC time.

Enter `latency_seconds` and `thinking_seconds` as finite, nonnegative seconds.
Use zero for a measured zero and leave an unmeasured value blank in CSV or
`null` in JSON. The lab accepts `0.1000` as `0.1` but rejects booleans and
numbers that would change on save, such as `1e-400`. For measured seconds
and grade points, write `1.05` or `1050` explicitly. A sign or exponent leaves
a comma such as the one in `+1,050` ambiguous. If a displayed duration
cannot be converted exactly, the record keeps the original `thinking_text`.

Use `true` or `false` for flags such as `pilot`, `new_conversation` and
`blind`. Decimal numbers are rejected even if they round to zero or one.
Use an integer for `schema_version` when present. Registration settings, run
numbers and `--confidence` reject booleans and numbers that would change on
save. For example, `0.9500` and `0.95` are equivalent, but
`0.99500000000000001` exceeds the allowed confidence limit.

### Reading the analysis JSON

`mblab analyze -s STUDY --json analysis.json` exports the numbers behind the
Markdown report. The `pilot` and `synthetic_data` flags identify practice studies and
synthetic data independently. A flag set in the registered definition or the
working file remains visible. A synthetic record also triggers the warning.
`mblab export` includes both flags on each scored CSV or JSON row and preserves
the row's original `data_origin`. A JSON export with no rows is still `[]`.

Manual recording and API requests are disabled for synthetic studies, including
API previews. An observed pilot can still rehearse the protocol. Use a separate
study for real measurements. When repairing mixed records, replace all rows
with the wrong origin in one import and check it with `--dry-run --replace`.

- `settings` holds the values used for this analysis. `analysis_registration`
  compares `confidence`, `min_n` and `equivalence_fraction` with their saved
  values (`registered`), including defaults. Its `status` is `matched` or
  `changed`, and `changed_fields` lists the differences. The nested
  `definition_sha256` identifies the registered definition. `definition_matches`
  checks the whole working definition, so it can be false even when a command-line
  option restores the registered confidence. If the plan is missing (`unplanned`)
  or fails integrity checks (`invalid_plan`), the other fields in
  `analysis_registration` are `null`.
- `order_adherence` gives the number of comparable attempt pairs (`pairs`), the
  number in reverse order (`discordant`) and the fraction in planned order (`share`).
  Tied timestamps contribute no pairs. The field is `null` when the plan is
  missing or invalid, or when no pairs can be compared. Near zero and 100%,
  reports show extra precision so a single exception remains visible.
- Each override metric's `position` places the condition relative to its default-only
  reference (0) and per-message reference (1). Positions can extend beyond that
  range. An unavailable position is `null`. If only the estimate is available,
  `low` and `high` are `null`.
- `hypothesis_tallies` gives verdict counts for each assessed hypothesis. For a
  directional prediction, `matching` counts matching assessments and `usable` counts
  assessments that place a condition. With a no-difference prediction or no
  specified pattern, `matching` is `null`. The metrics can be related.
- `confounder_flags` counts flagged and included runs per condition. When the
  analysis is repeated without runs flagged for a per-run confounder, `sensitivity`
  records how many runs were left out, why, and which verdicts changed. An empty `changes` list means
  the repeat produced the same verdicts. A `null` check means no repeat was performed.

### Reusing local task packs

Export a study's tasks, edit the pack if needed, and start a new study with them:

```bash
mblab tasks export -s my-study > pack.json
mblab tasks validate pack.json
mblab init custom-study --task-pack pack.json
# Or use the official-API template with the same pack:
mblab init custom-api-study --template openai-reasoning-effort --task-pack pack.json
# Review experiment.yaml and settle the metadata and conditions before planning.
mblab plan -s custom-study
```

A pack is a local UTF-8 JSON object with `schema_version: 1` and a nonempty `tasks`
array. Each entry uses the experiment's task fields: ID, title, prompt, scoring rule,
reference answer, and optional answer examples and task metadata. Export preserves task
order and reads only the validated current `experiment.yaml`; it includes no responses,
records, grades, or other run data. Review prompts and reference answers before sharing.

Numeric targets (including list entries) and absolute tolerances must retain
their decimal value in the saved study. For example, `0.10` and `1e-1` are
equivalent. A tolerance of `0.099999999999999999` would round up to `0.1`,
so the loader rejects it. Check the intended boundary in the source before
planning. Restore the original plan if its scoring values were edited.

To share only selected tasks, use `mblab tasks export -s my-study --task T1 --task T3`.
Selection keeps the definition's task order and rejects unknown IDs before printing a
pack. Use the same `--template` with `tasks validate` and `init` to check the intended
template before creating the study.

`--task-pack` works with both bundled templates and replaces the entire task list.
You can edit an exported pack or author one using the same schema. The pack and resulting
definition are validated before writing, including reference answers and scoring examples.
Choose a suitable template and review its title, hypotheses, conditions, platform, and
API settings for the new tasks before generating a plan.

Use a fresh directory: task-pack initialization refuses a directory containing a plan,
records, grades, or held API responses, even with `--force`. Imported tasks are copied
into `experiment.yaml`; later pack edits do not change the study. `mblab plan` then
freezes them in the definition hash and snapshot. See
[pre-registration](docs/methodology.md#local-task-packs) for the validation boundaries.

### Building a task pack from a dataset plugin

Install a dataset provider you trust in the same Python environment as `mblab`. List its
registered name and package version, then build a pack at a new path. This example uses
a provider registered as `arithmetic`.

```bash
mblab tasks plugins
mblab tasks build arithmetic --out arithmetic-v1.json
mblab init arithmetic-study --task-pack arithmetic-v1.json
mblab plan -s arithmetic-study
```

Listing reads package metadata. Building runs the selected provider's Python code with
your account's permissions and validates the tasks, reference answers, and scoring examples
before saving the file. Keep the generated JSON to reuse the exact tasks across machines or
provider versions. Both study templates work from that file alone. To register your own
provider, see [Writing a dataset plugin](CONTRIBUTING.md#writing-a-dataset-plugin).

### Comparing two manual UI studies

`mblab compare ios-study android-study` reads two different study directories and shows
each study's results by condition. Two paths to the same directory count as one study.
It supports the same service on the same platform or on different platforms, including
iOS, Android, and web. Both studies must use `manual_ui` and have valid plans, unchanged
definitions, and records that pass validation. Pilot studies, studies mixing synthetic
and observed records, and a synthetic study paired with an observed study are rejected.
Two synthetic studies carry a synthetic-data warning.

Task IDs must match exactly, with identical prompts, scoring rules, and reference
answers. Condition IDs must also match, with identical selected option IDs and labels
for both the default and per-message selection. Repetition counts, task and condition
ordering, experiment metadata, and collection periods can differ.

Start the second study in a fresh directory by copying only its definition. Set the
second platform before planning, then collect new observations in that platform.

```bash
mkdir android-study
cp ios-study/experiment.yaml android-study/experiment.yaml
# Edit android-study/experiment.yaml and set platform to android before planning.
mblab plan -s android-study
mblab next -s android-study
mblab record -s android-study
# Continue recording the planned runs, then compare.
mblab compare ios-study android-study
mblab compare ios-study android-study --json
mblab compare ios-study android-study --shared-tasks
```

Each study keeps its own accuracy and task success denominators. Format failures count
as incorrect in accuracy. Incomplete, refused, and error responses count as failures in
task success. Responses awaiting manual grading and protocol deviations are excluded
from both rates. The output includes scored task coverage, planned and recorded counts,
client-version counts and collection timestamps in UTC for included records, and
validation warning codes with counts. Review these alongside the rates, especially when
collection is incomplete. If the studies share included observations, the comparison
shows how many. The JSON field `overlapping_included_records` also includes a zero
count. The command is read-only. Records and rates remain separate
for each study. Collection period, client version, account, and usage limits can affect
the rates and prevent attributing a difference to the platform alone. See the
[comparison methodology](docs/methodology.md#cross-study-manual-ui-comparison).

Add `--shared-tasks` to `compare` or `replications` when task coverage or repetition
counts differ. For each condition and metric, the extra table gives equal
weight to each task with eligible runs in **every** study. Suppose two studies both
get task A right and task B wrong every time. If one tries A three times and B once,
and the other does the reverse, their raw accuracies are 75% and 25%. Both score 50%
with equal task weights. A dash (JSON `null`) means no task qualifies. See
[shared task rates](docs/methodology.md#rates-on-shared-tasks) for the counts behind each rate.

### Summarizing several collections

```bash
mblab replications ios-study android-study web-study
mblab replications ios-study android-study web-study --json
mblab replications ios-study android-study web-study --shared-tasks --json
```

Use two or more separately collected `manual_ui` studies that meet the `compare` protocol
checks. Each condition shows the individual study counts and the median, minimum, and
maximum study rate. A study contributes one value when its denominator is positive.
For example, if two studies score 1/1 and 0/9, their median accuracy is 50%. The
individual denominators remain visible. A study with zero scored runs contributes no
accuracy value, even if it has refusals that count toward task success.

A repeated directory or an exact copy of an included record across inputs stops the
summary. The check compares send and recording times by instant, so writing the same
time with a different UTC offset still identifies a copy. Check the collection history
yourself to establish independence. JSON retains
study-level warnings, dates, client versions, and per-task scored coverage. The command
reads local files and writes its output to the terminal. [Methodology](docs/methodology.md#multi-study-replication-summaries)

### Client-version trends within a study

`mblab trend` groups one `manual_ui` study by recorded `client_version` and condition.
It requires a valid plan, a definition unchanged since planning, and records that pass
validation. Pilots and mixed synthetic and observed data are rejected. Synthetic
studies carry a banner in text output and a flag in JSON.

```bash
mblab trend -s my-study
mblab trend -s my-study --json
mblab trend -s my-study --shared-tasks
```

Version labels are trimmed and remain case-sensitive. Missing labels and any spelling
of `unknown` ignoring case share the unknown group. Validation and reports flag a
version change when at least two known versions occur. Each label includes all its
observations, including returns to an earlier version. Each group shows observed
counts, first and last sent times in UTC, and separate accuracy and task success
denominators by condition. Distinct scored task counts accompany the rates, with
per-task scored run counts in JSON. Study-wide planned, recorded, and excluded counts
and validation warning counts provide context for incomplete collection. A valid plan
with no records yields no version groups.

Use `--shared-tasks` to compare versions when the number of attempts per task
varies. For each condition, the additional table averages task rates with equal
weight across tasks covered by **every known version**. Accuracy and task success
can cover different tasks. Unknown versions stay in the original summary. The
comparison needs at least two known versions. A dash means no task qualifies.

Known-version collection windows are checked pairwise for overlap, including shared
timestamps and interleaving observations. The summaries keep versions separate and
perform no statistical change-point detection. Collection period, task coverage,
account, and usage limits can affect results, so differences cannot establish a
version or platform effect. The command writes no files and makes no service requests.
See the [trend methodology](docs/methodology.md#client-version-trends).

### Explore changes in accuracy or task success over time

```bash
mblab change-point -s my-study --condition A
mblab change-point -s my-study --condition A --min-side 5 --json
mblab change-point -s my-study --condition A --metric success_rate --shared-tasks
```

Choose a condition, metric and minimum sample size per side before inspecting
the results. The default is five eligible runs per side. The command orders runs
by send time and keeps simultaneous observations together.

- `--metric accuracy` (default) measures correct answers among scored responses.
- `--metric success_rate` also counts refusals, errors and incomplete responses
  as failures. For example, six correct answers and four refusals give 6/6
  accuracy and 6/10 task success. Both metrics omit protocol exclusions and
  pending grades.
- `--shared-tasks` shows a second comparison at the selected split. Each task with
  eligible runs on both sides gets equal weight. With no common tasks, the rates
  are unavailable. Use `--json` to inspect task IDs, numerators and denominators.

The two-sided permutation p-value accounts for searching the eligible boundaries
for the chosen metric. The shared-task comparison leaves the scan and p-value
unchanged.

For example, with `--min-side 4`, accuracy can move from 4/4 to 0/4 because the early observations
all used an easy task and the later ones a hard task. The test preserves each task's
success count when recalculating the scan. In this example every rearrangement gives
the same result and the p-value is 1. A small p-value warrants inspecting the collection
conditions. The analysis is exploratory and uses only the saved local study.
[Method and assumptions](docs/methodology.md#accuracy-change-point-scan)

### Manual grading agreement

Run `mblab grade agreement -s STUDY` after importing grades. The Markdown report and
the dashboard's task page show the same per-task counts and agreement percentages.
`mblab analyze -s STUDY --json FILE` saves the counts in `grading_agreement`.

Each unordered pair of valid graders on one response contributes once. Three graders
contribute three pairs, so responses with more graders carry more weight. Exact point
agreement compares their scores. Pass/fail agreement compares each score with the task's
inclusive `pass_threshold`. For scores 1, 2, and 3 with a threshold of 2, exact agreement
is 0/3 and pass/fail agreement is 1/3.

The response itself passes when the graders' mean meets the threshold. For example,
1.2 and 2.4 points pass at a threshold of 1.8. If a sheet contains a point value
that would change when saved, `grade import` identifies the row so you can correct it.

Coverage uses included, completed responses. Grades must match the rubric's `max_points`,
and every duplicate entry for the same run and grader is excluded. Unblinded grades
are included. Zero or one valid grader yields no pairs, shown as an em dash. These
descriptive counts cannot establish grading correctness or reliability.
See [methodology](docs/methodology.md#manual-inter-rater-agreement) for the full rules.

## Study directory

```text
my-study/
  experiment.yaml       # the pre-registered definition (you edit this before collecting)
  plan.json             # randomized order + definition hash and snapshot
  records.jsonl         # one observed run per line
  records.jsonl.bak     # the previous records.jsonl, kept whenever a record is replaced
  grades.jsonl          # manual grades, if a task is graded by hand
  api-unrecorded.jsonl  # official_api studies: possibly billed attempts to review
  grading/              # blind sheet (for graders) and its key (not for graders)
  reports/              # report.md (and the JSON from `mblab analyze --json`)
  exports/              # entry template, results.csv / results.json
  .mblab.lock           # exists only while a command is writing to the study
```

Everything is a local file. There is no database and no server-side component.

- **Creating a study.** Without `--force`, `init`, `plan`, `pilot` and `demo` leave
  occupied file names alone, even if another program creates a file while the command
  is running. Inspect the existing file or broken link before retrying. A registered
  plan with recorded data cannot be replaced even with `--force`.
- **No lost or doubled runs.** Every command that writes to a study (`record`, `import`,
  the dashboard form, `grade import`, `plan`, `run-api`) takes one study-wide lock and
  reads the files again inside it. They can run side by side: a second writer is told to
  wait, and a run saved by one is never overwritten or sent again by another.
  If the registration or definition changes during data entry, review the new plan before
  saving. The CLI keeps a rejected interactive entry in a separate JSONL file under
  `exports/`. Imports check the registration for the whole batch.
- **Damaged lines are never deleted.** A line that cannot be read stays exactly as it
  was, a rewrite keeps the previous file as `records.jsonl.bak`, and `mblab validate`
  reports the line so you can fix it.
  Keep the records file and its backup as separate regular files. A replacement
  checks both destinations, including during `import --dry-run --replace`.
  If either is linked to another file, inspect the link and restore an independent
  copy before retrying. The backup is published before the corrected records.
  Grade imports also check the grade ledger. Before sending a request, the API
  runner checks both `records.jsonl` and the held-attempt log `api-unrecorded.jsonl`.
- **Keep input paths clear.** Outputs cannot use a study or benchmark input
  as a directory, even with `..` later in the path. For example, use
  `reports/summary.md` instead of `grades.jsonl/../summary.md`.
- **Use each field once per mapping.** A repeated key in a study or benchmark YAML
  definition stops loading and reports its line and column. YAML anchors and explicit
  overrides of merged defaults still work. A repeated JSON key also invalidates a saved
  plan or the affected ledger line. For study records, grades and held API attempts,
  `mblab validate` identifies the unreadable line and analysis omits its contents.
- **Check collection coverage.** `mblab validate` checks the full condition × task ×
  repetition matrix against the definition stored at registration. The CLI and
  dashboard check it before guiding collection. Imports check it before saving,
  and `mblab run-api` checks it before preview and again before sending. In reports and
  `mblab analyze --json FILE`, a planned run is missing when no readable row bears
  its ID. A duplicate or invalid row can be present without contributing an outcome.
- **Keep the registered selections.** Changing a condition's default or per-message
  selection, a picker label or a reasoning effort in `experiment.yaml` pauses
  collection. Analysis and scored exports leave out records for the affected
  conditions. A change to the study identity, service, platform, execution method
  or API request settings affects all conditions. Run `mblab validate` and restore
  the registered settings to include the records again. The original files stay intact.
  Use a separate study to collect data under new settings.
- **Records must fit the plan.** Imports refuse a record whose run is not planned or
  whose experiment, condition, selections, task, or repetition differ from the plan, so
  pilot records (run ids `pilot:…`) or another study's file cannot slip in. Analysis
  leaves out any such record already in the study and every copy of a run recorded
  twice, says how many in the limitations, and the report opens with a banner while
  validation finds errors. In API studies, included runs sharing a nonempty response
  ID are also omitted from analysis and blind grading. Usage totals omit every
  placed row with a shared ID, including protocol deviations. API imports check
  that the recorded outcome agrees with any status the provider supplied.
  Conflicting outcomes already on disk are flagged by `mblab validate` and omitted
  from performance analysis and grading. Their eligible usage still counts.
  `official_api` studies take no hand-entered rows.
- **Confounders and run order.** Tool use and usage-limit notices are asked fresh for
  every run, never copied from the previous one. Values outside a confounder's
  `recommended` ones are listed per condition in the limitations (also when every run has
  them), and a sensitivity check repeats the per-message assessments without runs that
  showed a notice or a tool. The share of run pairs done in the planned random order is
  measured and reported.
- **Files state their format.** `experiment.yaml`, `plan.json`, and every record and
  grade carry `schema_version`. Fields added in later versions are left out while unset,
  so a study that does not use them stays readable by earlier versions. A version that
  meets a newer `schema_version`, or a field or scoring method it does not know, refuses
  that file or line and says to update (or to check the spelling) instead of guessing.
- **Report reproduction.** The report records a fingerprint of the full parsed plan,
  including the randomized order. If an input changes during `report` or `report --check`,
  rerun the command after the writer finishes. Check older reports with the code revision
  listed in their Reproduction section. Analysis, exports, templates and reports protect
  the current study’s input and backup files when choosing an output path.
- **The plan stays once data exists.** Records, grades, and the API attempt log all preserve
  the registration. If `plan.json` is lost after collection, restore the original from backup. Each record keeps the hash of the `experiment.yaml` it
  was collected under, and reports list what changed since planning.
- **Corrections after grading.** Once a grade is stored, a replacement must preserve
  the task, prompt and response the grader saw. You can still correct observation metadata.
  New points imported from a verified blind sheet carry a fingerprint of the material
  shown to the grader. If the rubric, threshold or other graded material changes,
  `mblab validate` identifies the affected run, and analysis and grader agreement omit
  those points. Restoring the original material makes the points usable again.
  Historical grades without a fingerprint retain their original checks.
  To regrade corrected material, archive the original study, remove the affected grades in
  a working copy, correct the record, and export a fresh blind sheet. An API study with grades for
  a planned run whose record is missing must recover or review those grades before sending.
- **Blind grading rounds.** Export keeps existing grading sheets and keys. Use
  `mblab grade export -s my-study --out-dir round-2` to start another round.
  New private keys include a hash of the registered plan. A key from a different
  plan stops the entire import even if the answers and run IDs match. Older keys
  without a plan hash remain readable. Each grading ID maps to a distinct run.
  Multiple graders can use the same grading ID for the same response.
  To continue a partially filled sheet, keep its key and fill in more rows. Run
  `mblab grade import SHEET -s my-study --resume --dry-run` to see how many grades
  are new, already saved, or blank. Remove `--dry-run` to save. Each existing grade
  must match its points, notes, scale, blind status and verified grading material.
  A conflict stops the whole import. For older grades without a material fingerprint,
  leave already imported points blank to add only the remaining rows.
  For older sheets without a `sheet_id`, the importer checks every supplied grading
  field on scored rows against the current study. Missing columns cannot be verified.
  Export a fresh sheet to bind new grades to the complete material.
  Stored points, maxima and manual pass thresholds must retain their decimal
  value when read. When creating a `ManualGrade` in Python, pass a decimal
  string or `Decimal` to check the original digits before conversion to a float.
  If `grades.jsonl` contains an unreadable line, all grade
  imports pause to prevent duplicate ratings. Use `mblab validate` to locate
  the line and recover the value from the original sheet before retrying.
- **Spreadsheets.** CSV files written by mblab (entry template, blind grading sheet,
  results export) are UTF-8 with a byte-order mark, so spreadsheet apps read them
  correctly. Save them back as "CSV UTF-8". On import, a `prompt_text` that differs from
  the planned prompt is refused unless the row records a `protocol_deviation`.
  A declared deviation preserves the supplied prompt, including indentation and
  line breaks. New entry sheets identify the full plan and the current definition in
  `template_plan_sha256` and `template_definition_sha256`. Keep both columns intact.
  A value in an unknown column stops the entire import for marked entry sheets
  and blind grading sheets with a `sheet_id`. This check runs before skipping blank
  scores or applying `--grader`, including with `--resume`. Check the header for typos
  and put extra observations in `notes`. Blank extra cells are allowed. Unmarked
  custom entry CSVs and legacy grading sheets still accept extra columns.
  A filled row from a different revision stops the entire import. Older sheets without
  these columns still use the existing checks on run fields and prompt text.
  Entry sheets and grading sheets need one unique name per column and the same number
  of cells in every row. Quote text containing commas or line breaks. Long response cells
  are supported, and entry imports preserve embedded CR, LF, and CRLF exactly. An invalid sheet
  leaves existing records and grades intact. A row containing only notes still needs a
  timestamp. JSON imports and grading keys require each object key to appear once.
- **Importing observations.** Use an entry sheet from `mblab template` or the
  original observation records in `records.jsonl`. The scored CSV from `mblab export`
  omits collection metadata such as the recorder and cannot be imported as an entry
  sheet. In a custom CSV, any supplied platform, execution method, experiment version
  and block must match the plan. Use `confounder.<id>` columns for confounders.
  Unknown IDs and values outside the study's allowed list stop the entire batch,
  including JSON imports. Omit unobserved confounders from JSON or leave their
  CSV cells blank.
  The CLI, dashboard and entry sheets use the prompt saved in the plan. If you
  sent a different prompt, describe it in `protocol_deviation`. Imports check the
  registered experiment version and keep synthetic and observed data separate.
  API records with a `definition_sha256` must match the registration. Older
  records with a missing or null hash remain readable. Use `--dry-run --replace`
  to check for duplicate API response IDs after all proposed replacements.
- **No formulas in exported CSV files.** A spreadsheet runs a cell that starts with `=`,
  `+`, `-`, `@`, a tab, or a carriage return as a formula, so a response such as
  `=HYPERLINK(...)` could act when the file is opened. Such text is written with a
  leading apostrophe, which makes the app show it as text (numbers like `-3.5` are left
  alone). Import reverses this for cells the tool filled. Keep the `literal_entry_fields`
  column in new entry templates and the matching key for a new blind sheet. They
  preserve leading apostrophes you type into answers, displayed labels, grader IDs
  and notes. Older sheets keep their previous interpretation. For a hand-prepared
  or older entry CSV containing verbatim observer input, pass `--literal-entry-text`
  to `mblab import`. In a generated template, an unchanged protected prompt still
  represents the planned prompt. To record an edited prompt that exactly resembles
  that protected cell, use a hand-prepared CSV with the flag and a `protocol_deviation`.
  The dashboard shows study text literally.

## The first experiment

**ChatGPT Model Selection Override Experiment** — bundled template
[`chatgpt-model-selection-override`](src/mblab/templates/chatgpt-model-selection-override.yaml).

| Condition | Default selection | Per-message selection (long-press send) | Role |
|---|---|---|---|
| A | Instant | — | control |
| B | Pro | — | control |
| C | Instant | Pro | test (H1 predicts C behaves like B) |
| D | Pro | Instant | test (H1 predicts D behaves like A) |

- **H1** — when the two selections differ, the response reflects the per-message
  selection. **H1-alt** — it reflects the default. Neither is assumed.
- Six automatically scored tasks (elapsed time, calendar offset, letter count, a seating
  puzzle, a digit-sum count, a code trace). Every reference answer is recomputed
  independently in [`tests/test_template_answers.py`](tests/test_template_answers.py).
- 3 repetitions → 72 runs, one new conversation each, in a blocked random order.
  72 is an exploratory size, not a sample size chosen for statistical power.

Adding conditions is a matter of adding entries. The template contains commented-out
examples for *Extra High + Extra High* (the "stacked" case) and *Extra High + Instant*:

```yaml
selection_options:
  - id: extra-high
    label: Extra High            # exactly as your client shows it
conditions:
  - id: E
    model_selection: extra-high
    message_override: null
  - id: F                        # same setting chosen twice
    model_selection: extra-high
    message_override: extra-high
```

## Experimental results

### Benchmark 01: ChatGPT Model Selection Override — Preliminary Results

The first observed runs: one constraint-reasoning task (ordering eight tasks under eight
rules), sent with the same prompt in the ChatGPT tablet app on 2026-11-22 under six
combinations of the default selection and the per-message selection — **one run per
condition, six runs in all**. An exploratory, preliminary result, not a measure of any
model.

| Condition | Default | Per-message | Count given (verified: 23) | All three answers correct |
|---|---|---|---|---|
| A | Instant | — | 20 | no |
| B | Pro | — | 23 | yes |
| C | Instant | Pro | 23 | yes |
| D | Pro | Instant | 25 | no |
| E | Extra High | — | 23 | yes |
| F | Extra High | Extra High | 23 | yes |

- Every response gave the lexicographically first order (`ACBDEFGH`) and a second valid
  order. Both misses are counts: A found 6 of the 9 valid orders that start with A, and D
  counted 10 that start with C where there are 8.
- C matched B and D matched A, the pattern H1 (the per-message selection applies)
  predicts; F matched E. With one run per condition this does not show which model
  produced a response, and 4 of 6 is not the accuracy of any model or setting.
- The ground truth is computed, not typed in: [`task_ordering.py`](src/mblab/task_ordering.py)
  checks all 40,320 orders, and [`tests/test_task_ordering.py`](tests/test_task_ordering.py)
  checks it against the rules written out a second time.

Full report: [benchmarks/benchmark-001-constraint-reasoning/reports/preliminary.md](benchmarks/benchmark-001-constraint-reasoning/reports/preliminary.md).
The runs are in [`runs.jsonl`](benchmarks/benchmark-001-constraint-reasoning/runs.jsonl): the experimenter's structured
summaries, since the full response texts were not kept; values that were not recorded
(device model, app version, times) are null. To check them:

```bash
mblab benchmark show benchmarks/benchmark-001-constraint-reasoning
mblab benchmark report benchmarks/benchmark-001-constraint-reasoning --check
mblab dashboard -s benchmarks/benchmark-001-constraint-reasoning
```

Two more runs of each condition (18 in all) are planned. They will be added as new runs
with a second report; this one stays as it is. How benchmarks are stored:
[benchmarks/README.md](benchmarks/README.md).

## Official-API studies (reasoning effort)

A second bundled template,
[`openai-reasoning-effort`](src/mblab/templates/openai-reasoning-effort.yaml), compares
`reasoning.effort` levels (low / medium / high) of **one model** through the official
OpenAI Python SDK and the Responses API, on the same six tasks as the UI experiment
(3 conditions × 6 tasks × 3 repetitions = 54 requests).

```bash
pip install -e ".[api]"                     # or: uv sync --extra api --extra dashboard
mblab init api-study --template openai-reasoning-effort
# Edit api-study/experiment.yaml: set api.model and the effort levels it accepts.
mblab plan -s api-study
mblab run-api -s api-study --dry-run       # prints every request; sends nothing, costs nothing
export OPENAI_API_KEY=...                   # read from the environment only, never stored
mblab run-api -s api-study --limit 6       # asks before sending; re-run to resume
mblab analyze -s api-study
mblab report -s api-study
```

- **Cost.** Every request is billed to the account of the key — input and output tokens,
  with reasoning tokens counted as output. Higher effort usually means more tokens. `mblab cost`
  estimates recorded token costs using a rate card you supply (see below). A pre-registered `max_output_tokens` caps
  each request, and a response that reaches it is recorded as *incomplete* and reported.
  A request that times out or loses its connection may already be billed, so the runner
  does not retry it (it holds the run back, see below). Failures to connect at all, rate
  limits, and server errors are retried.
- **What is recorded.** The request is fully determined by the plan and the definition
  hash. From each response, the runner copies the model id, status, echoed effort,
  service tier, incomplete reason, and token usage (including reasoning tokens) into
  `api_reported` — exactly as returned; a value the API did not return stays empty.
  A run with any reported field counts toward API coverage, even when the response
  status is missing. Blank text alone does not count. A reported zero counts as a
  measurement. Token counts must be nonnegative JSON integers. A boolean, quoted
  number or decimal stops the import. If a saved row contains one of these values
  or an explicitly blank API definition hash, validation identifies the unreadable
  line. Check the original response before correcting it.
  When reported token counts conflict, such as 900 reasoning tokens within only
  20 output tokens, the response remains eligible for task scoring. Token summaries
  and cost estimates omit its usage. Per-run exports keep the reported counts and
  identify the conflict in `token_usage_problem`.
  Latency comes from a client-side timer (`client_timer`).
- **Safety.** The key is read from `OPENAI_API_KEY` only, passed straight to the SDK,
  and never printed or written to any file. Requests use `store=false`, are paced
  (`--min-interval`, default 1 s), and run in plan order. The runner saves each response
  before sending the next request. Ctrl+C during pacing or retry backoff leaves the next
  request pending. An invalid or unsupported pacing interval stops the preview or
  batch before the first request.
  `run-api` refuses to send if `experiment.yaml` changed after the plan.
- **Interrupted requests.** Before contacting the API, the runner saves a provisional
  entry in `api-unrecorded.jsonl`. It removes that entry once it saves the response
  or determines it can safely move on. If the process dies, a request with no
  recorded response stays on hold. This can include an interruption just before
  dispatch. Check provider activity before deciding whether to resend. A saved
  response always takes priority, even if the process stopped during cleanup.
- **Held runs.** Ctrl+C during an SDK request, a read timeout or a dropped connection can
  leave the provider's outcome unknown. The runner logs the attempt in `api-unrecorded.jsonl`
  and skips that run on resume. The same protection applies when the SDK cannot
  decode or validate a successful HTTP response. If a held run ID does not match
  the plan, `validate` flags it and `run-api` pauses the whole batch. Review the
  log and provider activity before retrying.
  If a response arrives but cannot be converted or saved,
  the log also keeps its usable response ID, status and token counts. After a write error,
  check both ledgers. A readable record can already exist and always prevents resending.
  If the hold itself could not be saved, check provider activity and both ledgers before
  resuming. `mblab status`, `mblab next`, and the dashboard
  list held runs and point at the run `run-api` sends next. If the API study fails
  its preflight, all three show the reason. Progress and the registered plan remain
  available for inspection, and `next --copy` exits with code 2 before copying a prompt.
  The report lists held attempts even when no response was saved. It shows how many attempts
  supplied input and output token counts separately. In `mblab analyze --json`,
  `environment.api_unrecorded` contains only those two counts for each readable
  attempt. Missing or invalid counts are null. Share `api-unrecorded.jsonl` with the study.
- **UI vs. API.** A study uses one execution method. API results describe API access
  with this account and model id — not the ChatGPT app — and are compared with UI
  studies side by side, never pooled.

### Review a held API run

```bash
mblab api-review -s api-study
mblab api-review -s api-study --json
mblab run-api -s api-study --resend-run RUN_ID --dry-run
```

Replace `RUN_ID` with a `held` ID from the review. These commands work offline without
an SDK or API key. The review lists only runs with logged attempts. A `recorded` row
already has a readable record and cannot be resent. Input and output totals cover
the logged attempts only. For example, `13 (2/3)` means two of three attempts reported
a total of 13 tokens. A dash means no count was available. A hold alone cannot
confirm a charge.

Check provider activity first. **Removing `--dry-run` may incur another charge.**
`--resend-run` selects just the named run. The separate `--resend-unrecorded` option
includes held runs alongside ordinary pending runs in plan order, subject to `--limit`.
Each invocation loads a new preview. If a run's attempt history changes while you
confirm, the runner skips it. If the records file changes during a batch, the
runner stops. Review the files before resuming.

### Outcomes by API-reported model ID

```bash
mblab api-trend -s api-study
mblab api-trend -s api-study --json
mblab api-trend -s api-study --shared-tasks --json
```

Use `--shared-tasks` to compare all reported model IDs on the same tasks within
each condition. Only nonblank returned IDs enter this comparison. The JSON
[shared task counts](docs/methodology.md#shared-tasks-within-a-study) show which
tasks and attempts contributed.

Inspect which model IDs the provider returned for one registered `official_api` study.
The command works offline. Each group shows its collection window in UTC, SDK versions,
service tiers, and accuracy and task success by requested reasoning effort. Missing model IDs
have their own group. JSON includes per-task coverage and counts of missing or mismatched
reasoning-effort echoes. Overlapping collection windows can help explain why reading these
groups as successive releases would be misleading. [Methodology](docs/methodology.md#api-reported-model-ids)

`mblab analyze`, reports and the dashboard also show missing and mismatched effort
echoes separately. For example, if the requested effort was `high`, a blank echo counts
as missing and `low` counts as a mismatch. Per-run exports preserve the returned text.
Token counts are integers, but a median or quartile may fall between them.
For example, reported counts of 0 and 1 have a median of 0.5.

### Token cost estimates

`mblab cost -s api-study --rates rates.json` reads an official-API study and a local
rate card. It shows priced/recorded counts and provisional subtotals per condition and
for the study. Add `--json` to print structured JSON to stdout. The command writes no
files and makes no provider API calls.

Save a rate card with decimal-string prices per million tokens. This fictitious USD
example illustrates the format.

```json
{
  "currency": "USD",
  "rates": [
    {
      "model": "example-model",
      "service_tier": "default",
      "input_per_million": "2",
      "cached_input_per_million": "0.5",
      "output_per_million": "6"
    }
  ]
}
```

Match model and service tier exactly as reported in `api_reported`. One supplied
schedule applies to all records, regardless of collection date. The result includes
the SHA-256 of the raw rate-card bytes. With these example rates, 1,000 input tokens
including 200 cached tokens and 100 output tokens cost
`(800 × 2 + 200 × 0.5 + 100 × 6) / 1,000,000 = 0.0023 USD`.
Reasoning tokens are already included in output tokens.

Cost estimation first verifies the original registered plan. If the plan is damaged,
restore the original `plan.json` before estimating costs. Eligible records matched
to the plan include protocol deviations and error responses. A task renamed or
removed from the working definition still contributes its registered usage.
Held responses, unreadable lines, unplaced records, and records outside the scope are
counted and excluded from pricing. All records sharing a reported response ID are
excluded. Missing or invalid usage and unmatched rates remain unknown, distinct from a
priced zero. Missing cached-input counts permit pricing when input and cached-input
rates are equal or input tokens are zero. Underlying charges beyond the supplied token
rates are not estimated. See [methodology](docs/methodology.md#token-cost-estimates)
for the calculation and coverage rules.

## Dashboard

`mblab dashboard -s <study>` starts a local [Streamlit](https://streamlit.io) app. It
listens on `localhost` only (pass `--address` to change that deliberately) and starts with
Streamlit's usage statistics switched off. Pages:

- **Overview** — research question, pre-registered hypotheses, documented facts (if
  any), collection progress, environment, validation issues.
- **Run plan & recording** — the randomized order, the next run's settings, the exact
  prompt with a copy button, and an entry form (disabled for demo studies).
- **Condition comparison** — accuracy with Wilson intervals, response-time distribution
  (per measurement method), displayed-label classes, per-message vs. default
  assessments, hypothesis tallies, pairwise differences.
- **Task-level results** — per-task accuracy, task success and every planned repetition,
  including runs not recorded yet. The report and dashboard compare correctness
  across scored responses and show how many answers the scoring rule could read.
  For example, one correct answer and two format failures give task success
  `1/3 (33%)` and a most common answer share of `1/1 (100%)`.
- **Individual responses** — filter and read single runs with their score details.
- **Methodology & limitations** — what is and is not observable, the claims ledger,
  scoring rules, statistics, reproduction info.

Charts are drawn only from recorded data; with no data, a page says so instead of
showing an empty or placeholder chart. Every chart has a table view.

## Methodology in brief

The full write-up is [docs/methodology.md](docs/methodology.md).

| Observed directly (manual UI) | Not observable here |
|---|---|
| The prompt sent and the response text displayed | The server-side model that produced a response |
| The model label the client displayed, verbatim | Routing, automatic switching, fallback |
| Whether a thinking indicator appeared, and the time it displayed | Hidden reasoning tokens or compute |
| Response time by stopwatch (low precision) | Server-side experiments on the account |
| Client version, platform, date, declared confounders | |

- **Pre-registration.** Scoring rules, label aliases, and hypotheses live in
  `experiment.yaml` and are hashed into the plan. A reference answer must pass its own
  scoring rule, and pre-registered answer examples must score as declared (correct,
  wrong, or unreadable), or the definition is rejected. Correct answers in other wordings
  ("Ben, Cho, Eun, Dev, and Ana", "It prints (37, 13)") score correct.
- **Typed numbers.** A time such as `1,050` is refused as ambiguous (1050 or 1.05?)
  instead of being stored 1000 times too small; `12,5` and `12.5` both mean 12.5.
- **Metrics.** Accuracy (format failures count as incorrect, and are reported
  separately); task success rate (errors and refusals count as failures); response time
  per measurement method, never pooled; thinking-indicator rate; displayed-label classes.
- **Statistics.** 95% Wilson intervals; differences of proportions standardized over
  tasks with a stratified Newcombe interval (so runs missing or not completed unevenly
  across tasks cannot tilt a comparison); percentile bootstrap (seeded) for differences
  of medians. Reversing a median comparison reverses the sign and the interval
  bounds, so both directions agree on whether the interval includes zero.
  Summaries, dashboard median markers and comparisons use the same middle-pair
  average. Durations below 0.05 seconds keep extra digits to distinguish them
  from a measured zero. If a nonzero relative position is too small to store,
  the analysis leaves it unavailable. A lost value in the bootstrap draws
  suppresses the interval while keeping a usable point estimate.
  For proportions, the counts and minimum of 5 observations per group
  use only tasks with eligible observations in every condition being compared. An
  override assessment uses the tasks shared with both references. Intervals assume
  independent responses and describe this fixed task set only. Comparison tables show
  extra digits when rounding a nonzero difference or confidence bound would hide its sign.
- **Per-message vs. default.** For a condition such as C (Instant + Pro), a metric can
  only indicate which selection applied if the two reference conditions (A and B) differ
  on it. If they do not, the result is *references not distinguishable*. Otherwise it is
  *consistent with the per-message selection* or *with the default* only when the interval
  for the difference fits inside the applied equivalence margin (half the gap
  between the references by default), *between the two references* or *differs from
  both* when it differs from both, and *inconclusive* otherwise — never "proven". A
  position from 0 (default-only) to 1 (per-message) shows where the condition lies. The
  plan saves the confidence level, minimum group size, and margin from
  `experiment.yaml`. Results are marked exploratory when the settings used differ
  from those saved values, whether the change comes from YAML or command-line options.
- **Wording.** Reports say "consistent with", "not distinguishable", "not observable".
  A test fails the build if generated text uses words like "proves" or "confirms".

## Data, privacy, and terms of service

- Nothing is automated. You operate the official app yourself and type in what it
  showed. There is no scraping, request interception, reverse engineering, or private
  API use.
- Nothing is collected automatically. Only what you enter is stored, in local files.
  The dashboard listens on `localhost` only and starts with Streamlit's usage statistics
  turned off.
- Use fresh conversations with neutral prompts and keep personal conversations out of the
  study. Before sharing, run `mblab validate`.
  It checks readable records and grades even if the plan is missing or a run is
  unregistered. It scans recorded prompts, responses, model labels and their locations,
  thinking text, recorder IDs, notes, protocol deviations, grader IDs and grading notes
  for patterns such as e-mail addresses, phone numbers, registration and card numbers,
  private keys, and API keys or tokens.
  It also scans API-reported strings, including refusals and errors, and top-level
  text fields in `api-unrecorded.jsonl`.
  Validation messages mask detected values. Review the original files and generated
  report before sharing.
- No API key is needed for UI studies. Official-API studies read the key from
  `OPENAI_API_KEY` only, pass it to the official SDK, and never print it or write it to
  disk; error messages are scrubbed of it. Requests are sent with `store=false`.

## Known limitations

- A displayed label is what the client showed — not a server-side record.
- Behavioural proxies (accuracy, time, thinking indicator) can change for reasons other
  than model selection: load, server-side experiments, usage limits, app updates.
- Stopwatch times include reaction, network, and rendering time (roughly ±1 s); they are
  not comparable with API latency.
- 18 responses per condition can reveal only large differences. Intervals assume
  independence and do not generalise beyond the six tasks.
- One account, one device, one period. The service can change without notice, so a
  result may not hold next week.
- The experimenter cannot be blind to the condition they set; scoring is automatic, and
  manual grading uses a blind sheet, but response style can still hint at the condition.
- UI experiments and official-API measurements are different domains. A study uses one
  execution method, records of the other kind are rejected, and results are compared
  side by side, never pooled.
- API-reported values (model id, token counts, echoed effort) are the provider's figures,
  not independently verified. How a reasoning-effort setting is applied internally is
  not observable.

## Contributing

Bug reports, task proposals, documentation fixes, and independent replications are
welcome — see [CONTRIBUTING.md](CONTRIBUTING.md). To share results, share the whole
study directory (after the privacy check) so others can check the report: its
*Reproduction* section names the commit of the code that made it, and
`mblab report --check` makes the report again and compares it without writing anything.
If the study inputs or saved report change during comparison, retry once editing stops.
The *Result submission* issue templates list what to include.

A saved report must be valid UTF-8 for `--check` to compare it. If the file is
damaged, use `mblab report -s STUDY --out recovered.md` to generate a fresh
copy while keeping the original for inspection.

### Checking the files in a shared study

The sender can save a manifest before transferring a study. The recipient can then check
the copy in any directory using that manifest.

```bash
mblab manifest -s original-study --out inputs.json
mblab manifest -s received-study --check inputs.json
```

The manifest records a SHA-256 digest for the exact bytes of `experiment.yaml`,
`plan.json`, `records.jsonl`, `grades.jsonl`, and `api-unrecorded.jsonl`. A missing
optional file is recorded as `null`, while an empty file has its own digest. Checking
lists each differing input as `added`, `missing`, or `changed`. Exit status is 0 for a
match, 1 for differences, or 2 for an invalid manifest or a read error.
A match ties the copy to the manifest you trust.
Establishing who collected the observations requires separate evidence.

For a benchmark, use `mblab benchmark manifest DIR --out inputs.json`, then
`mblab benchmark manifest RECEIVED_DIR --check inputs.json`. This covers
`benchmark.yaml` and `runs.jsonl`. To verify the generated Markdown as well, run
`mblab benchmark report RECEIVED_DIR --check`.

## Roadmap

- [x] Official API runner (reasoning-effort levels of one model, OpenAI Responses API), as
  its own execution method — `mblab run-api`
- [x] Benchmarks with an independently computed ground truth, runs recorded by hand —
  `mblab benchmark` (Benchmark 01, preliminary)
- [x] Inter-rater agreement for manual grading — `mblab grade agreement`
- [x] Cost per reasoning-effort level (API) with a supplied rate card — `mblab cost`
- [x] Cross-study manual UI comparison across iOS, Android, and web — `mblab compare`
- [x] Descriptive multi-study summaries with one rate per contributing study — `mblab replications`
- [x] Descriptive client-version trends within a manual UI study — `mblab trend`
- [x] Local JSON task packs for both templates — `mblab tasks export`, `mblab init --task-pack`
- [x] Executable dataset plugins that turn benchmark tasks into portable study packs — `mblab tasks build`
- [x] Exploratory change-point scan for accuracy or task success within one registered condition — `mblab change-point`
- [x] Descriptive summaries by API-reported model ID — `mblab api-trend`

Not implemented yet; the data model separates execution methods so these can be added
without changing UI experiments:

- [ ] Anthropic and Google API runners
- [ ] Verifying independent collection provenance and publishing reports on GitHub Pages

## License

[MIT](LICENSE)
