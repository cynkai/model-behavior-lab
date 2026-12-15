# Methodology

The question this project is built around is not "which setting is best?" but:

> **What did we actually measure, and how far does the result let us go?**

This document defines what Model Behavior Lab records, how it scores and summarises the
data, which conclusions the reports are allowed to draw, and where the method stops.
The step-by-step procedure for running the first experiment is in
[experiment-protocol.md](experiment-protocol.md).

## 1. Two experimental domains

| | Manual UI experiment (`manual_ui`) | Official API measurement (`official_api`) |
|---|---|---|
| Who sends the prompt | A person, in the official client | A program, through the provider's official API |
| What the setting means | The options the client offers (labels as displayed) | Documented API parameters |
| Response time | Stopwatch or screen recording, low precision | Client-side timer, high precision |
| What is recorded besides the response | What the client displayed (label, thinking indicator) | What the API returned (model id, status, token usage) |
| Status | Implemented | Implemented for the OpenAI Responses API (`mblab run-api`, §12) |

An experiment uses exactly one execution method. Records whose method or latency
instrument does not match are rejected, and response times from different instruments
are never pooled. **A UI result and an API result are never presented as if they came
from the same environment.**

## 2. What a manual UI experiment can and cannot observe

| Quantity | How it is recorded | Notes |
|---|---|---|
| Prompt sent | Copied from the definition; checked against it | Wording must be identical across runs |
| Response text | Pasted by the experimenter | The only input to automatic scoring |
| Displayed model label | Verbatim text + where it was shown | What the client displayed, not a server record |
| Thinking indicator | shown / not shown / unknown, plus verbatim text ("Thought for 1m 12s") | The parsed duration is the client's own display |
| Response time | Seconds + instrument (`manual_stopwatch`, `screen_recording`) + confidence | Includes reaction, network, rendering time |
| Client version, platform, time sent | Typed in | Version changes during a study are flagged |
| Confounders | Values from a declared list (memory, custom instructions, tools, usage-limit notices, network) | Undeclared keys and values are rejected |

For new records, the lab derives `thinking_seconds` from a complete duration in hours,
minutes or seconds. Examples include `Thought for 1m 12s`, `1분 12초 동안 생각함` and
`0s`. The lab sums units in decimal before converting the total to seconds.
A range, grouped number, unsupported label or total that would change on save
is kept as text and contributes no seconds to the median. The indicator still
counts as shown. An explicit
`thinking_seconds` value in a CSV takes priority. Analysis uses the seconds stored
in each record, including records created with older versions.

The decimal value of an explicit measurement must survive a round trip through
the stored number. A damaged JSONL row is reported separately. The original
line stays in the file. When checking for repeated observations across studies,
`0.0` and `-0.0` seconds match each other. Neither matches a missing measurement.

**Not observable**, and therefore never recorded or inferred: the server-side model
identifier, routing or fallback decisions, hidden reasoning tokens or compute, and
whether the account is in a server-side experiment. Each experiment lists these under
`not_observable`, and every report repeats them. The record schema has no fields for
them, on purpose.

## 3. Four kinds of statements

| Category | Source | Example |
|---|---|---|
| Documented fact | `documented_facts` in the definition, each with a URL and an access date | (none in the template — added only after checking official documentation) |
| Hypothesis | `hypotheses` in the definition, written before data collection | "H1: the response reflects the per-message selection" |
| Observation | Computed from records | "Condition C: *k* of *n* scored responses correct (*p*%, 95% CI *low*–*high*%)" |
| Not verified | `not_observable`, plus the standing statement below | "Which model actually produced each response" |

Every report ends with a *claims ledger* that lists each statement with its category and
basis. Generated text follows fixed wording rules:

- Allowed: *consistent with*, *not distinguishable*, *differs from*, *inconclusive*,
  *insufficient data*, *not observable*, *does not establish*.
- Not allowed: *proves*, *confirms*, *conclusive*, *definitely*, *guarantees*. A test
  (`tests/test_analysis.py`, `tests/test_report.py`) fails if generated text uses them.
- A behavioural pattern is never described as evidence about internal routing.

## 4. Pre-registration

- The experiment definition (`experiment.yaml`) holds the conditions, tasks, the exact
  prompts, scoring rules, reference answers, label aliases, confounders, and hypotheses.
- `mblab plan` stores the SHA-256 of the *parsed* definition (comments and formatting do
  not count) and a full snapshot in `plan.json`. Each record carries the hash of the
  `experiment.yaml` in force when it was recorded, so a record collected after an edit
  shows it. Records, grades, and API attempt logs all anchor the plan, including unreadable
  entries. If collection has started and `plan.json` is missing, restore the original plan.
- `mblab validate` diffs the current definition against the snapshot and names every
  changed path (for example `tasks[T5].scoring.expected`), and lists the records
  collected under a changed definition. Prompts are compared with the prompt in the
  snapshot, not with the current file. Reports name the changed paths among the
  limitations as a possible post-hoc change. Each eligible run is scored with the
  current file.
- A condition ID identifies the registered default and per-message selections,
  including the picker labels and any requested reasoning efforts. Removing a
  condition or changing these settings makes its records ineligible until restored.
  Changing the experiment ID or version, service, platform, execution method, API
  model or output limit affects every condition. Coverage still counts the records
  as present. Collection stops to avoid mixing protocols. Edits to titles, observed
  label aliases or scoring rules remain visible in the definition comparison and
  do not change which selection was used.
- Records must belong to the plan. Imports refuse a record whose run is not planned or
  whose experiment, condition, selections, task, or repetition differ from its plan
  entry, and analysis leaves out any such record already in `records.jsonl`, as well as
  every copy of a run recorded more than once. Reports open with a banner while
  `mblab validate` finds errors.
- Manual collection uses the prompt from the registered snapshot. Imports accept
  whitespace differences and explicitly documented deviations, and require the
  registered experiment version and data origin. Included observations with a
  different version and API records with a conflicting definition hash are left
  out of scores and usage totals. A missing or null hash on an older API record
  cannot establish which request settings were used.
- Both import preview and save check included API response IDs against the
  proposed final set of records. Save repeats this check under the write lock.
  A batch can move an ID between runs if it also removes the original use.
- A definition is rejected unless every automatically scored task has a reference answer
  that passes its own scoring rule, and its `answer_examples` (if any) score as declared.
- Label aliases (`observed_label_aliases`) are fixed in advance, so deciding which
  displayed text "counts as Pro" cannot be done after seeing the data. They are chosen
  from a **pilot study** (`mblab pilot`): a separate directory with its own
  `experiment_id`, `pilot: true`, run ids that start with `pilot:`, and the main seed + 1
  (so it does not rehearse the main order). Its records are labelled PILOT everywhere and
  cannot be imported into the main study. `mblab labels` lists the texts
  the pilot displayed, verbatim; on a non-pilot study it warns that changing aliases now
  would be post-hoc.
- Pilot and demo warnings use both the working definition and the registered
  snapshot when its hash matches. Any synthetic record also triggers a warning,
  even if omitted from scoring. Scored exports preserve the origin of each row.
  A pilot can carry both flags without being described as real observations.
- The environment uses the service, platform and collection method from the
  verified snapshot. Recorder names come from the same rows as the recorded-run
  count, including declared deviations. Unplanned, duplicate and incompatible
  rows do not contribute names.

### Local task packs

`mblab tasks export -s STUDY > pack.json` reads and validates only the current experiment
definition. It exports the tasks in definition order, including prompts, scoring rules,
reference answers, and any answer examples. It does not read or export plans, responses,
records, or grades, and does not certify the source study's collection or results.

The format is a local UTF-8 JSON object, `{"schema_version": 1, "tasks": [...]}`, with a
nonempty list of ordinary task definitions. A pack can be written by hand, exported from
a study, or built with an explicitly selected installed dataset plugin. A plugin runs at
pack creation time. Record its package version and keep the generated JSON if you need to
reproduce that task selection. Study initialization reads the saved task data locally.
`mblab init NEW --task-pack pack.json` replaces the selected template's entire task list;
`--template openai-reasoning-effort` selects the API template instead of the default UI
template. Task order is preserved in the definition; planning still randomizes runs.

Initialization validates the pack and resulting experiment before writing the definition,
including the scoring checks for reference answers and answer examples. Unknown fields,
unsupported schema versions, and invalid tasks are rejected. The template supplies the
remaining experiment metadata; review the title, hypotheses, conditions, platform, and
API settings for suitability before planning. Valid scoring rules do not establish that
the chosen tasks represent a broader population.

Task-pack initialization refuses directories containing `plan.json`, `records.jsonl`,
`grades.jsonl`, or `api-unrecorded.jsonl`, including when `--force` is supplied. Imported
tasks become part of `experiment.yaml`, with no continuing dependency on the pack file.
Later pack edits therefore have no effect. The plan freezes the imported tasks with the
rest of the definition through its existing hash and snapshot; subsequent edits to the
study definition remain subject to the pre-registration checks above.

## 5. Randomization

All `condition × task × repetition` cells are run once. The default strategy,
`blocked_by_repetition`, shuffles each repetition block separately, so slow drifts (time
of day, server load, an app update) affect all conditions alike. `complete` shuffles all
runs together. The shuffle is a Fisher–Yates driven only by `random.Random(seed).random()`,
whose output Python guarantees across versions, so the same seed gives the same order
everywhere.

Randomization only protects against time trends if the runs are done in that order.
`mblab validate` measures it over every pair of recorded runs: the share done in the
planned order. Send times are compared as instants. Simultaneous runs are omitted,
and a local clock reading repeated after a daylight-saving change is disambiguated
by its UTC offset. Anything below 100% is
reported, below 90% as a warning, and the report states the share next to "randomized
order" and lists it among the limitations.

Send and recording times in a run record have microsecond resolution. Recording and
import reject ISO timestamps with nonzero digits beyond that resolution, since
truncation can turn two distinct sends into a tie. A UTC offset with a fractional
minute is converted to UTC before storage so it cannot shift a run in the ordering.
If an older record already contains a truncated time, consult the original observation
to recover the missing precision.

**Confounders.** Each confounder in `experiment.yaml` can declare `recommended` values
(memory `disabled`, tools `none`, notices `none`) and `per_run: true` for what can change
with every response. A value outside the recommended ones is listed among the
limitations with its count per condition — also when every run has it, since a constant
setting such as memory being on still shapes every response. Per-run confounders are
never pre-filled from the previous run (in `mblab record` and the dashboard form), so
pressing Enter cannot record what the last response showed. A **sensitivity check**
leaves out the runs with a flagged per-run value (a usage-limit notice, a visible tool)
and runs the per-message assessments again; the report lists every verdict that
changes, since a notice concentrated in one condition is the main alternative
explanation for a pattern.

## 6. Scoring

**Answer extraction.** Prompts ask for a final line `ANSWER: <answer>`. The last such
line is used (markdown decoration, a full-width colon, and a value on the following line
are tolerated). If no usable line exists, or the line cannot be read by the task's rule
(no number, two different dates, a name missing from a sequence), the response is a
**format failure**: it counts as incorrect in accuracy and is also counted separately,
because a formatting habit is not the same as a wrong answer.

| Method | Rule |
|---|---|
| `exact_match` | Normalized answer equals one of `accepted` (normalization steps are declared per task) |
| `regex` | `pattern` matches the answer (anchors in the pattern decide how strict) |
| `numeric` | Exactly one distinct number in the answer, within `abs_tolerance` of `expected`; with a list `expected: [37, 13]`, exactly those numbers in that order (a different count is unreadable) |
| `date` | Exactly one `YYYY-MM-DD` date in the answer, equal to `expected`; other text such as a weekday is ignored, a date in another format or two different dates are unreadable |
| `sequence` | Each item of `expected` named exactly once (whole words, any case, any separators such as commas, "and", or "1."), in that order; the same items in another order are wrong, a missing or repeated item is unreadable |
| `manual` | Points from human graders against a rubric; pass if the mean ≥ `pass_threshold` |

For a sequence, matches proceed from left to right. At a shared starting word, the
longest registered name takes the whole span. With `["New York", "York"]`, the answer
`New York` lacks a separate mention of York. `New York, York` satisfies the rule.

Numeric answers accept signs, decimal points (`.5`, `5.`), scientific notation (`2.3e1`),
and comma thousands separators in the integer part (`1,234.5`). A comma after a
decimal fraction or exponent separates values. Repeated equal measurements count as
one distinct number for a scalar rule. Answers retain their exact decimal value, including digits
beyond floating-point precision; study targets and tolerances use the decimal spelling
of the finite numbers accepted by the schema. A target, tolerance or manual grading
boundary that would change when parsed is rejected. The same check applies to
numeric list entries and the scoring values saved in the plan snapshot, before
checking the registered hash. Numeric lists preserve order and repeats.
If grouping thousands gives the registered number of entries, that reading applies.
Otherwise a tuple or list such as `(37,130, 7)` or `[37,130, 7]` uses each comma as
a separator when all the answer's numbers are inside it. Spaces around the commas
are optional. Write `(1,000, 2,000)` to make two grouped entries explicit.
Distinct-answer counts retain numeric differences instead of rounding to six significant
digits. Unsupported decimal exponents are unreadable. Benchmark diagnostics omit the
error magnitude when computing it would require more than 10,000 digits of precision;
the exact given count and its correctness remain available.

A rule must not turn a model's wording habit into an accuracy difference: a correct
answer written another way ("Ben, Cho, Eun, Dev, and Ana", "It prints (37, 13)",
"2027-02-27 (Saturday, 27 February 2027)") has to score correct. Each task can fix
`answer_examples` in advance — answers that must score `correct`, `incorrect`, and
`unreadable` — and the definition is rejected unless the rule scores every one of them
that way (the bundled tasks list examples for all three). Distinct answers per task
are counted from what the rule read (so "265" and "265 minutes" are one answer), and
format failures are not counted as answers. For regex tasks, distinct-answer counts
use the exact extracted text because patterns can distinguish case and whitespace.

**Non-completed responses** (error, refusal, incomplete) are not scorable: they are left
out of accuracy and count as failures in task success rate.

**Blind grading.** `mblab grade export` writes a shuffled sheet with neutral ids
(G001…) containing only the task, rubric, prompt, and response — no condition, run id,
timestamp, label, or timing. The mapping is in a separate key file. Several graders can
grade the same response; the mean is used and disagreements are counted. Blinding hides
metadata, not style: response length or tone may still hint at the condition.

The pass decision uses the exact mean of the saved decimal point values and the
registered threshold. For example, grades of 1.2 and 2.4 meet a threshold of 1.8.
Reanalyzing an existing study applies this rule to its saved grades. If an older
import rounded a point value, use the original grading sheet to check the entered value.

New exports bind the private key to the SHA-256 digest of the registered plan,
including its creation time and run order. Preview, import and resume check this
digest before accepting grades. Two grading IDs in the key cannot point to one run.
Several graders may still score the same grading ID. Legacy keys without this
digest cannot distinguish plans with otherwise identical grading material.

During blind-sheet import, equivalent numeric spellings such as `1.80` and `1.8`
match the same rubric threshold. If a point value falls outside the rubric or
would change when saved to the numeric grade ledger, the import reports the row
and leaves the whole sheet unimported. Correct the sheet and retry.

The same decimal check applies when reading saved points and maxima, and when
loading manual thresholds and maxima from a study definition or a JSON task
pack. Boolean values are invalid. For example, a saved score of
`1.99999999999999999` cannot become a passing score of `2` by rounding.
Validation identifies the unreadable line and analysis omits that grade.
Ordinary and resumed imports, including previews, require a readable grade
ledger so that every existing grader and run can be checked for duplicates.

### Manual inter-rater agreement

`mblab grade agreement -s STUDY`, the Markdown report, and the dashboard's task page
show descriptive agreement separately for each manual task in definition order.
`mblab analyze -s STUDY --json FILE` includes a `grading_agreement` list with `task_id`,
`eligible_runs`, `graded_runs`, `multi_rated_runs`, `pairs`, `exact_matches`, and
`decision_matches`. The six counts are integers. Grader identities and raw text are
absent from this summary.

Eligible runs are completed responses included in the analysis. Unplaced records,
duplicate run records, protocol deviations, errors, refusals, and incomplete responses
are excluded. A usable grade must parse successfully, belong to the response, and have
the task's `max_points`. A grade imported from a verified blind sheet also carries a
fingerprint of the task ID and title, rubric, scale, pass threshold, prompt shown and
response. Line-ending changes preserve the fingerprint. A mismatch excludes that grade
from scoring and pair counts, and `mblab validate` identifies the affected run.
Older grades without a fingerprint still use the run, scale and duplicate checks.
Grader IDs are case-sensitive and ignore surrounding whitespace.
All entries for a repeated run and grader are discarded, even
when their points agree or one uses the wrong scale. Both blind and unblinded grades
are eligible. The scoring mean uses this same grade filter.

`graded_runs` counts eligible responses with at least one usable grade and
`multi_rated_runs` counts those with at least two. Every unordered pair of usable
graders on the same response contributes once, giving `n * (n - 1) / 2` pairs for
`n` graders. Counts are summed within each task, so responses with more graders carry
more weight. Comparisons never cross responses or tasks. Exact agreement requires
equal points. Decision agreement requires both scores to be at least `pass_threshold`
or both to be below it.

For one response scored 1, 2, and 3 with a threshold of 2, there are three pairs.
None has equal points, and the pair scoring 2 and 3 agrees on passing. Exact agreement
is 0/3 (0%) and decision agreement is 1/3 (shown as 33%). Each percentage uses all pairs for
that task as its denominator. Zero or one usable grader contributes no pairs. Tasks
with no pairs retain their coverage counts and show an em dash for agreement.
Automatic-only studies omit this summary. These metrics are descriptive and cannot
establish grading correctness or reliability.

## 7. Metrics

| Metric | Definition |
|---|---|
| Accuracy | correct ÷ scored responses (scored = completed and judged, including format failures) |
| Task success rate | correct ÷ included runs (errors and refusals count as failures; runs awaiting a manual grade are left out) |
| Format failures | completed responses without a usable answer |
| SD across repetitions | standard deviation of per-repetition accuracy within a condition |
| Repetition consistency | agreement on correctness among scored responses, distinct readable answers and share of the most common readable answer |
| Response time | n, median, quartiles, min, max — per condition **and per instrument** |
| Thinking indicator | share of runs with a known indicator state where it was shown; median displayed duration |
| Displayed-label class | per run: matches the per-message selection / matches the default / matches both / names another option / not a pre-registered label / no label |

Runs with a recorded `protocol_deviation` are excluded from all of these and listed
separately. Missing runs are reported as missing, never imputed.

The condition and task summaries show the numerator and denominator for task success. For
example, one refusal and two responses awaiting grades give `0/1 (0%)` and no
accuracy estimate. With only the two pending responses, task success is also
unavailable. Measured response times, displayed labels and API observations can
already be inspected in the dashboard before the first score is available.

For each condition and task, `n_planned` counts slots in the saved plan.
`consistent_outcome` compares correctness across at least two scored responses.
It is undefined with fewer scores. Two different wrong answers agree on correctness.
The most common answer share is `majority_answer_count / n_answers`, using the
normalized answers read by automatic scoring rules. Ties use the largest count
without selecting a winner. Format failures count as incorrect but supply no
readable answer. Manual grades contribute to correctness and task success
without supplying normalized answers. When no answers are readable, both
counts are zero and the share is undefined.

## 8. Statistics

- **Proportions:** Wilson score interval (behaves sensibly at small n and at 0% / 100%).
- **Differences of proportions:** standardized over tasks, with a stratified Newcombe
  interval. Every condition is planned with the same runs per task, so a comparison
  averages the per-task differences over the tasks scored in both conditions (each task
  counts equally). Pooling the scored responses instead would compare different mixes of
  tasks whenever runs are missing, excluded, or not completed unevenly — a condition
  that fails hard tasks more often would look more accurate. Each condition's
  standardized proportion gets a Wilson interval with the effective sample size
  1 / Σ (w² / nₖ) (w = 1 / number of tasks), combined as in Newcombe's hybrid score
  interval (method 10; cf. Yan & Su, 2010, for the stratified form). With the same
  number of runs on every task this is exactly the unstratified Newcombe interval, which
  the tests check against statsmodels and Newcombe's (1998) worked example. In 4,000
  simulated studies with equal per-task accuracy but one condition losing most
  hard-task runs, the pooled interval reported a difference 7.8% of the time at 3 runs
  per task and 23% at 10; the standardized one 1.8% and 1.9%. Accuracy and the task
  success rate (errors and refusals count as failures) are both compared, and the
  limitations list each condition's not-completed runs when they differ.
- **Differences of medians:** percentile bootstrap, 2,000 resamples, seeded with the plan
  seed. The calculation sorts the observations in each group and puts the two
  samples in a deterministic order before drawing independently from each.
  If the interval for A minus B is [L, U], the interval for B minus A is
  [−U, −L]. For identical samples the bootstrap difference has a symmetric
  distribution. To keep both simulated bounds, the interval extends equally far
  on each side of zero using the larger absolute bound. Draws are processed in
  batches. Only the per-resample statistics are retained for the interval
  calculation. When a midpoint or a
  percentile would overflow during calculation, the calculation uses the same
  finite observations in a form that avoids that overflow.
- **Minimum size:** groups with fewer than `analysis.min_n` observations (5 by default,
  never less) receive an insufficient-data result. For proportions, the reported counts
  include only observations on tasks shared by the conditions in that comparison.
  An override assessment uses a single set of tasks shared by the condition and both
  references for its rates, intervals, and position. Per-condition summaries still
  describe all eligible observations in that condition. `--min-n` overrides the
  registered minimum and marks the analysis exploratory.
- **Assumptions, stated in every report:** responses are treated as independent, and
  intervals are conditional on the fixed task set — they say nothing about other tasks.
  Pairwise differences are descriptive, not significance tests; with many comparisons
  some intervals exclude 0 by chance.

### Cross-study manual UI comparison

`mblab compare LEFT RIGHT [--shared-tasks] [--json]` reads two different study directories
and displays separate condition summaries. `--json` prints structured JSON to stdout. The command writes no
files and makes no service requests.

Both definitions must use `manual_ui` for the same service. The platforms may match or
differ. Both studies need valid plans, definitions unchanged since planning, and records
that pass validation. Pilot studies are rejected. Mixed synthetic and observed records
within a study are rejected, as is a synthetic study paired with an observed study.
Two synthetic studies can be compared with a synthetic-data warning.

Compatibility requires the exact same task ID set and, for each task, the same prompt,
scoring rule, and reference answer. It also requires the exact same condition ID set
and, for each condition, the same default and per-message selection option IDs and
their labels. A missing per-message selection must match a missing selection.
Task and condition ordering, repetition counts, experiment metadata, and collection
periods may differ. Compatibility does not establish that the service's hidden routing
or deployed model stayed constant.

Each condition retains two independent summaries, one per study. Accuracy is correct
responses divided by scored completed responses, including format failures as incorrect.
Task success is correct responses divided by included recorded runs with an outcome,
including incomplete, refused, and error responses as failures. Completed responses
awaiting manual grading are excluded from both denominators. Protocol deviations are
also excluded from both rates. Unrecorded runs contribute to planned counts only.
Scored task coverage shows how many tasks contribute to accuracy, alongside the planned
and recorded counts. JSON also includes scored run counts for each task. Client-version
counts and collection timestamps in UTC use included records. Validation warnings are shown as codes
with counts. These details provide context for differences in coverage and collection
conditions.

These are descriptive summaries of separate studies, with records and rates kept
separate for each sample. Task coverage, collection period, client version, account,
usage limits, and other confounders can vary and affect the rates even with matching
definitions. Those factors prevent attributing a difference to the platform alone.
Server-side model identity remains unobservable in a manual UI study.

To collect another platform, create a new directory and copy only `experiment.yaml`.
Change `platform` before running `mblab plan`, then collect fresh observations there.
Keep the original study's plan, records, and grades in their original directory.

### Multi-study replication summaries

`mblab replications STUDY STUDY… [--shared-tasks] [--json]` applies the manual comparison
protocol to each collection. Study numbers follow the argument order so separate directories can
retain the same experiment ID. Each study has its own counts, exclusion decisions,
per-task coverage and denominators, using the scoring rules described above.

For each condition, collect the defined accuracy values and task success values
separately. Give each contributing study one observation. The median of an even
number of rates is the mean of the two middle rates. The range spans the smallest
and largest observed rate. A zero denominator contributes no value. With no
contributing study, all three statistics are null. Report the number of studies with
and without a rate alongside the statistics.

The command rejects repeat paths and identical complete parsed observation records
shared by different studies after protocol exclusions. Shared run IDs and identical
answer text alone are ordinary across repetitions. For both `compare` and
`replications`, send and recording timestamps match when they denote the same instant
to the microsecond, including through a change of UTC offset. Pairwise comparisons
retain both studies and give the number of matching included observations in
`overlapping_included_records`. Edited copies can escape exact
matching. Independence remains unverified, and the distribution reflects the tasks,
platforms, accounts, and dates represented in the supplied collections.

### Rates on shared tasks

Use `--shared-tasks` with `compare` or `replications` when some tasks have more
repetitions than others or collection is incomplete. The original summaries,
including the replication median and range, stay unchanged.

1. For each condition, find the tasks with a positive denominator in **every**
   input study. Do this separately for accuracy and task success. For example,
   a task with only refusals in one study can contribute to task success in all
   studies while dropping out of the accuracy comparison.
2. Within each study, divide correct responses by eligible runs for each shared
   task. Average these fractions with equal weight per task. For instance,
   3/3 and 0/1 give (1 + 0) / 2 = 50%, alongside the original 3/4 = 75%.
3. Check the number of shared tasks against the total. Adding a study can change
   the set for all earlier studies. Results describe that subset only. Differences
   in collection conditions and uncertainty from few attempts still matter.

With `--json`, each condition gains `shared_tasks.accuracy` and
`shared_tasks.success_rate`. Each contains sorted `task_ids` and a `studies` list.
The one-based `study_index` follows the command arguments. For each study,
`correct_by_task` and `eligible_by_task` give the numerators and denominators,
`eligible_runs` sums those denominators and `rate` is the mean of the per-task
fractions. An empty intersection gives an empty task list and count maps, zero
eligible runs and a null rate (a dash in the table).

### Shared tasks within a study

With `--shared-tasks`, `trend` and `api-trend` apply the same equal weighting and
metric-specific denominators as [cross-study comparisons](#rates-on-shared-tasks).
Each known client version or reported model ID forms one group. For each condition,
a task must have eligible runs for that metric in **all** named groups. If one
group has no attempts at a condition, no task qualifies for that condition.
Unlabelled runs stay in the original summaries.

Each group's condition rows gain a `shared_tasks` field in JSON. It is null for
the unlabelled group or when fewer than two named groups are present. Otherwise,
`accuracy` and `success_rate` each contain `task_ids`, `correct_by_task`,
`eligible_by_task`, `eligible_runs` and `rate`. An empty list of common tasks gives
a null rate. If every eligible attempt on the shared tasks fails, the rate is zero.

### Client-version trends

`mblab trend -s STUDY [--shared-tasks] [--json]` reads one non-pilot `manual_ui` study and reports
descriptive summaries by observed client version and condition. It uses the same
valid-plan, unchanged-definition, and record-validation requirements as `compare`.
Mixed synthetic and observed records are rejected. Synthetic data carries a text
banner and a JSON flag. The command writes no files and makes no service requests.

Version cohorts use `client_version` from included records. Surrounding whitespace is
trimmed and labels remain case-sensitive. Missing labels and `unknown` in any case
share one unknown cohort. Each label gathers all its observations, including later
returns to that version. A valid plan with no included records returns an empty cohort list.

The environment summary and cross-study comparisons use the same version grouping.
A change requires at least two known labels. The number of missing labels remains
visible under `unknown` in version counts and in per-run validation warnings.

Each cohort reports its included run count and first and last sent timestamps in UTC.
Per-condition summaries retain independent accuracy and task success denominators.
Accuracy uses scored completed responses, counting format failures as incorrect.
Task success includes incomplete, refused, and error responses as failures. Completed
responses awaiting manual grades and protocol deviations are excluded from both
denominators. Unrecorded runs contribute only to study-wide planned counts. Versions
are observed after collection, so no planned count is assigned to a version cohort.
Study-wide planned, recorded, and excluded counts accompany the cohort counts.
Distinct scored task counts show coverage for each condition in each cohort, and JSON
includes scored run counts per task. Text output omits conditions with no included
records in a cohort. JSON retains every condition, including empty ones. Validation
warning codes are reported with counts.

Every pair of known-version collection windows is checked for inclusive overlap.
Windows overlap when the later start is no later than the earlier end, so a shared
timestamp also counts. Grouping all observations of each label exposes interleaved
versions and returns to an earlier version through these overlapping windows. Unknown
versions remain visible in their own cohort and do not enter the overlap check.

These descriptive rates depend on the collection period, task coverage, account,
usage limits, and other confounders. Use the observed windows and denominators when
interpreting differences between client versions.

### Accuracy change-point scan

`mblab change-point` tests the time order of binary outcomes within one chosen
condition of a registered, non-pilot manual UI or official API study. It uses the
same study-integrity checks as the trend commands. Counts refer to that condition.
Warning codes and their counts summarize the entire study. The JSON flag
`synthetic_data` and the terminal banner identify synthetic collections.

The default metric, `accuracy`, includes automatic and completed manual scores.
Format failures count as incorrect. With `--metric success_rate`, refusals, errors
and incomplete responses count as failures too. The success denominator therefore
includes all decided runs. Both metrics omit missing observations, protocol
exclusions and pending manual grades.

The scan uses the recorded send time in UTC. It considers each boundary between
distinct instants that leaves at least `--min-side` eligible runs per side.
Changing the metric can change the candidate set and the selected boundary.
When the sample is too small, no boundary qualifies, or every outcome is identical,
the result explains why the test field is null. Success scans add `decided_runs`
and use `insufficient_decided_runs` for a small sample. At a selected split they
add `before_decided` and `after_decided` to the totals and each `by_task` row.
Scored counts retain their original meaning.

Let `n` be the number of eligible runs, `S` their total correct, and `S_k` the
number correct in the first `k` responses. For each eligible boundary after observation
`k`, the statistic is `abs(n * S_k - k * S)`. The scan takes the largest statistic
and reports the earliest boundary attaining it. The last earlier send time and first
later send time bracket the split in the observations. Its location has no associated
confidence interval. The before/after counts describe the split selected from the data.

Under the null hypothesis, the joint outcomes are exchangeable across send times
within each task. The test keeps the task schedule and each task's number correct fixed.
An assignment counts in the upper tail as soon as any eligible boundary reaches or
exceeds the observed maximum. Each assignment contributes at most once. Up to 9,999
distinct assignments, the exact p-value is the fraction whose maximum is at least the
observed maximum. For a larger space the command uses the registered plan seed and draws
9,999 independent assignments with replacement. With `b` maxima at least as large as the
observed one, the Monte Carlo p-value is `(b + 1) / 10000`. [Phipson and Smyth (2010)](https://doi.org/10.2202/1544-6115.1585)

With `--shared-tasks` the command also describes the selected split in
`test.shared_tasks`. The sorted `task_ids` are the intersection of tasks with
positive denominators on both sides for the chosen metric. Each side reports the
mean of those task rates, total eligible runs on those tasks, and the correct and
eligible counts per task. An empty intersection yields two null rates and zero
eligible runs. This comparison is descriptive. The original scan still uses all
eligible runs and its p-value applies only to that scan.

Choose the condition, metric and minimum segment size in advance. The p-value covers
the time boundaries in that scan. Exploring extra metrics or conditions, changing the minimum, or
retesting after each new observation introduces further selection. Shared conversations,
sessions, bursts of errors, or changes in grading can invalidate exchangeability.
A candidate warrants investigation of those factors before drawing conclusions about
model releases or provider behavior.

## 9. Per-message selection vs. default: the decision table

For a test condition with default *X* and per-message selection *Y*, the reference
conditions are *X with no per-message selection* (default-only reference) and *Y with no
per-message selection* (per-message reference). For each metric (accuracy, thinking
indicator rate, median response time, median displayed thinking time):

Let *gap* be the difference between the two references and *f* the pre-registered
`analysis.equivalence_fraction` (default 0.5). The **equivalence margin** is ±*f* × |gap|.

| Step | Check | Result |
|---|---|---|
| 1 | Any group below the minimum size | **insufficient data** |
| 2 | The two references are not distinguishable (interval of their difference includes 0) | **references not distinguishable** — the metric cannot say which selection applied |
| 3 | The interval for (condition − per-message reference) lies inside the margin | **consistent with the per-message selection** |
| 4 | The interval for (condition − default-only reference) lies inside the margin | **consistent with the default selection** |
| 5 | Differs from both references, on opposite sides | **between the two references** — e.g. the per-message selection applied in some runs only |
| 6 | Differs from both references, on the same side | **differs from both references** — look for confounders |
| 7 | Anything else | **inconclusive** — the intervals are too wide to place the condition |

"Not distinguishable from a reference" is never read as "consistent with it": the
interval has to fit inside the margin. With *f* = 0.5, "consistent with the per-message
selection" means the condition is, with the stated confidence, closer to the per-message
reference than to the default-only one; a stricter *f* (e.g. 0.25) asks for "behaves
like it" and needs more runs.

Every assessment also reports the condition's **position** *λ* = (condition − default-only
reference) / (per-message reference − default-only reference), with a percentile
bootstrap interval: 0 is the default-only reference, 1 the per-message reference, 0.5
halfway, and values outside 0..1 lie beyond a reference. A timing position too
large in magnitude to represent is unavailable. If only a resampled position
overflows, the report shows the point estimate without an interval.

How the rule behaves, from 2,000 simulated studies per row (accuracy, 18 runs per
condition, references at 50% and 100%):

| Condition truly at | Previous rule: called "consistent" | *f* = 0.5 | *f* = 0.25 |
|---|---|---|---|
| the per-message reference | 100% (per-message) | 88% (per-message) | 4% (per-message) |
| halfway | 75% (either reference) | 3% | 0% |
| 30% of the way (a partial override) | 87% (either reference) | 1% | 0% |
| the default-only reference | 94% (default) | 2% (default) | 0% |

With references at 50% and 90%, or with fewer clean differences, most results at this
sample size are *inconclusive*; that is the honest reading of 18 runs per condition, and
the position column still shows where each condition lies.

When *X* and *Y* are the same (the "stacked" case, e.g. Extra High twice), there is one
reference, and the result is **no difference detected** (which is not evidence of
equivalence) or **difference detected** (cause not identified).

Displayed labels are summarised separately, as counts, and are not mixed into this
table. If a hypothesis declares `predicted_pattern`, the report counts how many
assessments that place a condition (steps 3–6) show that pattern — a description of the
sample, not a test of the hypothesis, and the metrics are related, so the assessments
are not independent. A `no_difference` prediction is never counted as shown, since not
detecting a difference is not equivalence.

The plan saves the confidence level, the minimum group size (at least 5), and *f*
from `experiment.yaml` under `analysis:`. Analysis uses the working definition plus
any `--confidence` and `--min-n` overrides. When those effective settings differ
from the saved values, the CLI and report mark the results exploratory.
The reproduction commands include any options needed beyond the working definition.

## 10. Validation

`mblab validate` reports errors (the data is wrong), warnings (protocol problems or
threats to validity), and notes. It checks: plan integrity; records against the plan
(unknown runs, duplicates, changed conditions); prompt wording; new-conversation flag;
confounder keys and values; client-version changes; latency instruments; synthetic and
observed records in one study; definition changes after collection; order deviations;
identical long responses in different runs (copy-paste mistakes); grade consistency; and
possible personal data in free text (the matched value is never printed).

For a script or CI job, run `mblab validate -s STUDY --json`. It writes one JSON
document (schema version 1) to standard output. The exit code matches its `status`.

| Exit | Status | Meaning |
|---|---|---|
| 0 | `passed` | Validation finished with no errors. Warnings also pass unless `--strict` is set. |
| 1 | `failed` | Validation found errors, or warnings with `--strict`. |
| 2 | `load_error` | The study could not be loaded. Both `coverage` and `issues` are `null`. |

`issues` groups counts by severity (`error`, `warning`, `info`) and code.
A single `missing_runs` note can describe many runs. Use
`coverage.missing_runs` for the number of planned IDs with no readable record.
`readable_records` counts rows, including duplicates. `excluded_records` counts
readable rows marked with a protocol deviation. `unreadable_records` counts
malformed record lines. Line errors from all three ledgers appear in `issues`.
A partial collection can pass validation.

JSON omits paths, run IDs and diagnostic messages. Use the default text output
for local details. `--quiet` hides informational messages in text output only.

Unreadable lines in `records.jsonl`, `grades.jsonl` or `api-unrecorded.jsonl` (bad JSON,
bad UTF-8, wrong fields) are errors for that line only. Commands that rewrite a file keep
such lines byte for byte, and keep the previous file as `.bak`, instead of dropping what
they cannot parse. All writes happen under one study-wide lock, after reading the files
again, so concurrent commands cannot lose or duplicate a run.

**File formats.** `experiment.yaml`, `plan.json`, and each record and grade state their
format in `schema_version` (format 1 so far). Optional fields added by later versions are
left out of a file while unset, so a definition that does not use them keeps its hash and
a study that does not use them stays readable by earlier versions; earlier versions
refuse a field they do not know rather than ignore it. A version that reads a newer
`schema_version` refuses the file (or, in `records.jsonl` and `grades.jsonl`, reports the
line and keeps it untouched) with a message that says to update; an unknown field or
scoring method is reported with the same advice, or to check the spelling.

**Checking a shared report.** The report's *Reproduction* section hashes the parsed
definition and run plan, plus the raw record and grade files. For official-API studies
it also hashes `api-unrecorded.jsonl`, which tracks attempts that may have been billed.
The section gives the code version, git commit, and commands to repeat the analysis,
including any options that differ from the pre-registered ones. The commit comes from the git
checkout the code runs from, or from pip's record of a `git+https://…` install; when
neither is available the report says the commit is not recorded, and when the checkout
has uncommitted changes it says the exact code cannot be installed.
`mblab report --check FILE` makes the report again and compares it with `FILE`, ignoring
only the generation time and the lines naming the code; it writes nothing and exits with
status 1 when anything else differs. Without `--check`, `mblab report` does not replace an
existing report whose content differs unless `--force` is given, so following a
reproduction recipe cannot overwrite the report being checked.

`mblab manifest` records the raw SHA-256 of each of the five study inputs, including
the exact spelling, whitespace, and line endings of the definition and plan. It accepts
regular files and records an absent optional input as `null`. Reports, exports, and
backups fall outside its scope. Checking a trusted reference establishes byte equality
for those inputs. Use `mblab validate` to assess their contents and retain independent
collection evidence if you need to establish their origin.

## 11. Threats to validity

- **Construct:** a displayed label is not ground truth; accuracy and time are proxies
  that a model change *could* move, not measurements of the model itself.
- **Internal:** usage limits and automatic fallback, server load and time of day, app
  updates, memory or custom instructions, tool use, and the experimenter's expectations
  when copying labels (mitigated by verbatim recording and pre-registered aliases).
- **External:** one account, device, region, and period; results may not transfer to
  other plans, platforms, or next month's service.
- **Statistical:** small samples; six tasks; correlated responses within a task.

## 12. Official-API studies (`official_api`)

An official-API study sends the same kind of pre-registered tasks through a provider's
official API instead of a client app. The implemented case is the OpenAI Responses API
with `reasoning.effort`, through the official `openai` Python SDK (the `api` extra:
`pip install -e ".[api]"` in a clone). The bundled template `openai-reasoning-effort` compares
low / medium / high effort of one model on the six tasks of the UI experiment.

**Definition.** `execution_method: official_api` requires an `api` section (`provider`,
`model`, optional `max_output_tokens`) and a `reasoning_effort` on every selection
option; one condition per option, and no `message_override` (every request carries
exactly one setting). Two options may not send the same effort. These fields are
rejected in `manual_ui` definitions, and they are left out of the definition hash when
unset, so plans of UI studies made before they existed stay valid.

**What is sent.** `model`, the task prompt as `input`, `reasoning: {effort}`,
`max_output_tokens` if set, and `store: false` — nothing else (no instructions, tools,
or conversation state). `mblab run-api --dry-run` prints these requests without sending
anything or needing a key. `run-api` refuses to send if `experiment.yaml` changed after
the plan, if the study is not `official_api`, or if `records.jsonl` has unreadable lines.

**What is recorded.** Each record copies its identity from the plan, like a UI record,
with `latency_method: client_timer`, `client_version` set to the SDK version, and an
`api_reported` object holding what the response contained: response id, model id,
status, echoed reasoning effort, service tier, incomplete reason, error, and token usage
(input, cached input, output, reasoning, total). A value the API did not return stays
`null`; nothing is computed from other values. Status mapping: `completed` → completed
(or *refused* if the only content is a refusal), `incomplete` → incomplete,
`failed` → error; any other status stops the run without a record. A completed response
with empty text is recorded as returned and scored as a format failure.
JSON imports require at least one non-null API field. If the provider status is
present, the recorded outcome must follow the same mapping. Older records can omit
the status. For stored conflicts, `mblab validate` reports `api_status_mismatch`
and the run is ineligible for performance analysis and blind grading.
`api_reported` is rejected in UI records, and client-display fields (displayed label,
thinking indicator) are rejected in API records.

| Quantity | Source | Notes |
|---|---|---|
| Model id | `response.model` | Often a dated snapshot of the requested name; several ids in one study are flagged |
| Echoed effort | `response.reasoning.effort` | A mismatch with the requested effort is flagged |
| Reasoning tokens | `usage.output_tokens_details.reasoning_tokens` | Part of output tokens; missing counts are not treated as zero |
| Response time | Client-side timer around the SDK call | Includes network and provider queueing; final attempt only |

**Execution.** Runs are sent one at a time in plan order, at least `--min-interval`
seconds apart (default 1 s), with the SDK's own retries switched off. Rate limits,
failures to establish a connection, and server errors are retried up to twice with exponential backoff. The record
then notes the failed attempts, and its timestamp and latency refer to the final attempt.
Other errors (rejected parameters, authentication, `insufficient_quota`) stop the run at
once. Each successful response is appended immediately. Resuming skips recorded and
held runs. Ctrl+C during pacing or retry backoff leaves the next request pending. The key is
read from `OPENAI_API_KEY` only, passed to the SDK, never printed or written, and
scrubbed from error messages. If `OPENAI_BASE_URL` is set, the CLI warns that requests
go to that host.

**Analysis.** The same metrics as §7 (accuracy, success rate, response time), plus per
condition: runs with API values, reported model ids, echoed-effort mismatches,
incomplete reasons, reasoning tokens (median and quartiles), and input/output token
totals. A run contributes to API coverage if any provider field has a non-null value.
Individual metrics use their own counts, including measured zeros.
Validation flags `inconsistent_api_usage` if cached input exceeds input, reasoning
exceeds output, or the reported total is incompatible with the known counts. For
example, a cached input count of 3 and a reasoning count of 2 require at least 5
total tokens, even when the input and output counts are missing. The response's
token counts are then omitted from token summaries and comparisons. Other
measurements and the task outcome follow their usual eligibility rules. CSV and
JSON per-run exports preserve the reported counts with a `token_usage_problem` field.
Pairwise differences (§8) include median reasoning tokens. There is no
per-message decision table (§9) and no displayed-label analysis.

**Cost.** Every request is billed to the key's account for input and output tokens,
with reasoning tokens billed as output. Higher effort tends to use more tokens; a
`max_output_tokens` cap bounds each request but responses that reach it are recorded as
incomplete. Rate limits, server errors, and failures to connect at all are retried. A
read timeout or a dropped connection can come after the API accepted (and billed) the
request, so such a run is not retried automatically: it is logged in
`api-unrecorded.jsonl` and held back like a response that could not be recorded.
Reports list token totals per condition for placed records with consistent input and output counts,
including protocol deviations and records with conflicting statuses. If a nonempty
response ID occurs on several placed records, every copy is ineligible for token
totals, including copies without usage.
For performance and blind grading, IDs are compared among placed records without
protocol deviations. If an ID occurs more than once in this group, every copy is
omitted. A missing or blank ID alone does not establish duplication. `mblab cost` estimates token costs with a supplied rate card under the
coverage rules below.

Immediately before each SDK call the runner writes a provisional hold to
`api-unrecorded.jsonl` under the study lock. It contains the run ID, a local
start time and a fixed reason. The write finishes before the request timer starts.
After a successful record flush or a known rejection, the runner restores the
prior log bytes (or removes a newly created log) before proceeding. For an
uncertain outcome it replaces the provisional entry with the available evidence.
A failed update stops the batch. An interrupted process can leave a hold even if
the provider never received the request, or leave both a record and a hold if it
stopped after saving. A hold alone cannot establish a charge. The cost estimate
counts attempt entries from the same loaded snapshot as its records.

Ctrl+C during an SDK request leaves its outcome unknown. The runner logs the attempt
in `api-unrecorded.jsonl` and exits with code 130. It also logs a hold if a returned
response cannot be converted or saved, retaining usable ID, status and token counts.
An unreadable HTTP success response (invalid JSON, encoding, text blocks or
SDK validation failure) also creates a hold. A value or recursion error from the
SDK request itself can occur during decoding after dispatch. The runner holds
these ambiguous attempts and omits raw diagnostics from the ledger. An unrecognized
run ID in the log blocks the entire batch, even with `--resend-unrecorded`, until
it can be reconciled with the registered plan.
If the record write failed during a flush, the response can appear in both ledgers.
The report uses eligible records for condition totals. Even with `--resend-unrecorded`,
a readable record prevents a second send. If the hold write also fails, check provider
activity and both ledgers before resuming. Only one command writes to a study at a time,
and `run-api` reads the study again under that lock, so a run recorded meanwhile is
skipped instead of being sent (and billed) twice.

### Reviewing and resending held attempts

`mblab api-review --json` groups readable log entries in registered run order.
`held_runs` and `recorded_runs` count distinct registered IDs with log entries,
split by whether any readable record exists. `unrecorded_attempts` counts all
readable entries, including `unknown_run_attempts`. Unknown IDs and unreadable
lines are counted separately and block sending. `send_blocked` reflects local
study checks only. It says nothing about credentials or network availability.
Review output omits raw diagnostics, unregistered IDs, response IDs and prompts.

Input and output token sums cover only the attempt log, with independent
`input_tokens_reported` and `output_tokens_reported` denominators. A reported
zero contributes to coverage. A null sum means no valid counts when coverage
is zero, or a total too large to print when coverage is positive. A saved record
and a log entry may describe the same request. Do not add the two totals.

`run-api --resend-run RUN_ID` requires one held ID. It excludes every other run.
`--resend-unrecorded` includes both pending and held runs. Both options recheck
the ordered line hashes for each selected hold under the study lock. A removed,
new or edited attempt invalidates the selection for that run, even if the count
is unchanged. These checks cover the current invocation. A separate dry run
does not preserve a selection for a later command. During a batch the runner
checks the records file identity, size and timestamps before sending and before
appending a response. A detected change stops the batch. A response that could
not be saved remains on hold. An unclassified SDK exception also leaves a hold.

### API-reported model IDs

`mblab api-trend -s STUDY [--shared-tasks] [--json]` uses the response's `api_reported.model` as its
label. The requested model and output-token cap come from the registered definition.
The SDK version describes the client library. A provider can keep the same model ID
when its service changes. Differences in these summaries cannot establish a model release,
change point, or causal effect.

The command requires a non-pilot official-API study with an intact plan and consistent
records. It groups included runs by the exact nonblank model ID, with one group for
absent and whitespace-only IDs. Each group spans its first and last send timestamps in
UTC. Known groups overlap if their windows share any instant. A nonblank response ID
used by multiple included runs prevents a summary until the records are corrected.

Accuracy includes scored answers and format failures. Task success also counts errors,
refusals and incomplete responses. Both rates omit pending manual grades and protocol
deviations. Each condition shows the requested effort, the number of absent or mismatched
echoes, and scored task coverage. The study-wide counts include planned and recorded
runs because a pending run has no returned model. SDK and tier counts describe the
collection conditions for each group. All computations use local records.

Aggregate model IDs, service tiers, effort echoes and incomplete reasons use exact
nonblank API text. Empty and whitespace-only values supply no label. In analysis
JSON, `n_effort_missing` counts included runs without a nonblank echo, and
`n_effort_mismatch` counts included runs with an echo different from the request.
The SDK version counts group blank labels, `unknown`, and `openai-python unknown`
as missing, ignoring case and surrounding whitespace for these placeholders.

### Token cost estimates

`mblab cost -s STUDY --rates rates.json [--json]` is read-only and accepts official-API
studies. It makes no provider API calls and writes no files. `--json` prints structured
JSON to stdout. Prices are supplied as nonnegative decimal strings per million tokens
in USD, with up to 12 digits on each side of the decimal point. The format is illustrated in the
[README](../README.md#token-cost-estimates).

A rate row matches the exact reported model and service tier. Requested settings do
not fill missing reported values. One rate schedule applies across the study's
collection dates. Results include the SHA-256 of the raw rate-card bytes so the supplied
schedule can be identified. No current provider price is fetched or assumed.

For input tokens I, cached input tokens C, output tokens O, and their rates rI, rC, rO,
the estimate is `((I - C) × rI + C × rC + O × rO) / 1,000,000`, calculated with exact
arithmetic. Reasoning tokens are already part of O. For the fictitious USD rates 2,
0.5, and 6, input 1,000 including 200 cached and output 100 yields 0.0023 USD.

Pricing requires usable input and output counts and a matching rate row. Cached input
must be between zero and input tokens. A missing cached-input count permits calculation
when the two input rates are equal or input tokens are zero. Other missing or invalid
usage remains unknown, as do missing reported model/tier values and unmatched rates.
A reported total must equal input plus output, and reasoning tokens must fit within output.
The output lists missing model/tier rate pairs and the number of affected records.
In `unmatched_rates`, a blank or absent identifier is grouped under JSON `null`.
A subtotal is null if none of its runs could be priced and is zero if measured usage
at the supplied rates costs zero.

The requested effort for each condition comes from the study definition and is checked
against the frozen plan. Restore the planned settings if an edit has reassigned a
condition to a different effort. The saved registration must still match its original
hash and contain the full run matrix. Cost coverage uses the tasks in the registered
plan. Renaming or removing a task from the working definition does not remove usage
for its registered runs.
Eligible records include protocol deviations and error responses even when outcome analysis excludes
them. Repeating a nonblank response ID across placed records excludes each copy.
The estimator counts entries in `api-unrecorded.jsonl` separately. When a write error
leaves the same response in both ledgers, only its eligible record contributes to
the subtotal. Unreadable lines, unplaced records and records outside the official-API
scope have no price in the estimate.

The result reports priced/recorded counts and provisional subtotals by condition and
for the study. Coverage gaps and their reasons remain visible. Underlying charges
beyond these token rates, including tool fees, taxes, discounts, and subscription
charges, are not estimated.

**What it cannot show.** API-reported values are the provider's figures, recorded as
returned, not independently verified. How the provider applies an effort setting
internally, the hidden reasoning itself, and whether the weights behind a model id
changed during the study are not observable. API results describe API access with one
account and model id; they are not evidence about a consumer app such as ChatGPT.

**UI vs. API.** A study uses one execution method, and records of the other method are
rejected, so the two are never pooled. To relate them, run a UI study and an API study
on the same tasks and compare their reports side by side, with each report's own
limitations; response times from different instruments are never compared directly.
