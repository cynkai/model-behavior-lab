# Changelog

## Unreleased

### API recovery

- `api-review [--json]` lists attempts, saved-record status and token coverage
  by run offline. `run-api --resend-run RUN_ID` selects a single held run.
- Resends skip runs whose attempt history changed during confirmation. Batches
  stop on unexpected record edits and hold unclassified SDK failures for review.

### Trend comparisons

- `change-point --metric success_rate` counts refusals, errors and incomplete
  responses as failures. `--shared-tasks` compares equally weighted rates across
  common tasks at the selected split. Default accuracy JSON remains unchanged.
- `trend` and `api-trend` accept `--shared-tasks` to compare known client versions
  or returned model IDs on common tasks with equal task weights. The original
  summaries still include unlabelled observations. Trends now count scored
  outcomes once across all groups.
- Comparison and trend tables wrap long identifiers, timestamps and rates.
  Loading errors identify the affected input and direct users to local
  validation without printing private paths or field names.

### Analysis JSON

- `analysis_registration` lists the registered settings and which ones changed
  for this analysis. It distinguishes edits to the definition from changes to
  the applied settings and marks missing or invalid plans explicitly.

- Task rows now report planned repetitions, pending grades, incomplete attempts,
  task success and the counts behind the most common answer share. Reports and
  the dashboard compare correctness only among scored responses and show how
  many answers the automatic scoring rule could read.

- `mblab analyze --json` exports pilot status, collection-order counts, relative
  positions with available interval bounds, hypothesis verdict counts, and
  confounder and sensitivity results from the Markdown report.

### Fixes

- The API runner saves a hold before dispatch so an abrupt process exit cannot
  cause an automatic resend. Cost summaries use the loaded attempt log.
- Competing writers recovering a stale study lock now coordinate on the original
  lock file. Exiting writers leave replacement locks intact.

- New blind grading keys identify the registered plan. Imports reject ambiguous
  mappings and the agreement table wraps long task IDs.
- API batches hold unreadable success responses for review. Unknown run IDs in
  the hold log and invalid request spacing stop the batch before dispatch.

- Study creation, plan registration and benchmark publication preserve files that
  appear during a write without `--force`. Generated studies check file identity
  before rolling back interrupted writes.
- Study and benchmark report checks discard comparisons when a saved report or
  source changes during verification. Benchmark Markdown handles embedded CR and
  CRLF line breaks consistently.

- Blind sheets with an export ID reject unexpected columns containing data
  before skipping grades or filling missing grader names. Unmarked legacy
  sheets keep their existing behavior.
- Benchmark reports and the dashboard include documentation sources and dates.
  Selection names that match table headings retain separate results. Duplicate
  positions within a batch are flagged with both run IDs.
- Documentation access dates and date scoring targets require calendar dates
  in `YYYY-MM-DD` format in definitions and task packs.

- Collection order requires an intact plan. Rate and interval labels distinguish
  near-zero and near-perfect outcomes from exact endpoints. API token summaries
  preserve fractional medians and quartiles in tables, claims and comparisons.

- Generated entry sheets now flag populated columns with unknown names before
  skipping blank rows. Signed and scientific measurements and grades use the
  same decimal-comma ambiguity checks as plain numbers.

- JSON timestamps require explicit ISO times with offsets and preserve
  microseconds across records, grades, plans and benchmarks. Decimal inputs
  can no longer silently change yes/no flags by rounding.

- Registration settings, run numbers and confidence overrides reject inputs
  that would be rounded on save. Explicit file versions must be integers.

- Dashboard pages flag exploratory settings and reload replaced study and
  benchmark files even when their timestamps are preserved. Collection
  methods and observation limits follow the registered definition.

- Response time summaries and chart markers use the same median as comparisons.
  Small positive times stay visible. Nonzero relative positions that underflow
  are withheld, and usable estimates survive when only the bounds are unavailable.

- Record replacements check both destinations during preview and save.
  They publish an exact backup before replacing the ledger and stop if a
  link or directory would redirect the write. Grade imports and the API
  runner check their log destinations before saving grades or sending requests.

- Output paths can no longer create a directory in place of a study or benchmark
  input before a later `..` brings the path back to its parent.

- Older blind grading sheets now check all available material columns on
  scored rows. A changed answer or rubric stops the whole import, including
  preview and resume. Older sheets can still omit columns.

- API token counts require nonnegative JSON integers. Blank text alone no
  longer counts toward API coverage. Stored records and imports now agree
  on rejecting explicitly blank API definition hashes.

- Reports, analysis and scored exports retain pilot and demo warnings after
  definition edits. Scored CSV and JSON rows now include a `pilot` flag.
  Only records matched to the plan contribute recorder names. Damaged plans
  no longer show a full randomized design in the report.
- Manual recording and API collection stop in synthetic studies. Import checks
  the final batch for mixed origins while allowing repairs and demo restores.

- Manual collection and entry sheets keep the registered prompt after edits.
  Imports check experiment versions, data origin, prompt deviations and API
  request hashes. A replacement that would duplicate an included API response
  ID now stops before any records or backups change.

- Saving or reading a manual grade must preserve its decimal value. The same
  check applies to manual thresholds and maxima in study definitions and task
  packs. Grade imports now stop if any existing grade is unreadable.
  Direct Python grade construction now checks the original points and maximum.
  Validation messages retain the digits that distinguish mismatched scales.

- Numeric scoring targets and tolerances must preserve their decimal value in
  study definitions, task packs and saved plans. A rounded boundary can no
  longer turn a wrong answer into a pass or hide a changed registration.

- Timing fields reject booleans and values that would change on save. Displayed
  durations are summed in decimal and kept as text when an exact total cannot
  be stored. The sign of zero no longer hides repeated observations across studies.

- Median differences now use the same bootstrap comparison in both directions.
  Swapping the groups negates the estimate and reverses the bounds. A report
  regenerated with the same seed may differ from one saved by an earlier version.

- Changing an existing condition's selections, picker labels or API settings
  can no longer reassign historical results. Validation identifies affected
  conditions, analysis omits their records, and collection pauses until the
  original settings are restored. Reports retain the registered design.

- `mblab import` stops before saving a batch if it contains an unknown
  confounder or an undeclared value. It also detects scored results CSVs and
  checks optional study identity fields on hand-prepared entry sheets.

- Wilson intervals for accuracy and task success now include exactly 0 for zero
  successes and exactly 1 when every outcome succeeds, including in analysis JSON.

- `mblab compare` reports how many included observations appear in both studies.
  `mblab replications` detects copied observations even when the send or recording
  time is written with a different UTC offset.

- `mblab report --check` identifies saved reports with invalid UTF-8. When two
  report commands write to the same new path without `--force`, the first complete report is
  preserved. The other command compares its result with the saved report.

- The condition dashboard shows measured response times, displayed labels, API
  observations and eligible comparisons before the first response is scored.
  The CLI, dashboard and report show how many outcomes contribute to task
  success. Responses awaiting a grade are counted separately.

- `mblab dashboard` passes `--server.showEmailPrompt false`, so a first run in a
  terminal no longer stops at Streamlit's email prompt before serving.
- The report's note under the condition comparison table counts only comparisons
  that have an interval. Rows marked "insufficient data" were counted too, so a
  study with too little data still read "with 18 comparisons some intervals will
  exclude 0 by chance".
- The dashboard's response-time chart plots 0 s responses on a symmetric log scale
  instead of dropping them, so its median tick matches the report's median.
- Bootstrap comparisons preserve finite response-time medians and interval bounds
  when intermediate arithmetic exceeds the floating-point range. A normalized
  position too large to represent is reported as unavailable. Very small reference
  gaps retain the registered equivalence margin when assigning a verdict.

- Benchmarks now evaluate the full value of each structured answer. Multiple
  answer lines are unreadable. A blank raw response and non-integer intermediate
  counts are rejected before a report can be verified.

### Performance

- Bootstrap intervals draw their resampling indices in bulk from the same
  Mersenne Twister state `random.Random` uses, instead of one Python call per
  draw. Seeded intervals are bit-for-bit unchanged. On a synthetic 4,796-run
  study `mblab report` went from 19.5 s to 6.4 s.

### Repository hygiene

- `.gitignore` covers `<study>-pilot/` directories, so a pilot created next to
  `my-study/` as the protocol describes is not committed by accident.

### Personal data and secret scan

- `mblab validate` also flags Korean landline numbers written with separators,
  foreign registration numbers, PEM private keys, JSON Web Tokens, Stripe keys,
  GitHub refresh tokens, GitLab, Hugging Face and npm tokens, Google OAuth access
  tokens and Slack webhook URLs. Diagnostics that quote recorded text redact the same
  spans. Plain digit runs and public keys are still not flagged.

### Observation timestamps

- Timestamps with a fraction on the hour or minute, such as `2026-07-01T12.5` or
  `12:30,5`, are rejected with a message asking for seconds. Python 3.13 and earlier
  read such a fraction as part of a second (`T12.5` became `12:00:00.5`, not 12:30),
  and Python 3.14 refused it, so the same input gave different results by version.
- CI tests Python 3.14.
- CSV and native JSON imports reject ISO timestamps with meaningful precision beyond
  microseconds or an invalid UTC offset such as `+09:60`. If any row fails, the batch
  leaves the study's records intact.
- Run records preserve the instant for historical time zones and explicit offsets
  with seconds by storing the equivalent UTC timestamp.
- Manual recording in the CLI and dashboard lets the operator correct an invalid
  send time while retaining the response they have already entered. The dashboard
  also keeps the form open if a stopwatch reading is too large to estimate a send time.

### Client versions and API-reported labels

- Validation and reports flag a client-version change only when at least two known
  versions were observed. Manual version counts combine labels that differ only in
  surrounding whitespace and group missing versions under `unknown`.
- API summaries distinguish a missing reasoning-effort echo from one that differs
  from the request. Blank model IDs, service tiers and incomplete reasons no longer
  count as distinct values. Cost summaries group blank rate identifiers with missing
  ones. Per-run exports retain the original text.

### Resuming official API collection

- `mblab run-api` holds a run when Ctrl+C interrupts its SDK request. Resuming skips
  the possibly billed attempt. An interrupt during pacing or retry backoff leaves
  the next request pending.
- If a returned response cannot be converted or saved, collection stops and the
  hold retains usable response metadata. After a write error, a readable record
  prevents resending even with `--resend-unrecorded`. If neither write can be
  confirmed, the CLI identifies the ledgers to check against provider activity.

### API response status and token usage

- `mblab validate` warns when reported token counts contradict one another.
  Token medians, comparisons and totals omit those counts. Task scores remain
  eligible, and per-run exports retain the counts alongside `token_usage_problem`.
- The pre-sharing check also scans text reported by the API and text fields in
  the held-attempt ledger. In `mblab analyze --json`, each held attempt now
  contains only its input and output token counts. Missing or invalid counts are null.
- JSON imports check the recorded outcome against the API's reported status. For
  example, a response marked `failed` by the provider can only be recorded as
  `error`. An import also needs at least one non-null API field.
- `mblab validate` identifies conflicting statuses in previously saved records.
  Analysis and blind grading omit those outcomes. The report, CLI and dashboard
  still show usage from distinct, placed responses with both token counts, even
  when every outcome is withheld. Token totals and per-run CSV and JSON exports
  preserve exact integers alongside missing counts.

### Study report scope

- Analysis and reports compare the effective confidence level, minimum group size,
  and equivalence fraction with the saved registration. The exploratory label also
  covers edits made in `experiment.yaml`.
- API interpretation uses the study's own task set. The evaluation method explains
  how pending manual grades affect the task-success denominator.

### Recording and historical API costs

- `mblab record` asks for the stopwatch reading again if the value is invalid or
  would put the suggested send time outside the supported range. It keeps the
  response already entered.
- `mblab cost` uses the registered plan's task list to place historical API
  observations, including tasks renamed or removed from the working definition.

### Numeric answer parsing

- Tuple and list scoring accepts mixed comma spacing such as `(37,130, 7)`
  when the grouped reading has the wrong number of values.
- Thousands separators are recognized only in the integer part of a number.
  Study scores and benchmark counts no longer merge separate values such as
  `0.5,123` into a single decimal.

### Working with partially filled spreadsheets

- Newly generated entry and blind grading sheets preserve leading apostrophes
  in observer and grader input. An exact-match answer such as the Python literal
  `''` keeps both characters through scoring. Use `mblab import --literal-entry-text`
  for a manually prepared entry CSV that contains literal text.
- `mblab grade import --resume` appends new grades from a partially imported sheet
  and skips unchanged, verified grades. Conflicting rows prevent the entire import.
  Use `--dry-run` to check the sheet before writing to the ledger.

### Displayed model labels

- `mblab labels --json` reports verbatim labels from registered manual UI runs, their
  display locations, and how many record rows were skipped. Missing locations have
  their own count. The inventory identifies pilots, synthetic studies and definition
  changes since planning.
- CSV import preserves surrounding whitespace in nonblank labels and locations.
  Result exports include the display location and report omitted rows. The CLI
  shows bracketed labels literally during recording and inspection.
- `mblab pilot` now prints commands for the study's execution method. Official API
  pilots start with an offline preview of one request.

### Displayed thinking time

- New records infer seconds only from a complete duration. For example,
  `1분 12,5초` gives 72.5 seconds, while `1,234.5 seconds` retains the label and
  leaves seconds empty. CSV import preserves the original nonblank label and
  gives an explicitly entered number of seconds priority.
- Existing records keep their stored seconds. When reviewing an older study,
  compare ambiguous labels with their saved values.

### Pre-sharing validation

- `mblab validate` checks text fields in readable record and grade entries even
  without a plan or a matching run. Warnings identify the field in the ledger.
- Validation messages mask detected personal data and credentials, including when
  an exclusion reason or other diagnostic quotes the same value.

### Collection progress

- `mblab status` counts distinct planned run IDs by their registered condition. It
  shows the readable row count separately when duplicate or unplanned IDs occur.
  The dashboard marks invalid records in the plan.
- API studies use the same preflight for next-run guidance and `run-api --dry-run`.
  When sending is blocked, the CLI and dashboard show the reason and the dashboard
  keeps the plan available for inspection.
- `status` and `next` preserve bracketed study labels and run IDs. Their follow-up
  commands quote study paths and run IDs for POSIX shells.

### Study reports

- The experimental environment table lists missing confounder responses in a separate
  column when any are missing. In `mblab analyze --json FILE`, `environment.confounders`
  counts recorded values and `environment.confounder_missing` gives missing counts by ID.

### Study validation

- `mblab validate --json` prints a versioned result with the validation decision,
  collection coverage and issue counts by severity and code. It also returns a
  JSON result when the study cannot be loaded.
- Text diagnostics preserve bracketed input values. Unreadable ledger files
  produce a load error, and exclusion counts include every readable record marked
  with a protocol deviation, even when its plan entry is missing.

### Manual grading

- Fractional grades use their exact decimal mean for the inclusive pass threshold.
  Reanalyzing a saved study can correct a previous pass/fail decision at the boundary.
- Blind grading imports compare rubric cells at their entered precision and report
  point values that fall outside the scale or would change when saved.

### Benchmark scoring

- `mblab benchmark show DIR --json` prints versioned, machine-readable scores for
  the selected batches, with per-answer denominators, per-condition totals, and
  per-run checks. Repeating a batch selector counts and lists that batch once.
- Condition comparisons recognize equal numeric answers written with different
  decimal precision, such as `1.5` and `1.50`.

### Verifying benchmark inputs

- `mblab benchmark manifest DIR` fingerprints the exact bytes of `benchmark.yaml`
  and `runs.jsonl`. Save a reference with `--out FILE` and check a transferred copy
  with `--check FILE`.
- Benchmark report generation and verification stop if either input changes during
  loading, rendering or comparison with the saved Markdown. Reproduction commands
  use the registered benchmark ID so a renamed copy reproduces the same report.

### API evidence and study comparisons

- API coverage counts runs with any reported field, including zero token counts.
  Held attempts appear in reports even when no response was saved. Input and output
  token subtotals each show how many held attempts supplied a valid count.
- Cost estimates check the original plan's hash, run matrix and condition settings
  before attributing recorded usage to conditions.
- Two-study comparisons detect when both paths refer to the same directory, including
  case variants on a case-insensitive filesystem.

### Analysis of larger studies

- Bootstrap intervals use batches to limit peak memory while preserving the seeded
  draws. Pairwise comparisons reuse condition summaries and select shared tasks for
  each pair. Change-point permutations stop checking a draw once it qualifies for
  the inclusive tail.
- Collection order and the 24-hour future-time check use elapsed time across
  clock changes. Two observations an hour apart during a repeated local hour remain
  comparable before and after saving the study.
- Comparison tables retain the sign of small differences and interval bounds.
  Reports, verdict explanations and the dashboard show the registered equivalence
  margin at its configured precision.

### Task pack preparation

- `mblab tasks export --task ID` can select specific tasks in definition order.
- `mblab tasks validate` checks a pack with the selected experiment template's normal
  initialization rules without creating a study.

### Answer scoring and blind grades

- Sequence rules count each name as a separate mention, including when registered
  names share words. Numeric list rules accept compact tuples such as `(37,130)`
  while preserving grouped numbers that fit the registered list length.
- Regex answer frequencies preserve case and whitespace. Labelled answers work with
  CR, LF and CRLF line endings. A Markdown-only final line counts as a format failure
  under the last-line rule.
- New grades imported from a verified blind sheet retain a fingerprint of the graded
  material. After a rubric or response changes, validation identifies affected grades
  and scoring and agreement exclude them. Historical grades remain readable.

### Offline observation collection

- Manual collection checks the stored run matrix before showing prompts, preparing
  entry sheets or saving records. Status still shows collection progress and validation.
- `mblab template` preserves a filled sheet. Choose a new `--out` path for a new
  sheet, or pass `--force` to replace its contents. New sheets identify their plan
  and definition so an import can catch observations entered against an earlier revision.
- CSV imports preserve verbatim prompts for declared deviations, and bulk imports
  reuse the plan index and process duplicate and newly added run IDs in one pass each.

### Registered evidence and report verification

- Validation checks that the stored plan covers each registered condition, task and
  repetition once with the settings in its original definition. API previews and sends
  require a valid plan.
- Analysis and blind grading omit included API records that share a nonempty response
  ID. Usage totals also check protocol-excluded records for shared IDs.
- Reports, analysis JSON and the dashboard distinguish missing runs from unreadable,
  invalid and protocol-excluded records. Report verification handles carriage returns
  and compares result rows even when their labels resemble generation metadata.

### Pilot and demo destinations

- `mblab pilot` and `mblab demo` protect existing studies, observations, grades and
  held API responses when given `--force`. A matching unrecorded pilot or synthetic demo
  can be regenerated under the study lock while preserving unrelated files.

### Benchmark answer definitions

- Task-ordering benchmarks now require each of the three scored answers exactly once.
  Definitions with missing or repeated checks, or labels that match another field's
  answer line, report an error before any results are generated.

### Dataset plugins

- `mblab tasks plugins` lists installed dataset providers and their versions.
  `mblab tasks build NAME --out FILE` runs one provider and saves validated tasks in
  a portable JSON pack for use with either study template.

### Confidence intervals

- Confidence interval labels retain the full selected level in study reports, CLI
  summaries and dashboard charts, including fractional percentages such as 99.5%.

### Numeric answer fidelity

- Study and benchmark scoring read leading/trailing decimal points and scientific
  notation as complete numbers. Study comparisons preserve exact answer digits and
  decimal tolerance boundaries, preventing rounded or underflowed answers from passing.
- Distinct-answer summaries retain numeric differences beyond six significant digits.
  Benchmark diagnostics handle extreme scientific exponents without expanding them
  into unbounded error magnitudes.
- Study reports preserve the evaluated digits of registered numeric targets and
  tolerances. Manual score details also retain the evaluated mean and scale.

### Task coverage in comparisons

- `mblab compare` and `mblab replications` accept `--shared-tasks` to show
  accuracy and task success with equal weight for each task observed for that
  metric in every study. JSON includes the per-task counts for each study.
  The option preserves the original summaries.

- Pairwise proportion comparisons report the number of observations on shared tasks
  and apply the registered minimum to those counts. Override assessments use tasks
  observed in the condition and both references for every rate, difference, and position.

### Accuracy over time

- Study reports, the dashboard, and analysis JSON order the collection period by
  the actual send times when recorded UTC offsets differ.
- Trend and comparison commands report a date error if an observation's offset
  would place it outside the supported UTC calendar.

- `mblab change-point` scans saved responses in one registered condition for a change
  in accuracy. It reports before/after counts and calibrates the scan by permuting
  outcomes within tasks. Both manual UI and official API studies are supported.

### Export and report integrity

- `mblab manifest` saves or checks the raw SHA-256 hashes of the five study inputs.
  Copies can be verified in another directory, including changes to file presence.

- Study analysis, results exports, entry templates, and Markdown reports protect the
  study’s input files and recovery backup from accidental output-path collisions.
- The report’s reproduction section identifies the full parsed plan, including run order,
  and preserves the exact confidence override in its commands. Fresh collection instructions
  include the seed used to register the plan. A change to a study input
  while a CLI report is being generated or checked requires a retry.

### Importing observations and grades

- Blind grading export preserves existing sheets and their private keys, including
  sheets sent to graders or already filled in. Use `--out-dir` for a new round.
- Entry and blind grading sheets accept responses longer than 131,072 characters.
  CSV entry imports preserve the original line endings in quoted response cells.
- Study and benchmark definitions reject duplicate explicit YAML keys with their line
  and column. Stored plans and ledger rows reject repeated JSON keys. Study validation
  identifies unreadable ledger lines, and a correction preserves their original bytes.
- Entry sheets and blind grading sheets reject duplicate or missing headers, row width
  mismatches, and malformed quoting before saving any observations or grades.
- Record imports and blind grading keys reject repeated JSON keys. JSON Lines imports
  preserve Unicode line and paragraph separators inside response text.

### Registered plans during API collection

- API execution checks the confirmed plan and selected runs again under the study lock before
  starting the batch. Concurrently recorded runs are skipped. Resending a held run applies
  to the attempt history visible at preview time.
- Planning protects the original registration as soon as the study contains records, grades,
  API attempts, or unreadable ledger entries. A lost plan must be restored from backup.

### Local task packs

- `mblab tasks export -s STUDY > pack.json` exports ordered tasks from the validated
  current experiment definition, including prompts, scoring rules, reference answers,
  and any answer examples. It reads no run data and exports no responses or grades.
- `mblab init NEW --task-pack pack.json` replaces all tasks in the selected template.
  `--template` selects the experiment metadata. Packs use local UTF-8 JSON with
  `schema_version: 1` and a nonempty `tasks` array. User-authored packs are supported;
  executable code, dataset plugins, and remote fetching are not.
- The pack and resulting definition are validated before writing. Initialization refuses
  directories containing plans, records, grades, or held API responses, even with
  `--force`. Planning reads the definition under the study lock and freezes the imported
  tasks in the definition hash and snapshot.

### API-reported model summaries

- `mblab api-trend -s STUDY [--json]` groups outcomes by the model ID returned in each
  included API response. It reports separate denominators by condition, task coverage,
  observation windows, SDK versions, service tiers and reasoning-effort echo counts.
  It uses local records and requires no provider credentials.

### Client-version trends

- `mblab trend -s STUDY [--json]` summarizes one non-pilot `manual_ui` study by
  observed client version and condition. It requires a valid plan, an unchanged
  definition, and validated records. It writes no files and makes no service requests.
- Version labels are trimmed and case-sensitive. Missing labels and case-insensitive
  `unknown` share one cohort. Each label groups all its observations, including returns
  to an earlier version. Known-version collection windows are checked pairwise for
  inclusive overlap, including shared timestamps and interleaved observations.
- Cohorts show observed counts, first and last sent times in UTC, separate accuracy
  and task success denominators, and distinct scored task counts. JSON includes
  per-task scored run counts. Study-wide planned, recorded, and excluded counts and
  validation warning counts accompany the results. A valid plan without records
  returns empty cohorts. Mixed synthetic and observed records are rejected, and
  synthetic studies carry a text banner and a JSON flag.
- Summaries keep versions separate and perform no statistical change-point detection.
  Differences cannot establish a causal version or platform effect. The roadmap marks
  client-version summaries complete within partially implemented version monitoring,
  with API/model monitoring remaining future work.

### Recording while a study changes

- Manual entry and import check the definition and registered plan used to prepare the
  records before saving. A rejected interactive CLI entry remains available as a separate
  JSONL draft. Dashboard form submissions are tied to the study and registration displayed
  when the form was opened.

### Corrections to graded records

- Recording and importing corrections check stored grades before writing the batch.
  A correction to graded material requires a new grade. Metadata-only corrections
  preserve the original scores when the graded record can be identified uniquely. API execution
  stops before sending when a planned run has grades and its response record is missing.

### Multi-study replication summaries

- `mblab replications STUDY STUDY… [--json]` reports each compatible manual UI collection’s
  counts and task coverage, plus the median and range of each condition’s study-level rates.
  Repeated roots and identical included observations across studies are rejected.

### Cross-study manual UI comparison

- `mblab compare LEFT RIGHT [--json]` compares two compatible `manual_ui` studies in different directories for
  the same service, on matching or different platforms. It writes no files, and
  `--json` prints structured JSON to stdout.
- Matching requires identical task IDs, prompts, scoring rules, and reference answers,
  plus identical condition IDs and selected default/per-message option IDs and labels.
  Repetition counts, definition ordering, experiment metadata, and collection periods
  may differ. Both studies need valid plans, stable definitions, and validated records.
- Pilot studies, mixed synthetic and observed data, and synthetic-versus-observed
  comparisons are rejected. Two synthetic studies carry a synthetic-data warning.
- Each study retains its own per-condition accuracy and task success denominators.
  Format failures count as incorrect in accuracy. Incomplete, refused, and error
  responses count as failures in task success. Pending manual grades and protocol
  deviations are excluded. Scored task coverage, planned/recorded counts, client-version
  counts and collection timestamps in UTC for included records, and validation warning
  codes with counts accompany the rates. Records and rates stay separate for each study.
  Collection period, client version, account, and usage limits can affect the rates and
  prevent attributing a difference to the platform alone.

### API token cost estimates

- `mblab cost -s STUDY --rates rates.json [--json]` estimates official-API token costs
  from a local rate card with decimal-string prices and exact reported model/tier matches.
  It writes no files and makes no provider API calls. `--json` prints structured JSON
  to stdout, including the raw rate-card SHA-256.
- Condition and study summaries show priced/recorded counts, provisional subtotals, and
  unknown coverage. Eligible deviations and error responses can be priced. Duplicate
  response IDs, held responses, unreadable lines, unplaced records, and out-of-scope
  records are excluded with counts. Reasoning tokens remain part of output tokens.
- Missing cached-input counts allow pricing when input rates are equal or input tokens
  are zero. Unknown costs stay distinct from priced zeros. One supplied schedule applies
  to all records, and charges beyond the supplied token rates are not estimated.

### Manual grading agreement

- `mblab grade agreement -s STUDY`, Markdown reports, and the dashboard's task page show
  per-task grading coverage, exact point agreement, and pass/fail agreement.
  `mblab analyze --json FILE` includes the underlying `grading_agreement` counts.
- Each unordered grader pair on an included, completed response contributes once.
  Grades with a mismatched rubric scale and all duplicate run/grader entries are excluded
  from both agreement and manual scoring. Unblinded grades are included. Tasks with no
  usable pairs show an em dash for agreement. These descriptive metrics cannot establish
  grading correctness or reliability.
- Blind sheet exports include only completed, protocol-adherent responses that match the
  plan. Import checks eligibility again, including for older sheets. Surrounding whitespace
  in a grader ID is trimmed in both imported sheets and existing grade records.
- Grading sheets preserve fractional rubric thresholds. Manual scoring accepts finite scales
  and can average grades near the largest supported score without overflowing.

### Dashboard charts

- Chart labels keep their matching background when the browser changes between light
  and dark mode before Streamlit redraws the chart.

### CSV timestamps

- `mblab import --default-tz` rejects malformed UTC offsets. For named time zones, CSV
  rows at repeated or skipped local times ask for a checked timestamp with an explicit offset.

### Blind grading

- Each new grading sheet identifies its matching key. Imports reject mismatched exports
  and scored rows whose response, prompt or rubric differs from the current study.
  Sheets and keys exported together by older versions can still be imported.

### Reporting repeat benchmark runs

- `mblab benchmark report DIR --report ID` writes one declared report.
  Add `--check` to compare it with the saved report. Omitting the ID processes every report.
- Existing reports keep their modification times on identical reruns. Before writing, the
  command checks all selected reports for conflicts. Use `--report ID --force` to replace
  a differing archive. Verification flags a file with invalid UTF-8 as a mismatch.
- Report paths are checked together so an alias in the benchmark definition cannot
  redirect a selected report over another archive. Output paths must stay inside the benchmark.
- Benchmark count scoring compares the recorded decimal value exactly, including multiple
  candidate numbers in one answer. Tables and chart tooltips preserve that value even when
  the plotted coordinate has to be rounded.
- Comparisons use the fraction of fully correct runs for each condition, including when
  the number of repetitions differs. Error descriptions distinguish wrong counts, missing
  or unreadable answers, and order errors. The valid-order total checks each permutation
  independently of its rank and the requirement to supply two different orders.
- The report and dashboard count the selected runs that retain full responses, send
  times, run order, and response times. The optional `notes_batches` field identifies
  the batches described by the collection notes and follow-up plans.

### Benchmark 01: the first observed results

- `benchmarks/benchmark-001-constraint-reasoning/`: one constraint-reasoning task, six
  conditions (default and per-message selections), one run each, recorded by hand in the
  ChatGPT tablet app on 2026-11-22. The runs hold the experimenter's structured
  summaries; the full response texts were not kept, and unrecorded values are null.
  Report: *Benchmark 01: ChatGPT Model Selection Override — Preliminary Results*.
- `mblab.task_ordering` computes the ground truth on its own (all 40,320 orders: 23 valid,
  first `ACBDEFGH`) and the intermediate counts a solution may report, so each wrong
  count is traced to where it went wrong. Rule 8 of the puzzle turns out to be implied by
  the others.
- `mblab benchmark show DIR` scores every run against that ground truth (4 fully correct,
  2 with a wrong count); `mblab benchmark report DIR [--check]` writes or compares the
  reports `benchmark.yaml` lists. Each report covers named batches, so later runs add a
  report instead of changing this one.
- `mblab dashboard -s DIR` opens a benchmark page for a benchmark directory: results by
  run, the counts given against the verified count, the default × per-message grid, the
  comparisons, and the error analysis.
- The condition checks of experiment definitions (`schema.condition_problems`) are shared
  with benchmark definitions.

## 0.2.0 — 2026-11-22

First tagged release. Every commit before it said "0.1.0", a version that was never
tagged, so a report made before this release cannot be traced to its code; reports now
name their commit.

Upgrading from 0.1.0: studies load unchanged (same files, same definition hashes), but
analysing them now uses the methods below — equivalence margins, task-standardized
comparisons, confounder checks — so their reports differ from reports made with 0.1.0
(`mblab report --check` shows where). Start a new study from the 0.2.0 templates to use
the new scoring rules and pre-registered analysis settings; their definition hashes
differ from 0.1.0's. `mblab report` no longer overwrites a report with different content
(use `--out` or `--force`), and `mblab plan --force` is refused once runs are recorded.

### Held API runs and result submissions

- `mblab status`, `mblab next`, and the dashboard's plan page list the runs `run-api` holds
  back (a billed response that could not be recorded) and point at the run `run-api`
  sends next. Before, they pointed at the first unrecorded run, which `run-api` skips. A
  damaged `api-unrecorded.jsonl` is reported instead of stopping `status`, and the
  dashboard reloads when the file changes.
- The README describes held runs and `--resend-unrecorded`, and no longer says that a
  request that timed out is retried (since the data-integrity fixes it is held back,
  because it may have been billed).
- Result submissions have one issue form per execution method. The official-API form no
  longer asks API submitters to confirm data "collected by hand in the official client";
  it asks them to confirm that every record came from `mblab run-api` and that no key or
  account id is shared, and it asks for `api-unrecorded.jsonl`. Both forms ask for the code
  version and commit from the report, and the `results` label they apply now exists.

### File formats

- A definition, plan, record, or grade whose `schema_version` is newer than this version
  reads is refused with a message saying so and asking to update (a record or grade line
  is reported and kept, like any unreadable line). Before, the message was
  `schema_version: Input should be 1`.
- An unknown field or scoring method is reported with a hint to check the spelling, or to
  update if a newer version wrote the file.
- API records leave out the values the API did not return. Before, every API record
  carried `"refusal": null`, which versions before `refusal` existed could not read.
  Tests pin the serialized keys of each file, so a field added later has to be left out
  while unset (or raise the format number). No format number changes in this release:
  every change since the first one adds optional fields, which earlier versions refuse as
  unknown rather than misread.

### Reports you can check

- Reports name the code that made them: the version and the git commit, read from the
  checkout the code runs from or from pip's record of a `git+https://…` install (a
  working copy with uncommitted changes in `src/mblab` is called that; a copy installed
  any other way says the commit is not recorded). `mblab --version` and the dashboard
  show the same. Before, every commit called itself 0.1.0.
- The reproduction commands install that commit (or the version's release tag when the
  commit is unknown) instead of whatever the default branch holds, and repeat the
  `--confidence` / `--min-n` options a report was made with.
- `mblab report --check FILE` makes the report again and compares it with `FILE` without
  writing anything; only the generation time and the lines naming the code are ignored,
  and it exits with status 1 if anything else differs. `mblab report` no longer replaces
  an existing report whose content differs unless `--force` is given (an identical one is
  left as it is), so following the reproduction steps cannot overwrite the report being
  checked.
- Official-API reports list the SHA-256 of `api-unrecorded.jsonl`, which changes their
  limitations, and the sharing instructions ask for it. The reproduction table also says
  which version made the plan.

### Task-standardized comparisons

- Differences of proportions (accuracy, the thinking-indicator rate, and the new task
  success rate comparison) are standardized over the tasks scored in both conditions,
  each task counting equally, with a stratified Newcombe interval. Before, scored
  responses were pooled, so runs missing or not completed unevenly across tasks changed
  the task mix: in simulated studies with equal per-task accuracy the pooled comparison
  reported a difference up to 23% of the time, the standardized one under 2%. With the
  same runs on every task the numbers are unchanged.
- The pairwise comparisons include the task success rate (errors and refusals count as
  failures), and the limitations list each condition's not-completed runs when they
  differ.
- The position λ for proportions is computed the same way (per-task means, resampled
  within tasks); when every task is all-or-nothing it is shown without an interval.

### Confounders and run order

- Confounders can declare `per_run: true` (never pre-filled from the previous run in
  `mblab record` or the dashboard form; the form refuses to save until they are
  answered) and `recommended` values. The bundled template marks tool use and usage-limit
  notices per run and recommends memory off, no custom instructions, no tools, no notices.
- Values outside the recommended ones are listed among the limitations with counts per
  condition, also when every run has them, and shown next to the per-message
  assessments in the report, the dashboard, and `mblab analyze`.
- A sensitivity check repeats the per-message assessments without the runs that had a
  flagged per-run value (a notice, a visible tool) and lists every verdict that changes.
- The share of run pairs done in the planned random order is measured (all pairs, not
  just neighbours), reported by `mblab validate` (a warning below 90%), stated in the
  report next to "randomized order", and listed among the limitations when below 100%.

### Scoring rules

- New scoring methods `date` (exactly one YYYY-MM-DD date, other text ignored) and
  `sequence` (each name once, in order, any separators), and `numeric` takes a list of
  numbers in order. The bundled T2, T4 and T6 use them, so correct answers in other
  wordings — "2027-02-27 (Saturday, 27 February 2027)", "Ben, Cho, Eun, Dev, and Ana",
  "1. Ben, 2. Cho, …", "It prints (37, 13)" — score correct instead of wrong, and an
  answer the rule cannot read (two dates, a missing name, a third number) is a format
  failure rather than a wrong answer. Both templates' definition hashes change; studies
  made from the 0.1.0 template keep theirs.
- Tasks can pre-register `answer_examples` (`correct`, `incorrect`, `unreadable`), checked
  whenever the definition loads; every bundled task has them.
- Distinct answers and the most common answer's share count what each rule read ("265"
  and "265 minutes" are one answer) and no longer count a format failure as an answer
  (under pandas 3 it was counted as a NaN answer).
- A hand-typed number like `1,050` (latency, thinking seconds, grading points) is refused
  as ambiguous instead of being read as 1.05; a displayed duration such as "Thought for
  1,050 seconds" keeps its text and gets no number.

### Per-message vs. default verdicts

- "Consistent with the per-message selection" (or the default) now needs the interval for
  the difference from that reference to lie inside a pre-registered equivalence margin
  (± `equivalence_fraction` × the gap between the references, 0.5 by default). Before, a
  difference that was merely not distinguishable counted as consistent: in 2,000
  simulated studies a condition halfway between the references was called consistent
  with one of them 75% of the time; now 3%.
- New verdict *between the two references* (differs from both, on opposite sides, such as
  a per-message selection applied in some runs only), and every assessment reports the
  condition's position λ (0 = default-only reference, 1 = per-message reference) with a
  bootstrap interval in the CLI, the report, and the dashboard.
- Hypothesis tallies count only assessments that place a condition, never count "no
  difference detected" as support for a no-difference prediction, and say the metrics
  are not independent.
- The confidence level, the minimum group size (at least 5), and the margin are
  pre-registered in `experiment.yaml` under `analysis:` (both bundled templates now state
  them; a definition without the section keeps its hash and gets the defaults).
  `--confidence` / `--min-n` still override them, within range, but label the analysis
  exploratory with a warning, a report banner, and a limitation.

### Bad data kept out of the analysis

- Imports refuse records that do not belong to the plan: a run that is not planned, or
  one whose experiment, condition, selections, task, or repetition differ from its plan
  entry (JSON and JSON lines were not checked before). The CSV template names the
  `experiment_id`, and a row for another experiment is refused.
- Analysis leaves out records it cannot match to the plan, including every copy of a run
  recorded more than once (before, the record's own condition was trusted and the first
  copy was used), and the limitations say how many. Reports open with a banner while
  `mblab validate` finds errors.
- Pilot studies use run ids that start with `pilot:` and the main seed + 1, so a pilot
  record or a filled-in pilot CSV is refused by the main study and the pilot does not
  rehearse the main order. A 64-character `experiment_id` keeps its `-pilot` suffix.
- `mblab plan --force` refuses to replace `plan.json` once a run is recorded: the plan
  holds the pre-registered order and snapshot that records are checked against.
- Each record stores the hash of the `experiment.yaml` in force when it was recorded
  (before, the plan's hash), validation and reports list what changed since planning and
  how many records were collected under a changed definition, and prompts are compared
  with the pre-registered prompt in the plan's snapshot.
- `official_api` studies take no hand-entered data: `mblab template` and CSV import are
  refused, and imported JSON records must carry the values the API returned. A CSV row
  that gives a time without a method is recorded as a manual stopwatch time.

### Security

- The API key can no longer appear in error output. Tracebacks never show local
  variables (Typer before 0.23 did by default, and a local can hold the key), and a
  failure to create the OpenAI client is a one-line error with the key removed.
- CSV files written by mblab (entry template, blind grading sheet, results export) put an
  apostrophe before text that a spreadsheet would run as a formula (starting with `=`,
  `+`, `-`, `@`, a tab, or a carriage return); numbers are left alone. `mblab import` and
  `mblab grade import` remove it again, so files round-trip unchanged.
- The dashboard shows text from a study (definition, records, and messages quoting them)
  literally instead of rendering it as Markdown, so it cannot add links or load remote
  images. Prompts and responses were already shown literally.
- Install hints no longer point at `pip install "model-behavior-lab[...]"`: the project
  is not on PyPI, so that would install whatever package someone published under the
  name. They now name the clone (`pip install -e ".[api]"`) or the GitHub URL, and the
  README says to list every extra in `uv sync`, which removes the extras it is not given.

### Data integrity

- Every command that writes to a study (`record`, `import`, the dashboard form,
  `grade import`, `plan`, `run-api`) takes one study-wide lock (`.mblab.lock`) and reads
  the files again inside it. A run saved by one command is never overwritten, lost, or
  sent again by another; a second writer is told to wait. Locks left by a process that no
  longer exists are cleared automatically.
- Rewriting `records.jsonl` (import with `--replace`, replacing a record) keeps lines it
  cannot read byte for byte and keeps the previous file as `records.jsonl.bak`. Before,
  such lines were silently dropped.
- Appending no longer glues a record onto a last line without a newline, and each line is
  decoded on its own, so one damaged character no longer makes a study unloadable.
- `run-api` re-reads the study under the lock and skips runs recorded meanwhile; read
  timeouts and dropped connections (possibly billed) are logged and held back instead of
  retried; a damaged `api-unrecorded.jsonl` stops sending instead of being skipped.
- The dashboard form no longer switches runs or overwrites a run recorded meanwhile;
  replacing a record needs an explicit tick. `mblab record` saves an entry it cannot store
  to `exports/unsaved-<run>.jsonl` instead of losing it.
- CSV files written by mblab are UTF-8 with a byte-order mark; non-UTF-8 CSV files get a
  clear error; a CSV `prompt_text` that differs from the planned prompt needs a
  `protocol_deviation`. Infinite or NaN numbers are rejected.

### Official-API studies and pilots

- Official-API execution method: `mblab run-api` sends the planned runs of an
  `official_api` study through the OpenAI Responses API (`reasoning.effort`) with the
  official SDK — plan order, pacing, retries for transient errors, resumable, `--dry-run`.
  The key is read from `OPENAI_API_KEY` only and never stored.
- New template `openai-reasoning-effort` (low / medium / high of one model, the same six
  verified tasks).
- Records of API studies carry `api_reported` (model id, status, echoed effort, token
  usage incl. reasoning tokens), copied as returned; rejected in UI records. Validation,
  analysis, reports, and the dashboard show these values for API studies.
- Optional extra `api` (`openai>=1.66`). UI definitions keep their hashes.
- Pilot studies: `mblab pilot` makes a separate one-repetition copy of a study
  (`pilot: true`, labelled PILOT in reports, CLI, and dashboard) to rehearse the protocol,
  and `mblab labels` lists displayed labels verbatim so `observed_label_aliases` can be
  settled before the main study is planned.

### Billed API responses

- `mblab run-api` no longer loses or re-buys billed responses: responses that cannot be
  recorded are logged in `api-unrecorded.jsonl` and held back (`--resend-unrecorded`),
  Ctrl+C waits until a received response is written, and a lock file refuses a second
  sender on the same study.
- Refusal content returned next to text is kept in `api_reported.refusal`.
- API token totals include excluded runs, and unrecorded billed responses are listed as a
  limitation.

## 0.1.0 — 2026-11-19

First MVP.

- Experiment definitions in YAML with pre-registered scoring rules, label aliases,
  hypotheses (with optional predicted patterns), and confounders; definition hash and
  snapshot stored in the plan.
- Bundled template: ChatGPT Model Selection Override Experiment (4 conditions × 6 tasks
  × 3 repetitions), with independently verified reference answers.
- Seeded, version-stable randomization (`blocked_by_repetition`, `complete`).
- Manual recording via `mblab record`, a CSV template + `mblab import`, or the dashboard
  form; validation with privacy scan.
- Automatic scoring (exact match, regex, numeric) and blind manual grading.
- Analysis with Wilson / Newcombe intervals and a seeded bootstrap; per-message vs.
  default decision table; limitations and claims ledger.
- Markdown reports, CSV/JSON exports, and a Streamlit dashboard.
- Synthetic demo studies (`mblab demo`), labelled everywhere.
