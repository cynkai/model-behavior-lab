# Contributing to Model Behavior Lab

Thanks for helping. This project's value depends on one thing above all: **every number
it shows must come from recorded data, and every sentence must say no more than that
data supports.** Contributions are reviewed with that in mind.

Be respectful and assume good faith in issues and reviews. Disagreements about
methodology are welcome; make them concrete (what would change, and why).

## Ways to contribute

- **Bug reports** — use the *Bug report* issue template; include `mblab --version` and
  the command you ran.
- **Replications** — run the experiment and share the study directory (see below).
- **Tasks** — propose a task with an unambiguous, independently checkable answer.
- **Code and docs** — fixes, clearer wording, new scoring methods, new templates.

## Development setup

```bash
git clone https://github.com/cynkai/model-behavior-lab.git
cd model-behavior-lab
uv sync --extra dev            # or: python -m venv .venv && pip install -e ".[dev]"
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
```

`uv.lock` pins the versions CI uses. If you change dependencies in `pyproject.toml`, run
`uv lock` and commit the updated lock file.

### Layout

```text
src/mblab/
  schema.py      # pydantic models: definitions, plans, records, grades
  scoring.py     # answer extraction and scoring rules
  plan.py        # seeded run order, definition diffs
  validate.py    # study checks
  exchange.py    # CSV/JSON import and templates
  api_runner.py  # official-API runner (OpenAI Responses API)
  stats.py       # Wilson, Newcombe, bootstrap
  analysis.py    # summaries, override assessment, limitations, claims
  report.py      # Markdown report, and comparing a report with a fresh one
  provenance.py  # which code is running: version and git commit
  grading.py     # blind grading sheets
  benchmark.py   # benchmarks: fixed task, runs recorded by hand, scoring, reports
  task_ordering.py  # independent ground truth of Benchmark 01's ordering puzzle
  demo.py        # synthetic demo study
  cli.py         # the `mblab` command
  dashboard/     # Streamlit app and chart builders
  templates/     # bundled experiment definitions
tests/           # pytest suite (no network, no real accounts, no API keys; the SDK is faked)
docs/            # methodology, protocol, Korean README
benchmarks/      # observed benchmark runs and their reports (see benchmarks/README.md)
```

## Ground rules for changes

1. **No fabricated results.** Never commit observed-looking data. Demo data must come
   from `mblab demo` (random values, `data_origin: synthetic`, `demo: true`). Charts and
   tables must not render placeholder numbers when there is no data.
2. **No automation of AI clients.** Do not add code that drives, scrapes, or intercepts
   ChatGPT or any other client, or that calls unofficial APIs. Official-API support is
   welcome as a separate execution method using official SDKs and environment-variable
   credentials.
3. **Careful wording.** Generated text uses "consistent with", "not distinguishable",
   "not observable". Words such as "proves" or "confirms" make the tests fail. Do not
   describe behavioural patterns as evidence about internal routing.
4. **Verified answers.** A new or changed task needs its reference answer recomputed
   independently in a test (see `tests/test_template_answers.py`), and the answer must
   pass its own scoring rule.
5. **Tests for behaviour.** Scoring rules, statistics, and validation checks need tests
   with concrete inputs. Statistical routines should be checked against a reference
   implementation or published values.
6. **Writes go through the storage helpers.** Take `write_lock`, read the file again
   inside it, and add or replace records with `merge_records` / `append_jsonl`. Never
   rewrite a JSON-lines file from a parsed copy: lines that do not parse must survive.
7. **File formats stay readable.** A new optional field in a definition, plan, record,
   or grade is left out of the serialized form while unset (see the design rules in
   `schema.py`), so files that do not use it keep their hash and stay readable by
   earlier versions; `tests/test_schema.py` pins the serialized keys. A change that an
   earlier version would misread instead raises `SCHEMA_VERSION`.
8. **Small, focused pull requests**, with a description of what changed and how you
   checked it.

## Adding things

- **A task:** add it to a template under `src/mblab/templates/`, with `reference_answer`
  and a scoring rule; recompute the answer in a test; keep the shared instruction lines
  identical across tasks.
- **A scoring method:** add a model in `schema.py` to the `Scoring` union, implement it in
  `scoring.py` (return `format_failure` when no usable answer exists), and test edge cases.
- **A template:** a new YAML file in `src/mblab/templates/`; it must load, plan, and pass
  `check_reference_answer` for every task.
- **Benchmark runs:** append lines to the benchmark's `runs.jsonl` with the next
  repetition number and a new batch; never edit or delete an existing line. Record only
  what was observed and leave the rest null. A new report lists its batches in
  `benchmark.yaml`; earlier reports stay as they are. See
  [benchmarks/README.md](benchmarks/README.md).
- **A chart:** a pure function in `dashboard/charts.py` that returns `None` without data;
  add it to `tests/test_charts.py` so its Vega-Lite spec is compiled in both themes, and
  pair it with a table view in the app.

### Writing a dataset plugin

A dataset provider supplies registered study tasks. In your Python package's
`pyproject.toml`, advertise a zero-argument function under the versioned
[entry point group](https://packaging.python.org/en/latest/specifications/entry-points/).

```toml
[project.entry-points."mblab.datasets.v1"]
arithmetic = "my_dataset:build_pack"
```

Return the task-pack JSON as a string or UTF-8 bytes. For example, a provider can read a
pack shipped as package data, or generate the same structure from its benchmark dataset.

```python
from importlib.resources import files


def build_pack() -> bytes:
    return files("my_dataset").joinpath("arithmetic.json").read_bytes()
```

Install the package alongside `mblab`, check its registered name with `mblab tasks plugins`,
then run `mblab tasks build arithmetic --out tasks.json`. Each installed provider needs
a unique entry point name. The generated pack uses the same format as `mblab tasks export`.
Include source information in each task's `source` field when available.

## Sharing experiment results

1. `mblab validate -s <study>` — resolve errors and every `possible_personal_data`
   warning, and read the responses yourself.
2. Share the study directory: `experiment.yaml`, `plan.json`, `records.jsonl`,
   `grades.jsonl` (if any), `api-unrecorded.jsonl` (official-API studies, if any), and
   `reports/report.md`. To let recipients check the exact input bytes, save a reference
   with `mblab manifest -s <study> --out inputs.json`.
3. Open a *Result submission* issue — the *app* form for a study recorded by hand, the
   *official API* form for one sent with `mblab run-api` — with the definition hash, the
   code version from the report, the platform or model, and the dates. Do not include
   account details, API keys, or personal data.

Reviewers can check a received copy against the sender's reference with
`mblab manifest -s <study> --check inputs.json`. To reproduce the analysis, install the
code named in the report's *Reproduction* section and run the
commands listed there, ending with `mblab report -s <study> --check <report.md>`. It makes
the report again, writes nothing, and exits with status 1 unless everything except the
generation time and the code version matches the submitted report. `mblab report` without
`--check` never replaces an existing report with different content unless `--force` is
given.

## Releasing

Every pull request that changes behaviour adds its entry under `## Unreleased` in
`CHANGELOG.md`. Between releases every commit carries the last release's version number;
reports tell them apart by commit. To release:

1. Raise `version` in `pyproject.toml` and `__version__` in `src/mblab/__init__.py`
   (before 1.0, a minor version for anything that can change a report's numbers or refuse
   a file that loaded before), run `uv lock`, rename `## Unreleased` to
   `## X.Y.Z — YYYY-MM-DD`, and update the release tag in both READMEs' install notes.
   `tests/test_release.py` checks that these agree.
2. After the pull request is merged, tag the merge commit `vX.Y.Z` and publish a GitHub
   release whose notes are that version's changelog section.

## Pull request checklist

- [ ] `uv run pytest -q` passes
- [ ] `uv run ruff check .` and `uv run ruff format --check .` pass
- [ ] Docs updated (README commands match what is implemented)
- [ ] No observed data, secrets, or personal data in the diff
