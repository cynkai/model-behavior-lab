"""Data models: experiment definitions, run plans, observations, and grades.

Design rules
------------
* Every field is something the experimenter decides in advance or can observe
  directly. There are deliberately no fields for things a manual UI experiment
  cannot see (server-side model identifiers, hidden reasoning tokens, routing
  decisions). Do not add them as guesses.
* Scoring rules live in the experiment definition, so they are fixed before data
  collection and covered by the definition hash stored in the run plan.
* UI observations and official-API measurements are different execution
  methods. One experiment uses exactly one method, and records are checked
  against it, so the two kinds of data are never pooled by accident.
* Values an official API reports (model id, token usage) live in one optional
  ``api_reported`` object that is only valid for ``official_api`` records. They
  are copied as returned; a value the API did not return stays ``None``.
* Fields added to a file format later are left out of the serialized form while
  unset, so a definition that does not use them keeps its hash, and a file that does
  not use them stays readable by the versions before them (which refuse a field they
  do not know rather than ignore it). ``tests/test_schema.py`` holds the serialized
  keys of each file to catch a field that breaks this rule.
* ``schema_version`` changes only for a change an older version would misread, not
  for new optional fields. A file that states a newer ``schema_version`` than
  :data:`SCHEMA_VERSION` is refused with a message that says so.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Annotated, Any, ClassVar, Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    WrapValidator,
    field_validator,
    model_serializer,
    model_validator,
)
from pydantic_core import PydanticCustomError

from mblab import __version__
from mblab.import_json import JsonFloat
from mblab.timestamps import record_time_input, storable_time

#: The newest file format (``schema_version``) this version reads and writes.
SCHEMA_VERSION = 1

ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]*$"
Identifier = Annotated[str, Field(pattern=ID_PATTERN, max_length=64)]


def _stored_timestamp(
    value: object, handler: ValidatorFunctionWrapHandler, info: ValidationInfo
) -> datetime:
    # JSON imports have already been decoded to retain the original numeric tokens.
    external = info.mode == "json" or info.context == "json_import"
    if isinstance(value, str):
        value = record_time_input(value, require_iso=external)
    elif external:
        raise ValueError("expected an ISO 8601 timestamp with a UTC offset")
    return storable_time(handler(value))


StoredTimestamp = Annotated[AwareDatetime, WrapValidator(_stored_timestamp)]


def _stored_date(value: object, handler: ValidatorFunctionWrapHandler) -> date:
    # Unquoted YAML dates arrive as date objects. A datetime can silently lose its time.
    if type(value) is date or (
        isinstance(value, str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value)
    ):
        return handler(value)
    raise ValueError("expected a YYYY-MM-DD date")


StoredDate = Annotated[date, WrapValidator(_stored_date)]

ExecutionMethod = Literal["manual_ui", "official_api"]
DataOrigin = Literal["observed", "synthetic"]
ResponseStatus = Literal["completed", "error", "refused", "incomplete"]
LatencyMethod = Literal["manual_stopwatch", "screen_recording", "client_timer", "not_measured"]
Confidence = Literal["low", "medium", "high"]
ThinkingIndicator = Literal["shown", "not_shown", "unknown"]
Difficulty = Literal["easy", "medium", "hard"]
RandomizationStrategy = Literal["blocked_by_repetition", "complete"]
ExtractMode = Literal["answer_line", "last_line", "full_response"]
NormalizeStep = Literal[
    "strip_markdown",
    "lowercase",
    "collapse_whitespace",
    "remove_whitespace",
    "strip_edge_punctuation",
]
#: ``reasoning.effort`` values accepted by the OpenAI Responses API, as listed by
#: the official SDK's ``ReasoningEffort`` type. Not every model accepts every value;
#: the API rejects an unsupported one, and `mblab run-api` then stops.
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]

#: Latency methods that are meaningful for each execution method. A stopwatch
#: reading from a phone and a client-side API timer are different instruments.
LATENCY_METHODS_BY_EXECUTION: dict[str, set[str]] = {
    "manual_ui": {"manual_stopwatch", "screen_recording", "not_measured"},
    "official_api": {"client_timer", "not_measured"},
}

#: Confidence assumed when a latency value is given without one (documented in
#: docs/methodology.md). It only describes the instrument, not the result.
DEFAULT_LATENCY_CONFIDENCE: dict[str, str] = {
    "manual_stopwatch": "low",
    "screen_recording": "medium",
    "client_timer": "high",
}

DEFAULT_NORMALIZE: list[str] = [
    "strip_markdown",
    "collapse_whitespace",
    "lowercase",
    "strip_edge_punctuation",
]


class StrictModel(BaseModel):
    # Pydantic 2.6 otherwise warns on the registered field name model_selection.
    model_config = ConfigDict(extra="forbid", protected_namespaces=("model_validate", "model_dump"))


class VersionedModel(StrictModel):
    """A file, or one line of a file, that states its format in ``schema_version``."""

    #: Reported when a file of this kind is refused ("this record").
    file_kind: ClassVar[str] = "this file"

    @model_validator(mode="before")
    @classmethod
    def _check_schema_version(cls, data: Any) -> Any:
        if not isinstance(data, dict) or "schema_version" not in data:
            return data
        version = data["schema_version"]
        if type(version) is not int:
            raise ValueError("schema_version must be an integer")
        if version > SCHEMA_VERSION:
            raise PydanticCustomError(
                "newer_format",
                "{kind} has schema_version {version}, a newer file format than "
                "model-behavior-lab {mine} reads (up to {newest}). Update model-behavior-lab "
                "to read it",
                {
                    "kind": cls.file_kind,
                    "version": version,
                    "mine": __version__,
                    "newest": SCHEMA_VERSION,
                },
            )
        return data


def normalize_label(text: str) -> str:
    """Case- and whitespace-insensitive form used to compare UI labels."""
    return " ".join(text.split()).casefold()


def _drop_unset(data: dict[str, Any], *names: str) -> dict[str, Any]:
    """Remove official_api-only keys whose value is None (see the module docstring)."""
    for name in names:
        if data.get(name) is None:
            data.pop(name, None)
    return data


# ---------------------------------------------------------------------------
# Experiment definition
# ---------------------------------------------------------------------------


class DocumentedFact(StrictModel):
    """A statement verified in official documentation (not a hypothesis)."""

    statement: str = Field(min_length=1)
    source_url: str = Field(min_length=1)
    accessed_on: StoredDate


class Hypothesis(StrictModel):
    id: Identifier
    statement: str = Field(min_length=1)
    predictions: list[str] = Field(default_factory=list)
    predicted_pattern: Literal["per_message", "default", "no_difference"] | None = Field(
        default=None,
        description=(
            "Which behavioural pattern the hypothesis predicts for its conditions, so reports "
            "can count matching assessments. A count is a description, not a test."
        ),
    )


class SelectionOption(StrictModel):
    """A choice in the client's model / reasoning-effort picker."""

    id: Identifier
    label: str = Field(min_length=1, description="Exactly as shown in the client's picker.")
    observed_label_aliases: list[str] = Field(
        default_factory=list,
        description=(
            "Other text the client may display for a response produced with this option. "
            "Fixed in advance so label matching is not decided after seeing the data."
        ),
    )
    reasoning_effort: ReasoningEffort | None = Field(
        default=None,
        description="official_api only: the reasoning.effort value sent for this option.",
    )

    @model_serializer(mode="wrap")
    def _serialize(self, handler: Any) -> dict[str, Any]:
        return _drop_unset(handler(self), "reasoning_effort")

    def matches_label(self, observed: str) -> bool:
        wanted = {normalize_label(self.label)} | {
            normalize_label(a) for a in self.observed_label_aliases
        }
        return normalize_label(observed) in wanted


class Condition(StrictModel):
    id: Identifier
    label: str | None = None
    model_selection: Identifier = Field(description="Option id selected as the default.")
    message_override: Identifier | None = Field(
        default=None,
        description="Option id chosen for this message only (e.g. long-press on send).",
    )
    role: Literal["control", "test"] | None = None
    hypothesis_ids: list[Identifier] = Field(default_factory=list)
    notes: str | None = None

    @model_validator(mode="after")
    def _default_role(self) -> Condition:
        if self.role is None:
            self.role = "control" if self.message_override is None else "test"
        return self

    @property
    def has_override(self) -> bool:
        return self.message_override is not None

    def display(self) -> str:
        override = self.message_override or "none"
        return f"{self.id}: default={self.model_selection}, per-message={override}"


class ExactMatchScoring(StrictModel):
    method: Literal["exact_match"]
    extract: ExtractMode = "answer_line"
    answer_label: str = "ANSWER"
    accepted: list[str] = Field(min_length=1)
    normalize: list[NormalizeStep] = Field(default_factory=lambda: list(DEFAULT_NORMALIZE))


def _flag_input(value: object, handler: ValidatorFunctionWrapHandler) -> bool:
    """A decimal can round to 0 or 1 before the boolean validator sees it."""
    if isinstance(value, (float, Decimal)):
        raise ValueError("use true or false for a flag, not a decimal number")
    return handler(value)


BooleanFlag = Annotated[bool, WrapValidator(_flag_input)]


class RegexScoring(StrictModel):
    method: Literal["regex"]
    extract: ExtractMode = "answer_line"
    answer_label: str = "ANSWER"
    pattern: str = Field(min_length=1)
    ignore_case: BooleanFlag = True

    @field_validator("pattern")
    @classmethod
    def _compiles(cls, value: str) -> str:
        try:
            re.compile(value)
        except re.error as exc:  # pragma: no cover - message is what matters
            raise ValueError(f"invalid regular expression: {exc}") from exc
        return value


def scoring_number_fields(method: object) -> tuple[str, ...]:
    """Scoring inputs that must retain their decimal value when stored as floats."""
    match method:
        case "numeric":
            return "expected", "abs_tolerance"
        case "manual":
            return "max_points", "pass_threshold"
    return ()


def check_decimal_value(token: object, saved: float | int) -> None:
    """Compare the source decimal with the stored number's round-trip spelling."""
    if type(token) is int and type(saved) is int and token == saved:
        return
    if isinstance(token, bool) or not isinstance(token, (int, str, Decimal)):
        raise ValueError("expected a decimal number")
    try:
        if Decimal(token) == Decimal(str(saved)):
            return
    except InvalidOperation:
        pass
    raise ValueError("cannot represent this value without rounding")


def _exact_number(value: object, handler: ValidatorFunctionWrapHandler) -> float | int:
    number = handler(value)
    if isinstance(value, JsonFloat):
        value = value.text
    if isinstance(value, float) and isinstance(number, int):
        value = str(value)
    if not isinstance(value, float):
        check_decimal_value(value, number)
    return number


ExactFloat = Annotated[float, Field(allow_inf_nan=False), WrapValidator(_exact_number)]
ExactInt = Annotated[int, WrapValidator(_exact_number)]

# Paths in the definition snapshot whose source decimals affect registration.
REGISTRATION_NUMBERS = (
    ("repetitions",),
    ("randomization", "seed"),
    ("api", "max_output_tokens"),
    ("analysis", "min_n"),
    ("analysis", "confidence"),
    ("analysis", "equivalence_fraction"),
)


class NumericScoring(StrictModel):
    method: Literal["numeric"]
    extract: ExtractMode = "answer_line"
    answer_label: str = "ANSWER"
    expected: ExactFloat | list[ExactFloat] = Field(
        description=(
            "One number, or a list: the answer must then hold exactly these numbers in this "
            "order, e.g. [37, 13] for a pair."
        )
    )
    abs_tolerance: ExactFloat = Field(default=0.0, ge=0)

    @field_validator("expected")
    @classmethod
    def _list_has_two(cls, value: float | list[float]) -> float | list[float]:
        if isinstance(value, list) and len(value) < 2:
            raise ValueError("a list of expected numbers needs at least two; use a number")
        return value


class DateScoring(StrictModel):
    """The answer holds exactly one YYYY-MM-DD date (other text, such as a weekday, is
    ignored); it must equal ``expected``. No such date, or two different ones, is a
    format failure, not a wrong answer."""

    method: Literal["date"]
    extract: ExtractMode = "answer_line"
    answer_label: str = "ANSWER"
    expected: StoredDate


class SequenceScoring(StrictModel):
    """The answer names each item exactly once (whole words, any case, any separators
    such as commas, "and", or "1."), in the expected order. A missing or repeated item is
    a format failure; the same items in another order are a wrong answer."""

    method: Literal["sequence"]
    extract: ExtractMode = "answer_line"
    answer_label: str = "ANSWER"
    expected: list[str] = Field(min_length=2)

    @field_validator("expected")
    @classmethod
    def _distinct_words(cls, value: list[str]) -> list[str]:
        folded = [v.strip().casefold() for v in value]
        if any(not v or not re.fullmatch(r"\w+(?: \w+)*", v) for v in folded):
            raise ValueError("sequence items must be words (letters, digits, spaces)")
        if len(set(folded)) != len(folded):
            raise ValueError("sequence items must be distinct")
        return [v.strip() for v in value]


class ManualScoring(StrictModel):
    method: Literal["manual"]
    rubric: str = Field(min_length=1)
    max_points: ExactFloat = Field(gt=0)
    pass_threshold: ExactFloat = Field(gt=0, description="Points needed to count as task success.")

    @model_validator(mode="after")
    def _threshold_in_range(self) -> ManualScoring:
        if self.pass_threshold > self.max_points:
            raise ValueError("pass_threshold cannot exceed max_points")
        return self


Scoring = Annotated[
    ExactMatchScoring
    | RegexScoring
    | NumericScoring
    | DateScoring
    | SequenceScoring
    | ManualScoring,
    Field(discriminator="method"),
]


class AnswerExamples(StrictModel):
    """Answers fixed in advance with how the rule must score them.

    Checked whenever the definition loads, like the reference answer: each ``correct``
    example must score correct, each ``incorrect`` one must be read and scored wrong, and
    each ``unreadable`` one must be a format failure. They document what the rule
    accepts before any data is seen.
    """

    correct: list[str] = Field(default_factory=list)
    incorrect: list[str] = Field(default_factory=list)
    unreadable: list[str] = Field(default_factory=list)


class Task(StrictModel):
    id: Identifier
    title: str = Field(min_length=1)
    category: str | None = None
    difficulty: Difficulty | None = Field(
        default=None, description="Author-assigned before data collection; not calibrated."
    )
    prompt: str = Field(min_length=1, description="Sent verbatim, identical across runs.")
    reference_answer: str | None = None
    scoring: Scoring
    answer_examples: AnswerExamples | None = None
    source: str | None = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler: Any) -> dict[str, Any]:
        # Omitted examples stay omitted, so older definitions keep their hash.
        return _drop_unset(handler(self), "answer_examples")

    @property
    def is_automatic(self) -> bool:
        return self.scoring.method != "manual"


class Confounder(StrictModel):
    id: Identifier
    question: str = Field(min_length=1)
    allowed_values: list[str] = Field(min_length=2)
    per_run: BooleanFlag = Field(
        default=False,
        description=(
            "True for an observation that can change with every response (a tool used, a "
            "notice shown). It is never pre-filled from the previous run."
        ),
    )
    recommended: list[str] = Field(
        default_factory=list,
        description=(
            "Values that keep the comparison clean (e.g. memory disabled). Any other value "
            "is flagged in the results, even when every run has it."
        ),
    )

    @field_validator("allowed_values")
    @classmethod
    def _unique_values(cls, values: list[str]) -> list[str]:
        if len(set(values)) != len(values):
            raise ValueError("allowed_values contains duplicates")
        return values

    @model_validator(mode="after")
    def _recommended_allowed(self) -> Confounder:
        unknown = [v for v in self.recommended if v not in self.allowed_values]
        if unknown:
            raise ValueError(f"recommended values not in allowed_values: {', '.join(unknown)}")
        return self

    @model_serializer(mode="wrap")
    def _serialize(self, handler: Any) -> dict[str, Any]:
        # Unset options stay omitted, so older definitions keep their hash.
        data = handler(self)
        if not data.get("per_run"):
            data.pop("per_run", None)
        if not data.get("recommended"):
            data.pop("recommended", None)
        return data


class ApiSettings(StrictModel):
    """How an official_api study calls the provider. Pre-registered like everything else."""

    provider: Literal["openai"] = Field(description="Only the OpenAI Responses API is implemented.")
    model: str = Field(min_length=1, description="Model id sent with every request.")
    max_output_tokens: ExactInt | None = Field(
        default=None,
        ge=1,
        description="Upper bound on output tokens per request, reasoning tokens included.",
    )


class Randomization(StrictModel):
    seed: ExactInt
    strategy: RandomizationStrategy = "blocked_by_repetition"


def _duplicates(items: list[str]) -> list[str]:
    seen: set[str] = set()
    dups: list[str] = []
    for item in items:
        if item in seen and item not in dups:
            dups.append(item)
        seen.add(item)
    return dups


class AnalysisPlan(StrictModel):
    """Pre-registered analysis settings (the ``analysis:`` section of experiment.yaml).

    Fixed before data collection like the scoring rules, so a confidence level or an
    equivalence margin cannot be chosen after seeing which one gives a verdict.
    """

    confidence: ExactFloat = Field(
        default=0.95, ge=0.8, le=0.995, description="Confidence level of every interval."
    )
    min_n: ExactInt = Field(
        default=5, ge=5, description="Fewest usable observations per group for a comparison."
    )
    equivalence_fraction: ExactFloat = Field(
        default=0.5,
        gt=0,
        le=0.5,
        description=(
            "A condition counts as consistent with a reference condition only if the interval "
            "for their difference lies within this fraction of the gap between the two "
            "reference conditions (on either side)."
        ),
    )


def condition_problems(
    options: list[SelectionOption], conditions: list[Condition], hypotheses: list[Hypothesis]
) -> list[str]:
    """What is wrong with a set of selection options, conditions, and hypotheses.

    Shared by experiment and benchmark definitions: ids are unique, every condition names
    defined options and hypotheses, no two conditions use identical settings, and no two
    options share a label.
    """
    problems: list[str] = []
    for kind, ids in (
        ("selection option", [o.id for o in options]),
        ("condition", [c.id for c in conditions]),
        ("hypothesis", [h.id for h in hypotheses]),
    ):
        for dup in _duplicates(ids):
            problems.append(f"duplicate {kind} id '{dup}'")

    option_ids = {o.id for o in options}
    hypothesis_ids = {h.id for h in hypotheses}
    seen_settings: dict[tuple[str, str | None], str] = {}
    for cond in conditions:
        for field_name in ("model_selection", "message_override"):
            value = getattr(cond, field_name)
            if value is not None and value not in option_ids:
                problems.append(
                    f"condition '{cond.id}': {field_name} '{value}' is not a selection option id"
                )
        for hid in cond.hypothesis_ids:
            if hid not in hypothesis_ids:
                problems.append(f"condition '{cond.id}': unknown hypothesis id '{hid}'")
        key = (cond.model_selection, cond.message_override)
        if key in seen_settings:
            problems.append(
                f"conditions '{seen_settings[key]}' and '{cond.id}' use identical settings"
            )
        seen_settings[key] = cond.id

    labels = [normalize_label(o.label) for o in options]
    for dup in _duplicates(labels):
        problems.append(f"two selection options share the label '{dup}'")
    return problems


class ExperimentDefinition(VersionedModel):
    file_kind: ClassVar[str] = "this definition"
    schema_version: Literal[1] = 1
    experiment_id: Identifier
    experiment_version: str = Field(pattern=r"^\d+\.\d+\.\d+([.-][A-Za-z0-9.-]+)?$")
    title: str = Field(min_length=1)
    service: str = Field(min_length=1)
    platform: str = Field(min_length=1)
    execution_method: ExecutionMethod
    research_questions: list[str] = Field(min_length=1)
    hypotheses: list[Hypothesis] = Field(default_factory=list)
    documented_facts: list[DocumentedFact] = Field(default_factory=list)
    not_observable: list[str] = Field(default_factory=list)
    selection_options: list[SelectionOption] = Field(min_length=1)
    conditions: list[Condition] = Field(min_length=1)
    tasks: list[Task] = Field(min_length=1)
    repetitions: ExactInt = Field(ge=1, le=100)
    randomization: Randomization
    confounders: list[Confounder] = Field(default_factory=list)
    latency_protocol: str | None = None
    api: ApiSettings | None = Field(
        default=None, description="Required for official_api studies, not allowed otherwise."
    )
    analysis: AnalysisPlan | None = Field(
        default=None,
        description="Pre-registered analysis settings; the defaults apply when omitted.",
    )
    demo: BooleanFlag = Field(
        default=False, description="True only for synthetic demo studies created by `mblab demo`."
    )
    pilot: BooleanFlag = Field(
        default=False,
        description=(
            "True for a pilot study made by `mblab pilot`: real observations used to check the "
            "protocol and the labels the client displays, never part of the results."
        ),
    )

    @model_serializer(mode="wrap")
    def _serialize(self, handler: Any) -> dict[str, Any]:
        # An omitted `analysis` section stays omitted, so older definitions keep their hash.
        data = _drop_unset(handler(self), "api", "analysis")
        if not data.get("pilot"):
            data.pop("pilot", None)  # keeps the hash of non-pilot definitions unchanged
        return data

    def _execution_problems(self) -> list[str]:
        problems: list[str] = []
        if self.execution_method == "official_api":
            if self.api is None:
                problems.append("execution_method 'official_api' needs an `api` section")
            efforts: dict[str, str] = {}
            for opt in self.selection_options:
                if opt.reasoning_effort is None:
                    problems.append(
                        f"selection option '{opt.id}': official_api needs reasoning_effort"
                    )
                elif opt.reasoning_effort in efforts:
                    problems.append(
                        f"selection options '{efforts[opt.reasoning_effort]}' and '{opt.id}' "
                        f"send the same reasoning_effort '{opt.reasoning_effort}'"
                    )
                else:
                    efforts[opt.reasoning_effort] = opt.id
            for cond in self.conditions:
                if cond.message_override is not None:
                    problems.append(
                        f"condition '{cond.id}': message_override is a client UI setting and is "
                        "not valid for official_api"
                    )
        else:
            if self.api is not None:
                problems.append(
                    "the `api` section is only valid for execution_method 'official_api'"
                )
            for opt in self.selection_options:
                if opt.reasoning_effort is not None:
                    problems.append(
                        f"selection option '{opt.id}': reasoning_effort is only valid for "
                        "execution_method 'official_api'"
                    )
        return problems

    @model_validator(mode="after")
    def _check_references(self) -> ExperimentDefinition:
        problems: list[str] = self._execution_problems()
        for kind, ids in (
            ("task", [t.id for t in self.tasks]),
            ("confounder", [c.id for c in self.confounders]),
        ):
            for dup in _duplicates(ids):
                problems.append(f"duplicate {kind} id '{dup}'")
        problems += condition_problems(self.selection_options, self.conditions, self.hypotheses)

        if problems:
            raise ValueError("; ".join(problems))

        # Pre-registered answers must satisfy their own pre-registered rule.
        from mblab.scoring import check_reference_answer  # local import: avoids a cycle

        for task in self.tasks:
            if task.is_automatic and not task.reference_answer:
                problems.append(f"task '{task.id}': automatic scoring needs a reference_answer")
            elif task.is_automatic:
                error = check_reference_answer(task)
                if error:
                    problems.append(f"task '{task.id}': {error}")
            elif task.answer_examples is not None:
                problems.append(f"task '{task.id}': answer_examples need automatic scoring")
        if problems:
            raise ValueError("; ".join(problems))
        return self

    # -- lookups -----------------------------------------------------------
    def option(self, option_id: str) -> SelectionOption:
        for opt in self.selection_options:
            if opt.id == option_id:
                return opt
        raise KeyError(option_id)

    def condition(self, condition_id: str) -> Condition:
        for cond in self.conditions:
            if cond.id == condition_id:
                return cond
        raise KeyError(condition_id)

    def task(self, task_id: str) -> Task:
        for task in self.tasks:
            if task.id == task_id:
                return task
        raise KeyError(task_id)

    def option_label(self, option_id: str | None) -> str:
        if option_id is None:
            return "—"
        try:
            return self.option(option_id).label
        except KeyError:
            return option_id

    @property
    def planned_run_count(self) -> int:
        return len(self.conditions) * len(self.tasks) * self.repetitions

    def canonical_json(self) -> str:
        return json.dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )

    def sha256(self) -> str:
        """Hash of the parsed definition (YAML comments and formatting do not count)."""
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Run plan
# ---------------------------------------------------------------------------


class PlannedRun(StrictModel):
    run_id: str
    sequence: ExactInt = Field(ge=1)
    block: ExactInt = Field(ge=1)
    experiment_id: str
    experiment_version: str
    platform: str
    execution_method: ExecutionMethod
    condition_id: str
    model_selection: str
    message_override: str | None
    task_id: str
    repetition: ExactInt = Field(ge=1)


class RunPlan(VersionedModel):
    file_kind: ClassVar[str] = "this plan"
    schema_version: Literal[1] = 1
    experiment_id: str
    experiment_version: str
    definition_sha256: str
    definition_snapshot: dict[str, Any]
    seed: ExactInt
    strategy: RandomizationStrategy
    generated_at: StoredTimestamp
    tool_version: str
    runs: list[PlannedRun]

    def sha256(self) -> str:
        """Hash the full parsed plan, independent of JSON formatting and key order."""
        canonical = json.dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def by_run_id(self) -> dict[str, PlannedRun]:
        return {run.run_id: run for run in self.runs}


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------


TokenCount = Annotated[int, Field(strict=True, ge=0)]


class ApiReported(StrictModel):
    """Values the official API returned for one request, copied as returned.

    ``None`` means the API did not return the value. Nothing here is derived:
    for example ``total_tokens`` is not computed from the other counts.
    """

    response_id: str | None = None
    refusal: str | None = Field(
        default=None, description="Refusal content returned alongside (or instead of) text."
    )
    model: str | None = Field(default=None, description="Model id in the API response.")
    status: str | None = Field(default=None, description="Response status as returned.")
    reasoning_effort: str | None = Field(
        default=None, description="reasoning.effort echoed in the API response."
    )
    service_tier: str | None = None
    incomplete_reason: str | None = None
    error: str | None = Field(
        default=None, description="Error code and message of a failed response."
    )
    input_tokens: TokenCount | None = None
    cached_input_tokens: TokenCount | None = None
    output_tokens: TokenCount | None = None
    reasoning_tokens: TokenCount | None = None
    total_tokens: TokenCount | None = None

    @property
    def has_values(self) -> bool:
        """Count measured zeroes and nonblank text without changing the raw response."""
        for name in type(self).model_fields:
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or value.strip()):
                return True
        return False

    @property
    def usage_problem(self) -> Literal["inconsistent_usage", "invalid_cached_tokens"] | None:
        """Check relationships between reported counts without filling in missing values."""
        inputs, outputs = self.input_tokens, self.output_tokens
        cached, reasoning = self.cached_input_tokens, self.reasoning_tokens
        total = self.total_tokens
        if outputs is not None and reasoning is not None and reasoning > outputs:
            return "inconsistent_usage"
        if total is not None:
            if inputs is not None and outputs is not None and inputs + outputs != total:
                return "inconsistent_usage"
            # Each subtotal is a lower bound when its corresponding full count is absent.
            min_inputs = inputs if inputs is not None else (cached or 0)
            min_outputs = outputs if outputs is not None else (reasoning or 0)
            if min_inputs + min_outputs > total:
                return "inconsistent_usage"
        if inputs is not None and cached is not None and cached > inputs:
            return "invalid_cached_tokens"
        return None

    @model_serializer(mode="wrap")
    def _serialize(self, handler: Any) -> dict[str, Any]:
        # Only what the API returned is written, so a value added later (`refusal`) does
        # not make versions before it refuse every API record.
        return {k: v for k, v in handler(self).items() if v is not None}


#: Fields that describe what a client UI displayed; an API record has none of them.
CLIENT_DISPLAY_FIELDS = (
    "observed_model_label",
    "observed_label_location",
    "thinking_text",
    "thinking_seconds",
)


class RunRecord(VersionedModel):
    """One observed run. Only what the experimenter saw or measured, or the API returned."""

    file_kind: ClassVar[str] = "this record"
    schema_version: Literal[1] = 1

    # Identity and condition — copied from the plan and checked against it.
    run_id: str = Field(min_length=1)
    experiment_id: str
    experiment_version: str
    definition_sha256: str | None = None
    platform: str
    client_version: str = Field(min_length=1, description="App/client version, or 'unknown'.")
    condition_id: str
    model_selection: str
    message_override: str | None = None
    task_id: str
    repetition: ExactInt = Field(ge=1)
    execution_method: ExecutionMethod
    timestamp: StoredTimestamp = Field(description="When the prompt was sent, with a UTC offset.")
    data_origin: DataOrigin = "observed"

    # What was sent and what came back.
    prompt_text: str
    response_status: ResponseStatus
    response_text: str = ""

    # Information the client displayed, copied verbatim.
    observed_model_label: str | None = None
    observed_label_location: str | None = None
    thinking_indicator: ThinkingIndicator = "unknown"
    thinking_text: str | None = None
    thinking_seconds: ExactFloat | None = Field(default=None, ge=0)

    # Timing, with the instrument that produced it.
    latency_seconds: ExactFloat | None = Field(default=None, ge=0)
    latency_method: LatencyMethod = "not_measured"
    latency_confidence: Confidence | None = None

    # Protocol bookkeeping.
    new_conversation: BooleanFlag = True
    confounders: dict[str, str] = Field(default_factory=dict)
    protocol_deviation: str | None = None
    notes: str | None = None
    recorded_by: str | None = None
    recorded_at: StoredTimestamp | None = None

    # Reported by the official API (official_api records only).
    api_reported: ApiReported | None = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler: Any) -> dict[str, Any]:
        return _drop_unset(handler(self), "api_reported")

    @field_validator(
        "observed_model_label",
        "observed_label_location",
        "thinking_text",
        "protocol_deviation",
        "notes",
        "recorded_by",
        "message_override",
        mode="before",
    )
    @classmethod
    def _blank_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def _consistency(self) -> RunRecord:
        if self.definition_sha256 is not None and not self.definition_sha256.strip():
            if self.execution_method == "official_api":
                raise ValueError("definition_sha256 is blank. Check the original API record")
            self.definition_sha256 = None
        if self.latency_method == "not_measured":
            if self.latency_seconds is not None:
                raise ValueError("latency_seconds is set but latency_method is 'not_measured'")
            if self.latency_confidence is not None:
                raise ValueError("latency_confidence is set but latency was not measured")
        else:
            if self.latency_seconds is None:
                raise ValueError(
                    f"latency_method is '{self.latency_method}' but no latency_seconds"
                )
            if self.latency_confidence is None:
                self.latency_confidence = DEFAULT_LATENCY_CONFIDENCE[self.latency_method]  # type: ignore[assignment]
        allowed = LATENCY_METHODS_BY_EXECUTION[self.execution_method]
        if self.latency_method not in allowed:
            raise ValueError(
                f"latency_method '{self.latency_method}' is not valid for "
                f"execution_method '{self.execution_method}' (allowed: {sorted(allowed)})"
            )
        if self.execution_method == "official_api":
            shown = [f for f in CLIENT_DISPLAY_FIELDS if getattr(self, f) is not None]
            if self.thinking_indicator != "unknown":
                shown.append("thinking_indicator")
            if shown:
                raise ValueError(
                    f"{', '.join(shown)}: client-display fields are not valid for "
                    "execution_method 'official_api'"
                )
        elif self.api_reported is not None:
            raise ValueError("api_reported is only valid for execution_method 'official_api'")
        if self.thinking_indicator != "shown" and (
            self.thinking_text is not None or self.thinking_seconds is not None
        ):
            raise ValueError("thinking_text/thinking_seconds need thinking_indicator='shown'")
        # An empty "completed" response is a typing mistake in a manual record, but a
        # returned value in an API record (it is then scored as a format failure).
        if (
            self.response_status == "completed"
            and not self.response_text.strip()
            and self.api_reported is None
        ):
            raise ValueError("response_status is 'completed' but response_text is empty")
        return self

    @property
    def excluded(self) -> bool:
        """Records with a protocol deviation are excluded from the primary analysis."""
        return self.protocol_deviation is not None


class ManualGrade(VersionedModel):
    file_kind: ClassVar[str] = "this grade"
    schema_version: Literal[1] = 1
    run_id: str = Field(min_length=1)
    points: ExactFloat = Field(ge=0)
    max_points: ExactFloat = Field(gt=0)
    grader_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    blind: BooleanFlag
    graded_at: StoredTimestamp
    notes: str | None = None
    material_sha256: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")] | None = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler: Any) -> dict[str, Any]:
        return _drop_unset(handler(self), "material_sha256")

    @model_validator(mode="after")
    def _points_in_range(self) -> ManualGrade:
        if self.points > self.max_points:
            raise ValueError("points cannot exceed max_points")
        return self
