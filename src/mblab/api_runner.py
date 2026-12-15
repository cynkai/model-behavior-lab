"""Official-API runner: send planned runs through the OpenAI Responses API.

Rules this module keeps (see docs/methodology.md §12):

* Only the official ``openai`` Python SDK and the Responses API, with
  ``reasoning.effort`` taken from the study's selection options.
* The API key is read from the ``OPENAI_API_KEY`` environment variable when the
  client is created and handed straight to the SDK. It is never printed,
  logged, or written to a study file; error messages are scrubbed of it.
* Runs are sent one at a time in plan order, at most one request start per
  ``min_interval`` seconds. A run that already has a record is skipped, and each
  record is appended as soon as its response arrives, so an interrupted run is
  resumed by running the command again.
* A request with an unknown outcome, or a response that cannot be recorded,
  is held for review before sending that run again.
"""

from __future__ import annotations

import contextlib
import os
import re
import signal
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic_core import PydanticSerializationError

from mblab import install_hint
from mblab.api_attempt import PendingAttempt, read_attempt_bytes
from mblab.records import api_response_status, build_record
from mblab.schema import ApiReported, ExperimentDefinition, PlannedRun, RunPlan, RunRecord
from mblab.study import (
    LOCK_FILE,
    UNRECORDED_FILE,
    LineError,
    Study,
    StudyError,
    append_jsonl,
    check_ledger_destinations,
    held_token_count,
    input_stamp,
    read_unrecorded_log,
    write_lock,
)

API_KEY_ENV = "OPENAI_API_KEY"
__all__ = ["LOCK_FILE", "UNRECORDED_FILE"]  # re-exported: older imports use api_runner's names
INSTALL_HINT = install_hint("api", "the official_api runner needs the OpenAI SDK")
#: Retries after a transient error (rate limit, connection problem, 5xx).
DEFAULT_MAX_RETRIES = 2
DEFAULT_RETRY_WAIT = 10.0
_KEY_PATTERN = re.compile(r"\bsk-[A-Za-z0-9_*-]{8,}")


# -- requests ----------------------------------------------------------------------


class _RecordsChanged(StudyError):
    """A different writer changed the ledger while a batch was in progress."""


def _records_stamp(path: Path) -> tuple[int, int, int, int, int] | None:
    check_ledger_destinations(path)
    try:
        return input_stamp(path)
    except OSError:
        raise StudyError(
            "Could not verify records.jsonl. Check the file before resuming."
        ) from None


def _check_log_destinations(study: Study) -> None:
    check_ledger_destinations(study.records_path)
    check_ledger_destinations(study.root / UNRECORDED_FILE)


def check_min_interval(seconds: float) -> None:
    """Keep request spacing within the platform's supported timeout range."""
    if not 0 <= seconds <= threading.TIMEOUT_MAX:
        raise StudyError(f"--min-interval must be between 0 and {threading.TIMEOUT_MAX} seconds.")


def check_api_study(study: Study) -> RunPlan:
    """Refuse to send anything unless the study is a consistent official_api study."""
    definition = study.definition
    if definition.execution_method != "official_api":
        raise StudyError(
            f"this study uses execution_method '{definition.execution_method}'; "
            "`mblab run-api` only sends official_api studies (record UI runs with `mblab record`)"
        )
    plan = study.require_collection_plan()
    study.require_observed_collection()
    if plan.definition_sha256 != definition.sha256():
        raise StudyError(
            "experiment.yaml changed after plan.json was generated, so requests would not match "
            "the plan. Revert the change, or regenerate with `mblab plan --force` if nothing has "
            "been sent yet (`mblab validate` lists what changed)."
        )
    if study.load_errors:
        where = ", ".join(sorted({f"{e.file} line {e.line}" for e in study.load_errors}))
        raise StudyError(
            f"study files have unreadable lines ({where}); fix them first (`mblab validate`) "
            "so no run is sent, and billed, twice"
        )
    _check_log_destinations(study)
    if study.unrecorded_attempts and study.unrecorded_attempts.keys() - plan.by_run_id().keys():
        raise StudyError(
            f"{UNRECORDED_FILE} contains a run_id that does not match the registered plan. "
            "Check the log and provider activity before sending again. A retry may incur "
            "another charge."
        )
    graded_without_records = {grade.run_id for grade in study.grades} - study.recorded_run_ids()
    orphaned = [run.run_id for run in plan.runs if run.run_id in graded_without_records]
    if orphaned:
        raise StudyError(
            f"Planned runs have stored grades but no original record: {', '.join(orphaned)}. "
            "Review their grades before sending new requests."
        )
    return plan


def build_request(definition: ExperimentDefinition, run: PlannedRun) -> dict[str, Any]:
    """Keyword arguments for ``client.responses.create`` — exactly what is sent."""
    assert definition.api is not None  # guaranteed for official_api definitions
    request: dict[str, Any] = {
        "model": definition.api.model,
        "input": definition.task(run.task_id).prompt,
        "reasoning": {"effort": definition.option(run.model_selection).reasoning_effort},
        # The provider keeps no copy of the response for later retrieval.
        "store": False,
    }
    if definition.api.max_output_tokens is not None:
        request["max_output_tokens"] = definition.api.max_output_tokens
    return request


def pending_runs(
    plan: RunPlan,
    recorded: set[str],
    limit: int | None = None,
    held: set[str] | frozenset[str] = frozenset(),
) -> list[PlannedRun]:
    """Runs without a record, in plan order, excluding the supplied held IDs."""
    runs = [
        r
        for r in sorted(plan.runs, key=lambda r: r.sequence)
        if r.run_id not in recorded and r.run_id not in held
    ]
    return runs if limit is None else runs[:limit]


# -- possibly billed attempts -------------------------------------------------------


def read_unrecorded(root: Path) -> list[dict[str, Any]]:
    """Entries of the unrecorded-response log. Refuses to guess past a damaged line:
    a line it could not read might be a billed run that must not be sent again."""
    entries, errors = read_unrecorded_log(root)
    if errors:
        lines = ", ".join(str(e.line) for e in errors)
        raise StudyError(
            f"{UNRECORDED_FILE} has unreadable line(s) ({lines}). It lists attempts that may "
            "have been billed, so fix it before sending anything"
        )
    return entries


def unrecorded_run_ids(root: Path, recorded: set[str]) -> set[str]:
    """Runs with a possibly billed attempt and still no record."""
    return {e["run_id"] for e in read_unrecorded(root) if e.get("run_id") not in recorded}


@dataclass(frozen=True)
class HeldRuns:
    """Planned runs that `run-api` holds back, for showing them (status, next, dashboard).

    A run is held while the unrecorded log lists an attempt for it and it has no
    record. Held IDs and unreadable log lines belong to the same loaded study
    snapshot as the records. The runner reloads the study before sending.
    """

    runs: list[PlannedRun] = field(default_factory=list)
    log_errors: list[LineError] = field(default_factory=list)

    @property
    def run_ids(self) -> frozenset[str]:
        return frozenset(r.run_id for r in self.runs)

    def describe(self) -> str:
        ids = ", ".join(r.run_id for r in self.runs)
        return (
            f"{len(self.runs)} run(s) held back after a possibly billed attempt. "
            f"{UNRECORDED_FILE} lists {ids}. `mblab run-api` skips these runs. "
            "Review with mblab api-review. --resend-run RUN_ID or --resend-unrecorded "
            "may incur another charge."
        )

    def describe_log_errors(self) -> str:
        lines = ", ".join(str(e.line) for e in self.log_errors)
        return (
            f"{UNRECORDED_FILE} has unreadable line(s) ({lines}). They may list billed runs, "
            "so `mblab run-api` sends nothing until they are fixed."
        )


def held_runs(study: Study) -> HeldRuns:
    if study.definition.execution_method != "official_api" or study.plan is None:
        return HeldRuns()
    errors = [error for error in study.load_errors if error.file == UNRECORDED_FILE]
    ids = study.unrecorded_attempts.keys() - study.recorded_run_ids()
    runs = [r for r in sorted(study.plan.runs, key=lambda r: r.sequence) if r.run_id in ids]
    return HeldRuns(runs, errors)


def next_to_send(study: Study, held: HeldRuns) -> PlannedRun | None:
    """The next run without --resend-unrecorded. Raise if the API preview would refuse."""
    plan = check_api_study(study)
    pending = pending_runs(plan, study.recorded_run_ids(), 1, held.run_ids)
    return pending[0] if pending else None


def _held_text(value: object) -> str | None:
    """Keep only text that can be written to the UTF-8 ledger."""
    if not isinstance(value, str):
        return None
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return value


def _log_unrecorded(attempt: PendingAttempt, response: Any, reason: str) -> None:
    """Keep a trace of an attempt whose outcome or record could not be confirmed.

    Only identifiers, the status, token counts, and the reason are kept; no text.
    """

    def metadata(*path: str) -> Any:
        # An SDK getter may itself be the reason the response could not be recorded.
        try:
            return _get(response, *path)
        except Exception:
            return None

    entry = {
        "run_id": attempt.run_id,
        "received_at": datetime.now().astimezone().isoformat(),
        "response_id": _held_text(metadata("id")),
        "status": _held_text(metadata("status")),
        "input_tokens": held_token_count(metadata("usage", "input_tokens")),
        "output_tokens": held_token_count(metadata("usage", "output_tokens")),
        "reason": reason.encode("utf-8", "backslashreplace").decode("utf-8"),
    }
    attempt.finish(entry)


# -- safety around sending ------------------------------------------------------------


def study_lock(root: Path) -> contextlib.AbstractContextManager[None]:
    """The study-wide write lock, taken for the whole time requests are being sent."""
    return write_lock(root, "run-api")


@contextlib.contextmanager
def defer_interrupt() -> Iterator[None]:
    """Finish the current record or hold write before delivering Ctrl+C."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    pending: list[int] = []
    previous = signal.signal(signal.SIGINT, lambda signum, frame: pending.append(signum))
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
    if pending:
        raise KeyboardInterrupt


# -- the SDK ---------------------------------------------------------------------------


def load_sdk() -> Any:
    try:
        import openai
    except ImportError:
        raise StudyError(INSTALL_HINT) from None
    return openai


def api_key_is_set() -> bool:
    return bool(os.environ.get(API_KEY_ENV, "").strip())


def make_client(sdk: Any) -> Any:
    """An SDK client with the key from the environment and SDK retries disabled.

    Retries are done here instead, so the timer covers one attempt only. If the SDK
    cannot create a client (an unreadable SSL_CERT_FILE, say), the error becomes one
    line with the key removed instead of a traceback through frames that hold the key.
    """
    key = os.environ.get(API_KEY_ENV, "").strip()
    if not key:
        raise StudyError(f"set the {API_KEY_ENV} environment variable (the key is never stored)")
    try:
        return sdk.OpenAI(api_key=key, max_retries=0)
    except Exception as exc:
        raise StudyError(
            redact(f"could not create the OpenAI client: {type(exc).__name__}: {exc}")
        ) from None


def redact(text: str) -> str:
    """Remove the API key, and anything shaped like one, from a message."""
    key = os.environ.get(API_KEY_ENV, "").strip()
    if key:
        text = text.replace(key, "[redacted]")
    return _KEY_PATTERN.sub("[redacted]", text)


#: Connection errors raised before a request was sent, so it cannot have been billed.
_NOT_SENT_ERRORS = {"ConnectError", "ConnectTimeout", "PoolTimeout"}


def _possibly_billed(exc: BaseException, sdk: Any) -> bool:
    """True for a connection error that may have happened after the request was sent.

    A read timeout or a dropped connection can come after the API accepted (and billed)
    the request, so retrying could pay twice. Only failures to connect at all are
    known to be safe to retry. Without a recognisable cause, assume it was billed.
    """
    if not isinstance(exc, sdk.APIConnectionError):
        return False
    cause = exc.__cause__
    names = {cls.__name__ for cls in type(cause).__mro__} if cause is not None else set()
    return not (names & _NOT_SENT_ERRORS)


def _is_transient(exc: BaseException, sdk: Any) -> bool:
    if getattr(exc, "code", None) == "insufficient_quota":
        return False  # a billing problem; waiting does not help
    return isinstance(exc, sdk.APIConnectionError | sdk.RateLimitError | sdk.InternalServerError)


# -- responses -------------------------------------------------------------------------


def _get(obj: Any, *path: str) -> Any:
    """Follow attributes, returning None as soon as one is missing or None."""
    for name in path:
        if obj is None:
            return None
        obj = getattr(obj, name, None)
    return obj


def _message_refusal(response: Any) -> str | None:
    """Check text blocks even when the SDK omits malformed ones from output_text."""
    parts = []
    for item in _get(response, "output") or []:
        if _get(item, "type") != "message":
            continue
        for content in _get(item, "content") or []:
            kind = _get(content, "type")
            if kind == "output_text" and not isinstance(_get(content, "text"), str):
                raise ValueError("invalid API output text block")
            if kind == "refusal":
                refusal = _get(content, "refusal")
                if not isinstance(refusal, str):
                    raise ValueError("invalid API refusal text")
                if refusal:
                    parts.append(refusal)
    return "\n".join(parts) or None


class _UnexpectedResponseStatus(ValueError):
    """The synchronous request did not return a supported terminal status."""


def response_fields(response: Any) -> dict[str, Any]:
    """Record fields from an SDK ``Response``: only what it actually contains.

    Raises ``ValueError`` for a status a synchronous request should never end in,
    instead of guessing what it means.
    """
    status = _get(response, "status")
    text = response.output_text  # the SDK returns "" when there are no text blocks
    if not isinstance(text, str):
        raise ValueError("invalid API output text")
    refusal = _message_refusal(response)
    error = _get(response, "error")
    response_status = api_response_status(status, refusal_only=bool(refusal) and not text.strip())
    if response_status is None:
        raise _UnexpectedResponseStatus("the API returned an unexpected response status")
    reported = ApiReported.model_validate(
        {
            "response_id": _get(response, "id"),
            "refusal": redact(refusal) if refusal else None,
            "model": _get(response, "model"),
            "status": status,
            "reasoning_effort": _get(response, "reasoning", "effort"),
            "service_tier": _get(response, "service_tier"),
            "incomplete_reason": _get(response, "incomplete_details", "reason"),
            "error": (
                redact(f"{_get(error, 'code') or 'error'}: {_get(error, 'message') or ''}".strip())
                if error is not None
                else None
            ),
            "input_tokens": _get(response, "usage", "input_tokens"),
            "cached_input_tokens": _get(response, "usage", "input_tokens_details", "cached_tokens"),
            "output_tokens": _get(response, "usage", "output_tokens"),
            "reasoning_tokens": _get(
                response, "usage", "output_tokens_details", "reasoning_tokens"
            ),
            "total_tokens": _get(response, "usage", "total_tokens"),
        },
        strict=True,
    )
    return {
        "response_status": response_status,
        "response_text": refusal if response_status == "refused" else text,
        "api_reported": reported,
    }


# -- the loop ----------------------------------------------------------------------------


@dataclass
class RunOutcome:
    run: PlannedRun
    record: RunRecord
    failed_attempts: int


@dataclass
class ApiRunResult:
    recorded: list[RunOutcome] = field(default_factory=list)
    #: Runs not sent because another command recorded or held them after they were chosen.
    skipped: list[PlannedRun] = field(default_factory=list)
    stopped_at: PlannedRun | None = None
    stop_reason: str | None = None


class InterruptedRequest(KeyboardInterrupt):
    """The operator interrupted an SDK request whose billing outcome is unknown."""


def _registered_selection(plan: RunPlan, runs: list[PlannedRun]) -> list[PlannedRun]:
    """Verify the whole selection before the first request and use the locked plan's rows."""
    selected_ids = {run.run_id for run in runs}
    registered = sorted(
        (run for run in plan.runs if run.run_id in selected_ids), key=lambda run: run.sequence
    )
    if runs != registered:
        raise StudyError("The selected runs must match the registered rows in plan order.")
    return registered


def send_runs(
    study: Study,
    runs: list[PlannedRun],
    *,
    client: Any,
    sdk: Any,
    min_interval: float = 1.0,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_wait: float = DEFAULT_RETRY_WAIT,
    on_record: Callable[[RunOutcome], None] | None = None,
    on_retry: Callable[[PlannedRun, str, float], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    resend_unrecorded: bool = False,
) -> ApiRunResult:
    """Send ``runs`` in order and append a record after each response.

    Stops at the first run that cannot be completed and reports why; earlier
    records are already saved.
    """
    check_min_interval(min_interval)
    client_version = f"openai-python {getattr(sdk, '__version__', 'unknown')}"
    result = ApiRunResult()
    with study_lock(study.root):
        # Read the study again inside the lock: runs recorded or held by another command
        # since `runs` was chosen must not be sent (and billed) a second time.
        records_stamp = _records_stamp(study.records_path)

        def require_same_records() -> None:
            if _records_stamp(study.records_path) != records_stamp:
                raise _RecordsChanged(
                    "records.jsonl changed during the batch. Review it before resuming."
                )

        original_log = read_attempt_bytes(study.root)
        fresh = Study.load(study.root)
        plan = check_api_study(fresh)
        definition = fresh.definition
        if plan != study.require_plan() or definition != study.definition:
            raise StudyError(
                "The study definition or plan changed after preview. Run `mblab run-api` "
                "again to review the current requests."
            )
        selected = _registered_selection(plan, runs)
        recorded = fresh.recorded_run_ids() | study.recorded_run_ids()
        held = fresh.unrecorded_attempts.keys() | study.unrecorded_attempts.keys()
        if resend_unrecorded:
            held = {run_id for run_id in held if not study.same_held_attempts(fresh, run_id)}
        last_start: float | None = None
        for run in selected:
            if run.run_id in recorded or run.run_id in held:
                result.skipped.append(run)  # never pay twice for a run that already has a response
                continue
            request = build_request(definition, run)
            failures: list[str] = []
            while True:
                if last_start is not None:
                    wait = min_interval - (clock() - last_start)
                    if wait > 0:
                        sleep(wait)
                require_same_records()
                attempt = PendingAttempt.begin(study.root, run.run_id, original_log)
                last_start = clock()
                sent_at = datetime.now().astimezone()
                started = time.perf_counter()
                try:
                    response = client.responses.create(**request)
                except KeyboardInterrupt:
                    with defer_interrupt():
                        try:
                            _log_unrecorded(
                                attempt, None, "possibly billed: interrupted during request"
                            )
                        except StudyError as exc:
                            raise InterruptedRequest(
                                f"Interrupted at run {run.run_id}. {exc}"
                            ) from None
                        raise InterruptedRequest(
                            f"Interrupted during run {run.run_id}. The request may have been billed. "
                            f"It is listed in {UNRECORDED_FILE} and will be skipped on resume. "
                            "Use --resend-unrecorded only if you intend to send another request."
                        ) from None
                except Exception as exc:
                    # Unclassified SDK failures can happen after dispatch. Keep the
                    # hold and never expose arbitrary decoder or transport details.
                    unreadable = not isinstance(exc, (sdk.APIStatusError, sdk.APIConnectionError))
                    message = (
                        "the SDK could not confirm the request outcome"
                        if unreadable
                        else redact(f"{type(exc).__name__}: {exc}")
                    )
                    if unreadable or _possibly_billed(exc, sdk):
                        with defer_interrupt():
                            _log_unrecorded(attempt, None, f"possibly billed: {message}")
                        result.stopped_at = run
                        result.stop_reason = (
                            f"{message}. The request may have reached the API and been billed, "
                            f"so the run is listed in {UNRECORDED_FILE} and held back "
                            "(--resend-unrecorded sends it again)"
                        )
                        return result
                    attempt.finish()
                    if _is_transient(exc, sdk) and len(failures) < max_retries:
                        failures.append(type(exc).__name__)
                        delay = retry_wait * 2 ** (len(failures) - 1)
                        if on_retry:
                            on_retry(run, message, delay)
                        sleep(delay)
                        continue
                    result.stopped_at, result.stop_reason = run, message
                    return result
                break
            # The response is billed from here on: finish writing it before Ctrl+C acts.
            with defer_interrupt():
                elapsed = time.perf_counter() - started
                try:
                    fields = response_fields(response)
                    notes = None
                    if failures:
                        notes = (
                            f"{len(failures)} earlier attempt(s) failed ({', '.join(failures)}) "
                            "and were retried; timestamp and latency refer to the final attempt."
                        )
                    record = build_record(
                        run,
                        definition,
                        plan,
                        client_version=client_version,
                        timestamp=sent_at,
                        latency_seconds=round(elapsed, 3),
                        latency_method="client_timer",
                        new_conversation=True,
                        notes=notes,
                        **fields,
                    )
                except Exception as exc:
                    # An SDK getter or schema error can quote arbitrary response content.
                    detail = (
                        str(exc)
                        if isinstance(exc, _UnexpectedResponseStatus)
                        else "invalid response fields"
                    )
                    reason = f"response not recorded: {detail}"
                    _log_unrecorded(attempt, response, reason)
                    result.stopped_at = run
                    result.stop_reason = (
                        f"{reason}. The attempt is listed in {UNRECORDED_FILE} and the "
                        "run is held back from resending (use --resend-unrecorded to send it again)"
                    )
                    return result
                try:
                    require_same_records()
                    append_jsonl(study.records_path, [record])
                    records_stamp = _records_stamp(study.records_path)
                except (OSError, UnicodeError, PydanticSerializationError, StudyError) as exc:
                    reason = (
                        "records.jsonl changed during the request"
                        if isinstance(exc, _RecordsChanged)
                        else f"could not confirm the write to {study.records_path.name} ({type(exc).__name__})"
                    )
                    _log_unrecorded(attempt, response, reason)
                    result.stopped_at = run
                    result.stop_reason = (
                        f"{reason}. The response is logged in {UNRECORDED_FILE}. Check both "
                        "ledgers before resending; the write may have reached the records file."
                    )
                    return result
                attempt.finish()
                recorded.add(run.run_id)
                study.records.append(record)
            outcome = RunOutcome(run, record, len(failures))
            result.recorded.append(outcome)
            if on_record:
                on_record(outcome)
    return result
