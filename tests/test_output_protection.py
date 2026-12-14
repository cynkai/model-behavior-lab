"""Generated CLI artifacts cannot replace the current study's evidence."""

from __future__ import annotations

import bz2
import csv
import gzip
import io
import json
import lzma
import os
import tarfile
import zipfile
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mblab.cli import app
from mblab.exchange import write_template_csv
from mblab.study import Study, StudyError

from .conftest import make_record, write_records

RESERVED = (
    "experiment.yaml",
    "plan.json",
    "records.jsonl",
    "grades.jsonl",
    "api-unrecorded.jsonl",
    ".mblab.lock",
    "records.jsonl.bak",
)
COMMANDS = (
    ("analyze", "--json"),
    ("export", "--format", "csv", "--out"),
    ("export", "--format", "json", "--out"),
    ("template", "--force", "--out"),
    ("report", "--force", "--out"),
)


def invoke(command: tuple[str, ...], study: Path, target: Path):
    return CliRunner().invoke(
        app,
        [*command, str(target), "-s", str(study)],
        env={"COLUMNS": "200", "NO_COLOR": "1"},
    )


@pytest.mark.parametrize("command", COMMANDS)
@pytest.mark.parametrize("name", RESERVED)
def test_cli_refuses_existing_evidence_output(study_dir, definition, plan, command, name):
    # Given a populated study, including bytes that must not be normalized.
    write_records(study_dir, [make_record(definition, plan, "A:T1:r1")])
    for reserved in RESERVED:
        path = study_dir / reserved
        if not path.exists():
            path.write_bytes(b"\r\n")
    before = {p: p.read_bytes() for p in study_dir.iterdir() if p.is_file()}
    # When a generated artifact is directed at an authoritative input.
    result = invoke(command, study_dir, study_dir / name)
    # Then it fails without changing any evidence bytes.
    assert result.exit_code == 2, result.output
    assert {p: p.read_bytes() for p in before} == before


@pytest.mark.parametrize("command", COMMANDS)
@pytest.mark.parametrize("name", RESERVED[2:])
def test_cli_reserves_absent_evidence_paths(study_dir, command, name):
    # Given an input that has not been written yet.
    target = study_dir / name
    assert not target.exists()
    # When the output would occupy that reserved name.
    result = invoke(command, study_dir, target)
    # Then no placeholder evidence is created.
    assert result.exit_code == 2, result.output
    assert not target.exists()


@pytest.mark.parametrize(
    "command",
    [("report", "--out"), ("manifest", "--out"), ("grade", "export", "--out-dir")],
)
def test_output_cannot_create_an_input_directory_before_dot_dot(manual_study, command):
    missing = manual_study / "grades.jsonl"
    target = missing / "nested" / ".." / ".." / "artifact"
    result = invoke(command, manual_study, target)
    assert result.exit_code == 2 and "grades.jsonl" in result.output
    assert not missing.exists() and not (manual_study / "artifact").exists()
    assert Study.load(manual_study).grades == []


def test_safe_relative_output_remains_available(study_dir):
    reports = study_dir / "reports"
    reports.mkdir()
    target = reports / ".." / "inputs.json"
    result = invoke(("manifest", "--out"), study_dir, target)
    assert result.exit_code == 0, result.output
    assert (study_dir / "inputs.json").is_file()


@pytest.mark.parametrize("command", COMMANDS)
@pytest.mark.parametrize("alias", ["symlink", "hardlink", "directory", "relative"])
def test_cli_refuses_evidence_aliases(study_dir, tmp_path, monkeypatch, command, alias):
    # Given familiar filesystem aliases of the plan.
    target = tmp_path / "output"
    source = study_dir / "plan.json"
    match alias:
        case "symlink":
            target.symlink_to(source)
        case "hardlink":
            os.link(source, target)
        case "directory":
            target.symlink_to(study_dir, target_is_directory=True)
            target /= "plan.json"
        case "relative":
            monkeypatch.chdir(tmp_path)
            target = Path("study") / ".." / "study" / "plan.json"
    before = source.read_bytes()
    # When that alias is selected for output.
    result = invoke(command, study_dir, target)
    # Then both the evidence and alias remain intact.
    assert result.exit_code == 2, result.output
    assert source.read_bytes() == target.read_bytes() == before


@pytest.mark.parametrize("command", COMMANDS)
def test_cli_refuses_dangling_evidence_alias(study_dir, tmp_path, command):
    # Given a symlink to a future records file.
    target = tmp_path / "output"
    source = study_dir / "records.jsonl"
    target.symlink_to(source)
    # When output uses the link.
    result = invoke(command, study_dir, target)
    # Then the reserved file remains absent and the link remains a link.
    assert result.exit_code == 2, result.output
    assert target.is_symlink() and not source.exists()


def test_template_writer_protects_inputs_without_the_cli(study_dir):
    # Given the reusable writer and an existing plan.
    study = Study.load(study_dir)
    target = study_dir / "plan.json"
    before = target.read_bytes()
    # When a caller directly requests an invalid output destination.
    with pytest.raises(StudyError):
        write_template_csv(study, target)
    # Then the plan is preserved.
    assert target.read_bytes() == before


@pytest.mark.parametrize("command", COMMANDS)
@pytest.mark.parametrize("location", ["inside", "outside", "reserved_name_elsewhere"])
def test_cli_supports_ordinary_output_destinations(
    study_dir, definition, plan, tmp_path, monkeypatch, command, location
):
    # Given an observed run with non-ASCII and multiline text.
    record = make_record(definition, plan, "A:T1:r1", response_text="풀이\r\nANSWER: 265")
    write_records(study_dir, [record])
    before = (study_dir / "records.jsonl").read_bytes()
    monkeypatch.chdir(tmp_path)
    target = {
        "inside": Path("study") / "custom" / "output",
        "outside": Path("generated") / "output",
        "reserved_name_elsewhere": Path("generated") / "records.jsonl",
    }[location]
    # When generating to a relative user-selected path.
    result = invoke(command, study_dir, target)
    # Then the artifact is usable and the source is unchanged.
    assert result.exit_code == 0, result.output
    data = target.read_bytes()
    assert data
    assert (study_dir / "records.jsonl").read_bytes() == before
    if command[0] == "template" or "csv" in command:
        assert data.startswith(b"\xef\xbb\xbf")
        rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))
        assert len(rows) == (72 if command[0] == "template" else 1)
        if command[0] == "export":
            assert rows[0]["response_text"] == record.response_text
        else:
            assert b"\r\n" in data
    elif command[0] == "analyze" or "json" in command:
        assert json.loads(data)
        assert data.endswith(b"\n")


@pytest.mark.parametrize("command", COMMANDS)
def test_cli_atomic_output_failure_preserves_existing_artifact(
    study_dir, tmp_path, monkeypatch, command
):
    # Given an existing generated artifact and an unavailable rename operation.
    target = tmp_path / "artifact"
    before = b"previous artifact\r\n"
    target.write_bytes(before)

    def fail_replace(source, destination):
        raise OSError("simulated rename failure")

    monkeypatch.setattr("mblab.study.os.replace", fail_replace)
    # When saving a generated artifact fails at the filesystem boundary.
    result = invoke(command, study_dir, target)
    # Then the previous artifact survives without abandoned temporary files.
    assert result.exit_code != 0
    assert target.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["artifact", "study"]


@pytest.mark.parametrize("command", COMMANDS[:-1])
def test_cli_overwrites_ordinary_symlink_destination(study_dir, tmp_path, command):
    # Given a link to an ordinary output file, outside the study directory.
    destination = tmp_path / "generated"
    destination.write_bytes(b"previous output")
    target = tmp_path / "output-link"
    target.symlink_to(destination)
    # When the user selects that output link.
    result = invoke(command, study_dir, target)
    # Then the generated artifact is saved at its destination and the link is kept.
    assert result.exit_code == 0, result.output
    assert target.is_symlink()
    assert destination.read_bytes() != b"previous output"
    assert target.read_bytes() == destination.read_bytes()


def test_report_replaces_output_symlink_without_changing_its_target(study_dir, tmp_path):
    # Given the report command's existing replace-the-link behavior.
    destination = tmp_path / "generated"
    destination.write_bytes(b"previous output")
    target = tmp_path / "report-link"
    target.symlink_to(destination)
    # When forcing report output to the link.
    result = invoke(COMMANDS[-1], study_dir, target)
    # Then only the chosen output path is replaced.
    assert result.exit_code == 0, result.output
    assert not target.is_symlink()
    assert target.read_bytes() != b"previous output"
    assert destination.read_bytes() == b"previous output"


def test_report_without_force_refuses_reserved_output(study_dir):
    # Given an absent reserved grades log.
    target = study_dir / "grades.jsonl"
    # When report output uses it without --force.
    result = invoke(("report", "--out"), study_dir, target)
    # Then the report cannot create a false grades log.
    assert result.exit_code == 2, result.output
    assert not target.exists()


@pytest.mark.parametrize("command", COMMANDS)
def test_cli_refuses_relocated_input_target(study_dir, tmp_path, command):
    # Given a plan stored elsewhere and linked into this study.
    source = study_dir / "plan.json"
    destination = tmp_path / "saved-plan"
    source.rename(destination)
    source.symlink_to(destination)
    before = destination.read_bytes()
    # When output selects the plan's actual location.
    result = invoke(command, study_dir, destination)
    # Then the authoritative bytes remain unchanged.
    assert result.exit_code == 2, result.output
    assert destination.read_bytes() == before


@pytest.mark.parametrize("command", [COMMANDS[0], COMMANDS[1], COMMANDS[2], COMMANDS[4]])
def test_cli_reserves_absent_plan_output(study_dir, command):
    # Given a valid definition that has not been planned.
    target = study_dir / "plan.json"
    target.unlink()
    # When a command that can run without a plan selects its reserved path.
    result = invoke(command, study_dir, target)
    # Then generated output is not mistaken for a plan.
    assert result.exit_code == 2, result.output
    assert not target.exists()


@pytest.mark.parametrize("command", COMMANDS)
def test_cli_reserves_absent_case_alias_on_case_insensitive_filesystem(study_dir, command):
    # Given the filesystem's own case behavior and an absent records path.
    definition = study_dir / "experiment.yaml"
    alias = study_dir / "EXPERIMENT.YAML"
    insensitive = alias.exists() and alias.samefile(definition)
    target = study_dir / "RECORDS.JSONL"
    # When an output uses a case variant of the reserved path.
    result = invoke(command, study_dir, target)
    # Then aliases are refused; genuinely distinct names remain supported.
    assert result.exit_code == (2 if insensitive else 0), result.output
    assert not (study_dir / "records.jsonl").exists()
    assert target.exists() != insensitive


@pytest.mark.parametrize("command", COMMANDS)
@pytest.mark.parametrize("name", RESERVED[2:])
def test_cli_refuses_creating_directory_at_reserved_input(study_dir, command, name):
    # Given an absent authoritative input filename.
    reserved = study_dir / name
    # When output would turn that filename into a directory.
    result = invoke(command, study_dir, reserved / "result.csv")
    # Then future study reads cannot be broken by a new directory there.
    assert result.exit_code == 2, result.output
    assert not reserved.exists()


@pytest.mark.parametrize("command", COMMANDS)
def test_cli_refuses_case_alias_parent_on_case_insensitive_filesystem(study_dir, command):
    # Given an absent records file and the filesystem's own case behavior.
    alias = study_dir / "EXPERIMENT.YAML"
    insensitive = alias.exists() and alias.samefile(study_dir / "experiment.yaml")
    target = study_dir / "RECORDS.JSONL" / "output"
    # When that case variant would become an output directory.
    result = invoke(command, study_dir, target)
    # Then only genuine aliases are refused.
    assert result.exit_code == (2 if insensitive else 0), result.output
    assert not (study_dir / "records.jsonl").exists()


@pytest.mark.parametrize("suffix", ["gz", "bz2", "xz", "zip", "tar", "tar.gz"])
def test_csv_export_preserves_compression_and_archive_names(
    study_dir, definition, plan, tmp_path, suffix
):
    # Given ordinary CSV output containing non-ASCII and embedded CRLF text.
    write_records(
        study_dir,
        [make_record(definition, plan, "A:T1:r1", response_text="풀이\r\nANSWER: 265")],
    )
    plain = tmp_path / "plain.csv"
    assert invoke(COMMANDS[1], study_dir, plain).exit_code == 0
    target = tmp_path / f"results.csv.{suffix}"
    # When a normal compressed CSV destination is requested.
    result = invoke(COMMANDS[1], study_dir, target)
    # Then decompressed bytes, including BOM and newlines, match ordinary CSV.
    assert result.exit_code == 0, result.output
    match suffix:
        case "gz":
            data = gzip.decompress(target.read_bytes())
        case "bz2":
            data = bz2.decompress(target.read_bytes())
        case "xz":
            data = lzma.decompress(target.read_bytes())
        case "zip":
            with zipfile.ZipFile(target) as archive:
                assert archive.namelist() == ["results.csv"]
                data = archive.read("results.csv")
        case "tar" | "tar.gz":
            with tarfile.open(target) as archive:
                member_name = "results.csv" if suffix == "tar" else "results.csv.tar.gz"
                assert archive.getnames() == [member_name]
                with archive.extractfile(member_name) as member:
                    data = member.read()
    assert data == plain.read_bytes()
    assert data.startswith(b"\xef\xbb\xbf")


@pytest.mark.skipif(os.name != "posix", reason="POSIX file permissions")
@pytest.mark.parametrize("command", COMMANDS)
@pytest.mark.parametrize("mode", [0o600, 0o640, 0o4600])
def test_cli_output_keeps_private_permissions_without_special_bits(
    study_dir, tmp_path, command, mode
):
    # Given a user-selected artifact with controlled existing permissions.
    target = tmp_path / "private-output"
    target.write_bytes(b"previous output")
    target.chmod(mode)
    # When the artifact is regenerated.
    result = invoke(command, study_dir, target)
    # Then ordinary outputs retain access bits, reports retain their private mode,
    # and no newly generated artifact inherits setuid or other special bits.
    assert result.exit_code == 0, result.output
    expected = 0o600 if command[0] == "report" else mode & 0o777
    assert target.stat().st_mode & 0o7777 == expected


@pytest.mark.parametrize("command", COMMANDS)
def test_cli_refuses_existing_input_as_output_parent(study_dir, command):
    # Given an existing authoritative plan file.
    source = study_dir / "plan.json"
    before = source.read_bytes()
    # When a destination mistakenly treats it as a directory.
    result = invoke(command, study_dir, source / "output")
    # Then the user receives an ordinary refusal, preserving the plan.
    assert result.exit_code == 2, result.output
    assert source.read_bytes() == before
