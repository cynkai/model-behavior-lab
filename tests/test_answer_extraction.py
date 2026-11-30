import pytest

from mblab.schema import Task
from mblab.scoring import extract_answer, score_automatic


@pytest.mark.parametrize("separator", ["\r", "\r\n", "\n"])
def test_last_label_wins_across_line_endings(separator: str) -> None:
    response = separator.join(["ANSWER: draft", "revision", "ANSWER:", "", "  **final**"])
    assert extract_answer(response, "answer_line") == ("final", "last of 2 'ANSWER:' lines")
    assert extract_answer(response, "full_response") == (response, "full response")


def test_markdown_only_last_line_has_no_scorable_answer() -> None:
    task = Task.model_validate(
        {
            "id": "R",
            "title": "Return a label",
            "prompt": "Give a label on the last line.",
            "scoring": {"method": "regex", "extract": "last_line", "pattern": "^A?$"},
        }
    )
    result = score_automatic(task, "reasoning\n***")
    assert result.status == "format_failure"
    assert result.extracted_answer is None
