"""Line numbers count lines of the file, frontmatter included."""

import pytest
from lark.exceptions import UnexpectedInput

from struckdown.parsing import TemplateSyntaxError, format_parse_error, get_slot_names, parse_syntax

BLOCK = "---\nname: lines\nassesses: quality\n---\n"  # four lines


def line_numbers(text: str) -> dict:
    return {key: part.line_number for seg in parse_syntax(text) for key, part in seg.items()}


def test_slot_lines_match_the_file():
    body = "First [[a]]\n\nSecond [[b]]\n"
    assert line_numbers(body) == {"a": 1, "b": 3}
    assert line_numbers(BLOCK + body) == {"a": 5, "b": 7}


def test_a_blank_line_after_the_block_is_counted():
    assert line_numbers(BLOCK + "\n\nFirst [[a]]\n") == {"a": 7}


def test_slot_names_ignore_the_block():
    assert get_slot_names(BLOCK + "Hi [[a]]") == {"a"}
    assert get_slot_names('---\nnote: "[[not_a_slot]]"\n---\nHi [[a]]') == {"a"}


def test_lark_errors_report_the_file_line():
    with pytest.raises(UnexpectedInput) as plain:
        parse_syntax("Hi\n[[a|b=]]\n")
    with pytest.raises(UnexpectedInput) as framed:
        parse_syntax(BLOCK + "Hi\n[[a|b=]]\n")
    assert framed.value.line == plain.value.line + 4
    assert f"line {plain.value.line + 4}," in str(framed.value)


def test_unknown_type_errors_report_the_file_line():
    with pytest.raises(ValueError, match="at line 6"):
        parse_syntax(BLOCK + "Hi\n[[nosuchtype:x]]\n")


def test_jinja_errors_report_the_file_line():
    with pytest.raises(TemplateSyntaxError, match=r"line 6\)"):
        parse_syntax(BLOCK + "Hi\n{% if %}\n[[a]]")


def test_format_parse_error_shows_file_lines_for_a_body_error():
    body = "Hi\n[[a|b=]]\n"
    message = format_parse_error("Unexpected token at line 2, column 6", body, line_offset=4)
    assert "Line 6: [[a|b=]]" in message
    assert format_parse_error("Unexpected token at line 2, column 6", body).count("Line 2:") == 1
