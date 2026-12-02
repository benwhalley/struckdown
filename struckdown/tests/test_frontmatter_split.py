"""T2: ``split_frontmatter`` and the YAML loader it uses."""

import logging

import pytest
import yaml

from struckdown import type_loader
from struckdown.frontmatter import Frontmatter, FrontmatterLoader, split_frontmatter
from struckdown.parsing import TemplateSyntaxError

BODY = "Tell me a joke. [[joke]]\n"


def test_basic():
    fm = split_frontmatter(f"---\nname: jokes\nassesses: quality\n---\n{BODY}")
    assert fm == Frontmatter(
        meta={"name": "jokes", "assesses": "quality"}, body=BODY, body_line_offset=4
    )


def test_crlf():
    fm = split_frontmatter("---\r\nname: jokes\r\n---\r\nTell me a joke. [[joke]]\r\n")
    assert fm.meta == {"name": "jokes"}
    assert fm.body == "Tell me a joke. [[joke]]\r\n"
    assert fm.body_line_offset == 3


def test_bom_before_the_block():
    fm = split_frontmatter(f"﻿---\nname: jokes\n---\n{BODY}")
    assert fm.meta == {"name": "jokes"}
    assert fm.body == BODY


def test_bom_without_a_block_is_kept():
    text = f"﻿{BODY}"
    assert split_frontmatter(text).body is text


def test_empty_block():
    fm = split_frontmatter(f"---\n---\n{BODY}")
    assert fm.meta == {}
    assert fm.body == BODY
    assert fm.body_line_offset == 2


def test_dots_close_the_block():
    fm = split_frontmatter(f"---\nname: jokes\n...\n{BODY}")
    assert fm.meta == {"name": "jokes"}
    assert fm.body == BODY


def test_block_at_end_of_file():
    fm = split_frontmatter("---\nname: jokes\n---")
    assert fm.meta == {"name": "jokes"}
    assert fm.body == ""
    assert fm.body_line_offset == 3


@pytest.mark.parametrize(
    "text, reason",
    [
        (f"---\nname: jokes\n{BODY}", "no closing"),
        (f"---\nname: [unclosed\n---\n{BODY}", "invalid YAML"),
        (f"---\n- a\n- b\n---\n{BODY}", "not a mapping"),
        (f"---\njust a sentence\n---\n{BODY}", "not a mapping"),
    ],
)
def test_doubtful_blocks_are_left_alone_or_raise_when_strict(text, reason, caplog):
    with caplog.at_level(logging.WARNING):
        fm = split_frontmatter(text)
    assert fm.meta == {}
    assert fm.body is text
    assert fm.body_line_offset == 0
    assert reason in caplog.text

    with pytest.raises(TemplateSyntaxError, match=reason):
        split_frontmatter(text, strict=True)


def test_invalid_yaml_reports_the_file_line():
    with pytest.raises(TemplateSyntaxError, match=r"line 3\b"):
        split_frontmatter(f"---\nname: jokes\ntags: [a, b\n---\n{BODY}", strict=True)


def test_leading_blank_line_is_not_frontmatter():
    text = f"\n---\nname: jokes\n---\n{BODY}"
    fm = split_frontmatter(text)
    assert fm.meta == {}
    assert fm.body is text


def test_opening_line_must_be_exact():
    for text in (f"--- \nname: x\n---\n{BODY}", f"----\nname: x\n----\n{BODY}"):
        assert split_frontmatter(text).body is text


def test_a_rule_later_in_the_body_is_untouched():
    body = "Intro\n\n---\n\nMore. [[x]]\n"
    fm = split_frontmatter(f"---\nname: a\n---\n{body}")
    assert fm.body == body
    assert split_frontmatter(body).body is body


def test_only_the_first_closing_line_ends_the_block():
    fm = split_frontmatter("---\nname: a\n---\nText\n---\nmore: b\n---\n")
    assert fm.meta == {"name": "a"}
    assert fm.body == "Text\n---\nmore: b\n---\n"


def test_jinja_and_slots_in_values_are_plain_text():
    fm = split_frontmatter('---\nnote: "{{ x }} and [[y]]"\ncontext:\n  a: "<system>"\n---\nHi')
    assert fm.meta == {"note": "{{ x }} and [[y]]", "context": {"a": "<system>"}}
    assert fm.body == "Hi"


def test_no_frontmatter_is_identity():
    for text in ("", "Hi [[x]]", "\r\nHi", "---", "--- [[x]]", "﻿", "a b\n---\n"):
        fm = split_frontmatter(text)
        assert fm.body is text
        assert fm.meta == {}
        assert fm.body_line_offset == 0


# --- the loader ----------------------------------------------------------------------------


def load(text: str):
    return split_frontmatter(f"---\n{text}\n---\n").meta


@pytest.mark.parametrize("word", ["off", "on", "yes", "no", "Yes", "NO", "y", "n", "On"])
def test_yaml_11_booleans_stay_strings(word):
    assert load(f"v: {word}") == {"v": word}


@pytest.mark.parametrize(
    "word, value", [("true", True), ("false", False), ("True", True), ("FALSE", False)]
)
def test_yaml_12_booleans(word, value):
    assert load(f"v: {word}") == {"v": value}


def test_dates_stay_strings():
    assert load("when: 2026-12-02\nat: 2026-12-02T10:00:00") == {
        "when": "2026-12-02",
        "at": "2026-12-02T10:00:00",
    }


def test_numbers_and_nulls():
    assert load("a: 300\nb: 1.5\nc: null\nd:\ne: ~") == {
        "a": 300,
        "b": 1.5,
        "c": None,
        "d": None,
        "e": None,
    }


def test_the_shared_resolver_table_is_untouched():
    # types/*.yaml are read with plain safe_load, which must keep YAML 1.1 behaviour
    assert yaml.safe_load("a: yes\nb: 2026-12-02") == {
        "a": True,
        "b": __import__("datetime").date(2026, 12, 2),
    }
    assert FrontmatterLoader.yaml_implicit_resolvers is not yaml.SafeLoader.yaml_implicit_resolvers
    assert type_loader.yaml.safe_load is yaml.safe_load


@pytest.mark.parametrize(
    "text",
    [
        "excludes: [a]\nexcludes: [b]",
        "context:\n  tone: formal\n  tone: casual",
        "thinking:\n  all: high\n  pick: off\n  pick: low",
    ],
)
@pytest.mark.parametrize("strict", [False, True])
def test_duplicate_keys_raise_in_both_modes(text, strict):
    with pytest.raises(TemplateSyntaxError, match="duplicate key"):
        split_frontmatter(f"---\n{text}\n---\nHi", strict=strict)


def test_duplicate_key_reports_the_file_line():
    with pytest.raises(TemplateSyntaxError, match=r"line 5\b"):
        split_frontmatter("---\nname: a\ncontext:\n  x: 1\n  x: 2\n---\nHi")


@pytest.mark.parametrize("key, known", [("exclude", "excludes"), ("thinkng", "thinking")])
def test_near_miss_keys_warn(key, known, caplog):
    with caplog.at_level(logging.WARNING):
        fm = split_frontmatter(f"---\n{key}: [a]\n---\nHi")
    assert fm.meta == {key: ["a"]}
    assert f"unknown key `{key}`: did you mean `{known}`?" in caplog.text


@pytest.mark.parametrize("key", ["assesses", "inputs", "applies_when", "title", "excludes"])
def test_host_and_known_keys_do_not_warn(key, caplog):
    with caplog.at_level(logging.WARNING):
        split_frontmatter(f"---\n{key}: [a]\n---\nHi")
    assert "did you mean" not in caplog.text
