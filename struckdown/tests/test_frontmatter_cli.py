"""T8: the ``sd`` command line and frontmatter."""

import json
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

import struckdown as sd
from struckdown.parsing import parse_syntax
from struckdown.sd_cli import _resolve_template_includes, app
from struckdown.tests import frontmatter_corpus as corpus
from struckdown.visualize import analyze_sections

ENV = {"LLM_API_KEY": "test", "LLM_API_BASE": "", "STRUCKDOWN_CACHE": "0"}
BODY = "Name a colour. [[colour]]\n\nWhy that one? [[why]]\n"
GOOD = """---
name: colours
assesses: taste
retruns: [why]
excludes: [colour]
thinking:
  pick: low
temperature: 0.3
context:
  tone: formal
  spare: 1
---
<system>Answer in a {{tone}} tone.</system>

About {{topic}}: pick one. [[pick:colour|red,blue]]

Why that one? [[why|temperature=0.9]]
"""


def invoke(*args: str, record: list | None = None):
    with corpus.recording([] if record is None else record), corpus.no_network():
        return CliRunner().invoke(app, list(args), env=ENV, catch_exceptions=False)


def write(tmp_path: Path, text: str, name: str = "t.sd") -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


# --- sd check --------------------------------------------------------------------------------


def test_check_prints_keys_options_context_and_inputs(tmp_path):
    sink: list = []
    result = invoke("check", str(write(tmp_path, GOOD)), record=sink)
    out = result.output
    assert result.exit_code == 0, out
    assert sink == [], "sd check called a model"
    assert "read by struckdown: excludes, thinking, temperature, context" in out
    assert "passed through:     name, assesses, retruns" in out
    assert "line 4: `retruns` isn't a key struckdown reads: did you mean `returns`?" in out
    assert "line 15  colour  [pick]  thinking=low, temperature=0.3  (not an output)" in out
    assert "line 17  why  [respond]  temperature=0.9" in out
    assert f"tone = 'formal'  (from {tmp_path / 't.sd'})" in out
    assert "Required inputs: topic" in out
    assert "context default `spare` isn't used by the template" in out
    assert out.count("retruns") == 2  # the warning once, not once per read of the block


def test_check_shows_included_context_defaults_with_their_source():
    result = invoke("check", str(corpus.FIXTURES / "fm_main.sd"))
    assert result.exit_code == 0, result.output
    assert "course = 'PSYC999'  (from " in result.output
    assert "fm_partial.sd)" in result.output
    assert "Required inputs: essay" in result.output
    assert "No frontmatter" in result.output
    assert "line 3  grade" in result.output


def test_check_marks_a_slot_from_an_include(tmp_path):
    partial = (corpus.FIXTURES / "fm_slot_partial.sd").read_text()
    write(tmp_path, partial, "fm_slot_partial.sd")
    path = write(tmp_path, '<include src="fm_slot_partial.sd"/>\n\nAnd? [[more]]')
    result = invoke("check", str(path))
    assert result.exit_code == 0, result.output
    assert "included  verdict" in result.output
    assert "line 3  more" in result.output


def test_check_without_frontmatter(tmp_path):
    result = invoke("check", str(write(tmp_path, "Hi {{name}} [[reply]]")))
    assert result.exit_code == 0, result.output
    assert "No frontmatter" in result.output
    assert "line 1  reply  [respond]  temperature=0.7" in result.output  # the type's own
    assert "Required inputs: name" in result.output


@pytest.mark.parametrize(
    "text, message",
    [
        ("---\nname: [a\nother: b\n---\nHi [[x]]", "invalid YAML"),
        ("---\nname: a\nHi [[x]]\n", "no closing '---' line"),
        ("---\nname: a\nnote: b\nname: c\n---\nHi [[x]]", "duplicate key 'name' (line 4)"),
        (
            "---\nname: a\nreturns: [nope]\n---\nHi [[x]]",
            "line 3: Frontmatter: `returns` names nope",
        ),
        ('---\nname: a\n\nthinking: "on"\n---\nHi [[x]]', "line 4: Frontmatter: `thinking`"),
        ("---\ncontext:\n  x: 1\n---\nHi [[x]]", "line 2: Frontmatter: `context` sets `x`"),
        ("---\nname: a\n---\nHi\n[[a|b=]]\n", "at line 5, column"),
        ("---\nname: a\n---\nHi\n[[nosuchtype:x]]\n", "at line 5"),
    ],
)
def test_check_reports_errors_at_file_lines(tmp_path, text, message):
    result = invoke("check", str(write(tmp_path, text)))
    assert result.exit_code == 1
    assert message in result.output


def test_check_reports_every_frontmatter_problem(tmp_path):
    text = "---\nreturns: [nope]\nthinking: hgih\ntemperature: 9\n---\nHi [[x]]"
    result = invoke("check", str(write(tmp_path, text)))
    assert result.exit_code == 1
    assert [line[:8] for line in result.output.splitlines()] == ["✗ line 2", "✗ line 3", "✗ line 4"]


# --- sd chat ---------------------------------------------------------------------------------


def printed(output: str) -> set:
    """The slots printed (labels are bold on a terminal, plain otherwise)."""
    plain = re.sub(r"\x1b\[[0-9;]*m", "", output)
    return {line.split(":")[0] for line in plain.splitlines() if line.split(":")[0] in BODY}


@pytest.mark.parametrize("stream", [[], ["--no-stream"]])
def test_chat_prints_only_the_outputs(tmp_path, stream):
    path = write(tmp_path, f"---\nreturns: [why]\n---\n{BODY}")
    result = invoke("chat", "-p", str(path), "--model-name", "test", *stream)
    assert result.exit_code == 0, result.output
    assert printed(result.output) == {"why"}

    everything = invoke("chat", "-p", str(path), "--model-name", "test", "--all-slots", *stream)
    assert printed(everything.output) == {"why", "colour"}


def test_chat_without_frontmatter_prints_every_slot(tmp_path):
    result = invoke("chat", "-p", str(write(tmp_path, BODY)), "--model-name", "test")
    assert printed(result.output) == {"why", "colour"}


def test_chat_writes_only_the_outputs_to_json(tmp_path):
    path = write(tmp_path, f"---\nexcludes: [colour]\n---\n{BODY}")
    out, everything = tmp_path / "out.json", tmp_path / "all.json"
    invoke("chat", "-p", str(path), "--model-name", "test", "-o", str(out))
    invoke("chat", "-p", str(path), "--model-name", "test", "-o", str(everything), "--all-slots")
    assert list(json.loads(out.read_text())) == ["why"]
    assert list(json.loads(everything.read_text())) == ["colour", "why"]


# --- sd batch --------------------------------------------------------------------------------


def batch(tmp_path: Path, text: str, *args: str) -> list[dict]:
    rows = tmp_path / "rows.json"
    rows.write_text(json.dumps([{"topic": "sea"}, {"topic": "sky"}]))
    out = tmp_path / "out.json"
    prompt = write(tmp_path, text, "batch.sd")
    result = invoke(
        "batch", "-i", str(rows), "-p", str(prompt), "-o", str(out), "-m", "test", "-q", *args
    )
    assert result.exit_code == 0, result.output
    return json.loads(out.read_text())


def columns(rows: list[dict]) -> set:
    return {k for row in rows for k in row if not k.startswith("_")} - {"filename"}


def test_batch_writes_only_the_outputs(tmp_path):
    text = f"---\nreturns: [why]\n---\n{{{{topic}}}} {BODY}"
    assert columns(batch(tmp_path, text)) == {"why"}
    assert columns(batch(tmp_path, text, "--all-slots")) == {"colour", "why"}
    assert columns(batch(tmp_path, f"{{{{topic}}}} {BODY}")) == {"colour", "why"}


def test_batch_fills_a_missing_column_from_a_context_default(tmp_path):
    # sd batch renders with strict_undefined, so a missing column without a default fails
    text = "---\ncontext:\n  tone: formal\n---\nIn a {{tone}} tone, about {{topic}}: [[reply]]"
    sink: list = []
    with corpus.recording(sink):
        rows = batch(tmp_path, text)
    assert [row["_error"] for row in rows] == [False, False]
    assert all("In a formal tone" in str(call["messages"]) for call in sink)
    failed = batch(tmp_path, "In a {{tone}} tone, about {{topic}}: [[reply]]")
    assert [row["_error"] for row in failed] == [True, True]


# --- sd graph and sd flat --------------------------------------------------------------------


@pytest.mark.parametrize("command", ["graph", "flat"])
def test_graph_and_flat_ignore_host_keys(tmp_path, command):
    bare = invoke(command, str(write(tmp_path, BODY, "bare.sd")))
    framed = invoke(command, str(write(tmp_path, f"---\nname: g\nreturns: [why]\n---\n{BODY}")))
    assert bare.exit_code == framed.exit_code == 0
    if command == "graph":
        assert framed.output == bare.output
    else:
        assert framed.output == "---\nname: g\nreturns: [why]\n---\n" + bare.output


def test_graph_puts_each_slot_at_its_line_in_the_file(tmp_path):
    path = write(tmp_path, f"---\nname: g\nreturns: [why]\n---\n{BODY}")
    structure = analyze_sections(parse_syntax(_resolve_template_includes(path)))
    lines = {c["key"]: c["line_number"] for s in structure["sections"] for c in s["completions"]}
    assert lines == {"colour": 5, "why": 7}


def test_flat_strips_included_blocks_and_warns_about_lost_context_defaults():
    result = invoke("flat", str(corpus.FIXTURES / "fm_main.sd"))
    assert result.exit_code == 0
    assert "assesses" not in result.stdout and "---" not in result.stdout
    assert "context defaults that the flattened template doesn't carry: course" in result.stderr


def test_chat_thinking_option_still_runs_frontmatter_templates(tmp_path):
    sink: list = []
    path = write(tmp_path, f"---\nthinking: low\n---\n{BODY}")
    with corpus.recording(sink), sd.no_cache():
        CliRunner().invoke(
            app, ["chat", "-p", str(path), "--model-name", "test", "--thinking", "high"], env=ENV
        )
    assert [c["settings"].get("thinking") for c in sink] == ["high", "high"]
