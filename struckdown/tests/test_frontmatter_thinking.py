"""T5c: ``thinking`` follows one rule from every source: slot option, frontmatter, extra_kwargs.

The six levels are accepted; ``False`` means ``off``; ``None`` says nothing; anything else is
an error naming the six, raised before any model call or action.
"""

import asyncio
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

import struckdown as sd
from struckdown import llm as llm_module
from struckdown.actions import Actions
from struckdown.parsing import TemplateSyntaxError
from struckdown.reasoning import THINKING_LEVELS, resolve_thinking, validate_thinking
from struckdown.tests import frontmatter_corpus as corpus

MODEL = sd.LLM(model_name="test")
BAD = ["hgih", "on", "true", "High", 3, True]
BAD_YAML = ["hgih", '"on"', '"true"', "High", "3", "true", "True"]

ran: list = []


@Actions.register("record_run_t5c")
def record_run(context, **kwargs):
    ran.append(1)
    return "ran"


def translated(text: str, **kwargs) -> list:
    """The ``thinking`` each call is made with, in struckdown's vocabulary."""
    seen: list = []
    real = llm_module._translate_kwargs

    def spy(call_kwargs, *a, **kw):
        seen.append((call_kwargs or {}).get("thinking"))
        return real(call_kwargs, *a, **kw)

    with patch.object(llm_module, "_translate_kwargs", spy), corpus.recording([]), sd.no_cache():
        sd.complete(text, {}, model=MODEL, credentials=corpus.CREDS, **kwargs)
    return seen


# --- the validator ---------------------------------------------------------------------------


def test_the_six_levels_and_false():
    assert [validate_thinking(v) for v in THINKING_LEVELS] == list(THINKING_LEVELS)
    assert validate_thinking(False) == "off"
    assert validate_thinking(None) is None
    assert resolve_thinking("off") is False
    assert resolve_thinking(False) is False
    assert resolve_thinking("high") == "high"
    assert resolve_thinking(None) is None


@pytest.mark.parametrize("value", [*BAD, "yes", "no", "false", " high", "", 0, 1.0])
def test_everything_else_is_rejected_with_the_six_named(value):
    with pytest.raises(ValueError) as error:
        validate_thinking(value)
    assert all(level in str(error.value) for level in THINKING_LEVELS)


# --- slot option -----------------------------------------------------------------------------


@pytest.mark.parametrize("level", THINKING_LEVELS)
def test_slot_option_levels_reach_the_call(level):
    assert translated(f"Hi [[x|thinking={level}]]") == [level]


@pytest.mark.parametrize("value", BAD)
def test_slot_option_bad_values_are_rejected(value):
    sink: list = []
    with corpus.recording(sink), sd.no_cache(), pytest.raises(ValueError, match="thinking"):
        sd.complete(f"Hi [[x|thinking={value}]]", {}, model=MODEL, credentials=corpus.CREDS)
    assert sink == []


# --- frontmatter -----------------------------------------------------------------------------


@pytest.mark.parametrize("level", THINKING_LEVELS)
def test_frontmatter_levels_reach_the_call(level):
    assert translated(f'---\nthinking: "{level}"\n---\nHi [[x]]') == [level]
    assert translated(f"---\nthinking: {level}\n---\nHi [[x]]") == [level]


def test_frontmatter_false_is_off():
    assert translated("---\nthinking: false\n---\nHi [[x]]") == ["off"]
    assert translated("---\nthinking:\n  respond: false\n---\nHi [[x]]") == ["off"]


@pytest.mark.parametrize("value", BAD_YAML)
@pytest.mark.parametrize("shape", ["thinking: {}", "thinking:\n  respond: {}"])
def test_frontmatter_bad_values_raise_at_compile_time(value, shape):
    sink: list = []
    text = f"---\n{shape.format(value)}\n---\n[[@record_run_t5c:r]]\n\nHi [[x]]"
    ran.clear()
    with corpus.recording(sink), sd.no_cache(), pytest.raises(TemplateSyntaxError) as error:
        sd.complete(text, {}, model=MODEL, credentials=corpus.CREDS)
    assert sink == [] and ran == []
    assert "thinking" in str(error.value)
    assert all(level in str(error.value) for level in THINKING_LEVELS)


# --- extra_kwargs ----------------------------------------------------------------------------


@pytest.mark.parametrize("level", THINKING_LEVELS)
def test_caller_levels_reach_the_call(level):
    assert translated("Hi [[x]]", extra_kwargs={"thinking": level}) == [level]


def test_caller_false_behaves_as_off_and_none_says_nothing():
    sink: list = []
    with corpus.recording(sink), sd.no_cache():
        sd.complete(
            "Hi [[x]]", {}, model=MODEL, credentials=corpus.CREDS, extra_kwargs={"thinking": False}
        )
        sd.complete(
            "Hi [[x]]", {}, model=MODEL, credentials=corpus.CREDS, extra_kwargs={"thinking": "off"}
        )
        sd.complete(
            "Hi [[x]]", {}, model=MODEL, credentials=corpus.CREDS, extra_kwargs={"thinking": None}
        )
    # None is passed on as None, as it always was: pydantic-ai's "not set"
    assert [c["settings"].get("thinking") for c in sink] == [False, False, None]


TEMPLATE = "[[@record_run_t5c:r]]\n\nHi [[x]]"


def run_entry(entry: str, extra_kwargs: dict, strict_params: bool):
    common = {
        "model": MODEL,
        "credentials": corpus.CREDS,
        "extra_kwargs": extra_kwargs,
        "strict_params": strict_params,
    }
    if entry == "complete":
        return sd.complete(TEMPLATE, {}, **common)
    if entry == "complete_batch":
        return sd.complete_batch(TEMPLATE, [{}, {}], **common)
    if entry == "complete_incremental":
        return list(sd.complete_incremental(TEMPLATE, **common))

    async def go():
        return [e async for e in sd.complete_incremental_async(TEMPLATE, **common)]

    return asyncio.run(go())


@pytest.mark.parametrize("value", BAD)
@pytest.mark.parametrize("strict_params", [False, True])
@pytest.mark.parametrize(
    "entry", ["complete", "complete_batch", "complete_incremental", "complete_incremental_async"]
)
def test_caller_bad_values_raise_before_anything_runs(entry, strict_params, value):
    sink: list = []
    ran.clear()
    with corpus.recording(sink), sd.no_cache(), pytest.raises(ValueError) as error:
        run_entry(entry, {"thinking": value}, strict_params)
    assert sink == [] and ran == []
    assert all(level in str(error.value) for level in THINKING_LEVELS)


# --- sd chat --thinking ----------------------------------------------------------------------


def chat(*args):
    from struckdown.sd_cli import app

    with corpus.recording(sink := []), sd.no_cache():
        result = CliRunner().invoke(
            app,
            ["chat", "Say hi [[x]]", "--model-name", "test", "--no-stream", *args],
            env={"LLM_API_KEY": "test", "LLM_API_BASE": ""},
        )
    return result, sink


@pytest.mark.parametrize("value", ["on", "true", "yes", "false", "High"])
def test_sd_chat_rejects_anything_but_the_six(value):
    result, sink = chat("--thinking", value)
    assert result.exit_code == 1
    assert "--thinking must be one of off, minimal, low, medium, high, xhigh" in result.output
    assert sink == []


def test_sd_chat_takes_a_level():
    result, sink = chat("--thinking", "high")
    assert result.exit_code == 0, result.output
    assert [c["settings"].get("thinking") for c in sink] == ["high"]
    result, sink = chat("--thinking", "off")
    assert [c["settings"].get("thinking") for c in sink] == [False]
