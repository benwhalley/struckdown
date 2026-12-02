"""T5b: slot defaults in frontmatter (thinking, model, temperature, max_tokens, seed, mode).

Precedence, highest first: the slot's own option, the caller's extra_kwargs, the frontmatter's
default for the slot's type, its default for all slots, the type's built-in default. ``model``
and ``mode`` override the run's base model, as ``model=`` on a slot does.
"""

import asyncio
import json
from unittest.mock import patch

import pytest

import struckdown as sd
from struckdown import llm as llm_module
from struckdown.frontmatter import defaults_for, with_slot_defaults
from struckdown.model_spec import ModelSpec
from struckdown.parsing import TemplateSyntaxError, parse_syntax
from struckdown.response_types import ResponseTypes
from struckdown.tests import frontmatter_corpus as corpus
from struckdown.tests.test_decision import DECISION, requests_seen  # noqa: F401 (fixture)

MODEL = sd.LLM(model_name="test")
BIG = ModelSpec(model_name="openai:big", alias="analysis")
SMALL = ModelSpec(model_name="openai:small", alias="fast")
JEV = ModelSpec(
    model_name="azure:Jev",
    model_type="decision",
    alias="jev",
    api_key="az",
    base_url="https://y.cognitiveservices.azure.com",
)

SLOTS = {
    "plan": "Plan it. [[think:plan{}]]",
    "choice": "Choose one. [[pick:choice|a,b{}]]",
    "verse": "Write a verse. [[poem:verse{}]]",
    "reply": "Say something. [[reply{}]]",
}


def template(block: str = "", options: dict | None = None, together: bool = False) -> str:
    def slot(key: str) -> str:
        opts = (options or {}).get(key, "")
        sep = "," if key == "choice" else "|"
        return SLOTS[key].format(f"{sep}{opts}" if opts else "")

    body = "\n\n".join(slot(k) for k in SLOTS)
    if together:
        body = f"<together>\n{body}\n</together>"
    return f"---\n{block}\n---\n{body}" if block else body


def prompt_of(call: dict) -> str:
    texts = [
        p["content"]
        for m in call["messages"]
        for p in m["parts"]
        if p["kind"] == "user-prompt" and isinstance(p["content"], str)
    ]
    return texts[-1]


def by_slot(sink: list) -> dict:
    """{slot key: model settings} for each recorded call."""
    keys = {SLOTS[k].split(" [[")[0]: k for k in SLOTS}
    return {keys[prompt_of(c).strip().splitlines()[-1]]: c for c in sink}


def run(text: str, way: str = "complete", **kwargs) -> dict:
    sink: list = []
    with corpus.recording(sink), sd.no_cache(), corpus.no_network():
        if way == "complete":
            sd.complete(text, {}, model=MODEL, credentials=corpus.CREDS, **kwargs)
        else:
            stream = way == "stream"

            async def go():
                return [
                    e
                    async for e in sd.complete_incremental_async(
                        text, model=MODEL, credentials=corpus.CREDS, stream=stream, **kwargs
                    )
                ]

            evts = asyncio.run(go())
            assert evts[-1].type == "complete", evts[-1]
    return by_slot(sink)


def setting(calls: dict, key: str) -> dict:
    return {slot: call["settings"].get(key) for slot, call in calls.items()}


WAYS = ["complete", "incremental", "stream", "together"]


def run_way(block: str, way: str, options: dict | None = None, **kwargs) -> dict:
    together = way == "together"
    text = template(block, options, together=together)
    return run(text, "complete" if together else way, **kwargs)


# --- the defaults equal the same options written on every slot ------------------------------


@pytest.mark.parametrize("way", WAYS)
def test_defaults_equal_options_on_every_slot(way):
    block = (
        'thinking:\n  all: high\n  pick: "off"\ntemperature:\n  poem: 0.9\nmax_tokens: 300\nseed: 7'
    )
    written = {
        "plan": "thinking=high,max_tokens=300,seed=7",
        "choice": "thinking=off,max_tokens=300,seed=7",
        "verse": "temperature=0.9,thinking=high,max_tokens=300,seed=7",
        "reply": "thinking=high,max_tokens=300,seed=7",
    }
    from_frontmatter = run_way(block, way)
    on_slots = run_way("", way, written)
    assert from_frontmatter == on_slots
    assert setting(from_frontmatter, "max_tokens") == dict.fromkeys(SLOTS, 300)


# --- precedence -----------------------------------------------------------------------------


@pytest.mark.parametrize("way", WAYS)
def test_temperature_precedence(way):
    builtin = setting(run_way("", way), "temperature")
    assert builtin["choice"] == 0.0 and builtin["verse"] == 1.5

    # all slots flattens the built-in per-type defaults
    assert setting(run_way("temperature: 0.4", way), "temperature") == dict.fromkeys(SLOTS, 0.4)

    by_type = setting(run_way("temperature:\n  all: 0.4\n  pick: 0.1", way), "temperature")
    assert by_type == {"plan": 0.4, "choice": 0.1, "verse": 0.4, "reply": 0.4}

    caller = run_way(
        "temperature:\n  all: 0.4\n  pick: 0.1", way, extra_kwargs={"temperature": 0.6}
    )
    assert setting(caller, "temperature") == dict.fromkeys(SLOTS, 0.6)

    slot = run_way(
        "temperature:\n  pick: 0.1",
        way,
        {"choice": "temperature=0.2"},
        extra_kwargs={"temperature": 0.6},
    )
    assert setting(slot, "temperature")["choice"] == 0.2


@pytest.mark.parametrize("way", WAYS)
def test_thinking_precedence(way):
    assert setting(run_way("", way), "thinking") == dict.fromkeys(SLOTS)
    assert setting(run_way("thinking: low", way), "thinking") == dict.fromkeys(SLOTS, "low")

    by_type = setting(run_way("thinking:\n  all: low\n  think: high", way), "thinking")
    assert by_type == {"plan": "high", "choice": "low", "verse": "low", "reply": "low"}

    caller = run_way("thinking:\n  think: high", way, extra_kwargs={"thinking": "medium"})
    assert setting(caller, "thinking") == dict.fromkeys(SLOTS, "medium")

    slot = run_way(
        "thinking:\n  think: high",
        way,
        {"plan": "thinking=minimal"},
        extra_kwargs={"thinking": "medium"},
    )
    assert setting(slot, "thinking")["plan"] == "minimal"


def test_untyped_slots_take_the_respond_default():
    for key in ("respond", "default"):
        calls = run(template(f"thinking:\n  {key}: low"))
        assert setting(calls, "thinking") == {
            "plan": None,
            "choice": None,
            "verse": None,
            "reply": "low",
        }


def test_off_reaches_the_call_settings_as_off():
    seen = []
    real = llm_module._translate_kwargs

    def spy(kwargs, *a, **kw):
        seen.append(dict(kwargs or {}))
        return real(kwargs, *a, **kw)

    with patch.object(llm_module, "_translate_kwargs", spy):
        calls = run(template('thinking: "off"'))
    assert {k.get("thinking") for k in seen} == {"off"}
    # pydantic-ai's word for it
    assert set(setting(calls, "thinking").values()) == {False}


def test_an_action_slot_is_untouched():
    [[part]] = [list(seg.values()) for seg in parse_syntax("[[@set:s|value=x]]")]
    meta = {"thinking": "high", "model": "analysis", "temperature": 0.3}
    assert defaults_for(meta, part) == {}
    assert with_slot_defaults(meta, part) is part


def test_settings_change_the_cache_key_as_slot_options_do():
    keys = []
    real = llm_module._call_llm_cached

    def spy(*a, **kw):
        keys.append(json.dumps(kw["extra_kwargs"], sort_keys=True, default=str))
        return real(*a, **kw)

    with patch.object(llm_module, "_call_llm_cached", spy):
        run(template("temperature: 0.3"))
        run(template("", {k: "temperature=0.3" for k in SLOTS}))
    assert keys[:4] == keys[4:]


# --- model and mode -------------------------------------------------------------------------


def models(calls: dict) -> dict:
    return {slot: call["model"] for slot, call in calls.items()}


def test_model_for_all_slots_routes_every_slot():
    calls = run(template("model: analysis", {"reply": "model=fast"}), registry=[BIG, SMALL])
    assert models(calls) == {
        "plan": "openai:big",
        "choice": "openai:big",
        "verse": "openai:big",
        "reply": "openai:small",
    }


def test_model_by_type_routes_that_type():
    calls = run(template("model:\n  pick: fast\n  all: analysis"), registry=[BIG, SMALL])
    assert models(calls) == {
        "plan": "openai:big",
        "choice": "openai:small",
        "verse": "openai:big",
        "reply": "openai:big",
    }


def test_model_without_a_registry_goes_to_the_provider_as_given():
    calls = run(template("model: openai:gpt-9"))
    assert set(models(calls).values()) == {"openai:gpt-9"}


@pytest.mark.parametrize("way", ["complete", "together"])
def test_mode_by_type_sends_slots_to_the_decision_model(way, requests_seen):  # noqa: F811
    calls = run_way("mode:\n  pick: decision", way, registry=[DECISION, BIG])
    assert "choice" not in calls
    assert set(calls) == {"plan", "verse", "reply"}
    assert len(requests_seen) == 1


DECIDE = "Is it urgent? [[decide:urgent]]\n\nTopic? [[pick:topic|a,b]]\n\nWhy? [[why]]"


def test_an_all_slots_model_leaves_decision_slots_alone(requests_seen):  # noqa: F811
    sink: list = []
    text = f"---\nmodel: analysis\nmode:\n  pick: decision\n---\n{DECIDE}"
    with corpus.recording(sink), sd.no_cache():
        sd.complete(text, {}, model=MODEL, credentials=corpus.CREDS, registry=[DECISION, BIG])
    assert [c["model"] for c in sink] == ["openai:big"]  # only [[why]] reached a chat model
    assert {r["url"].split("/")[2] for r in requests_seen} == {"x.cognitiveservices.azure.com"}
    assert len(requests_seen) == 2


def test_a_by_type_model_moves_decision_slots(requests_seen):  # noqa: F811
    text = f"---\nmodel:\n  decide: jev\n---\n{DECIDE}"
    with corpus.recording([]), sd.no_cache():
        sd.complete(text, {}, model=MODEL, credentials=corpus.CREDS, registry=[DECISION, JEV])
    assert [r["url"].split("/")[2] for r in requests_seen] == ["y.cognitiveservices.azure.com"]


def test_an_all_slots_decision_model_raises_before_any_call(requests_seen):  # noqa: F811
    sink: list = []
    with corpus.recording(sink), sd.no_cache(), pytest.raises(ValueError, match="decision model"):
        sd.complete(
            f"---\nmodel: decision\n---\n{DECIDE}",
            {},
            model=MODEL,
            credentials=corpus.CREDS,
            registry=[DECISION, BIG],
        )
    assert sink == [] and requests_seen == []


@pytest.mark.parametrize("way", ["complete", "incremental"])
def test_an_unmatched_model_raises_before_any_call(way):
    sink: list = []
    text = template("model:\n  pick: nothing-like-it")
    with corpus.recording(sink), sd.no_cache(), pytest.raises(ValueError, match="frontmatter"):
        if way == "complete":
            sd.complete(text, {}, model=MODEL, credentials=corpus.CREDS, registry=[BIG])
        else:
            list(
                sd.complete_incremental(text, model=MODEL, credentials=corpus.CREDS, registry=[BIG])
            )
    assert sink == []


# --- errors ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "block, message",
    [
        ("thinking: hgih", "thinking"),
        ('thinking: "on"', "thinking"),
        ("thinking: 3", "thinking"),
        ("thinking:\n  pick: max", "`pick` slots"),
        ("temperature: 3", "temperature"),
        ("max_tokens: 0", "max_tokens"),
        ("seed: -1", "seed"),
        ("model: 3", "model"),
        ("mode: decision", "only by type"),
        ("mode:\n  all: decision", "only by type"),
        ("mode:\n  pick: chat", "mode"),
        ("thinking:\n  nosuchtype: high", "nosuchtype is not a registered type"),
        ("temperature:\n  bool: 0.1\n  boolean: 0.2", "same slot type"),
    ],
)
def test_bad_defaults_raise_at_compile_time(block, message):
    sink: list = []
    with corpus.recording(sink), sd.no_cache(), pytest.raises(TemplateSyntaxError, match=message):
        sd.complete(template(block), {}, model=MODEL, credentials=corpus.CREDS)
    assert sink == []


def test_a_key_with_no_value_is_absent():
    assert run(template("thinking:\ntemperature:\n  pick:")) == run(template())


def test_an_included_files_defaults_are_ignored_and_the_top_ones_apply():
    path = corpus.FIXTURES / "main.sd"
    include = '<include src="fm_slot_partial.sd"/>\n\nWhy? [[why]]'  # the partial: thinking: high
    sink: list = []
    with corpus.recording(sink), sd.no_cache():
        sd.complete(include, {}, model=MODEL, credentials=corpus.CREDS, template_path=path)
        sd.complete(
            f"---\nthinking: low\n---\n{include}",
            {},
            model=MODEL,
            credentials=corpus.CREDS,
            template_path=path,
        )
    assert [c["settings"].get("thinking") for c in sink] == [None, None, "low", "low"]
    assert all(c["settings"].get("temperature") != 1.9 for c in sink)


def test_fm_partial_has_defaults_that_must_not_leak():
    # fm_partial.sd sets thinking: high; fm_main.sd includes it
    sink: list = []
    path = corpus.FIXTURES / "fm_main.sd"
    with corpus.recording(sink), sd.no_cache():
        sd.complete(
            path.read_text(),
            {"essay": "x"},
            model=MODEL,
            credentials=corpus.CREDS,
            template_path=path,
        )
    assert all("thinking" not in c["settings"] for c in sink)


# --- the reserved type name -----------------------------------------------------------------


def test_a_slot_type_cannot_be_called_all(tmp_path):
    with pytest.raises(ValueError, match="can't be called 'all'"):
        ResponseTypes.register("all")
    assert ResponseTypes.get("all") is None

    from struckdown.type_loader import YAMLTypeLoader

    definition = (corpus.ROOT / "struckdown" / "types" / "think.yaml").read_text()
    (tmp_path / "all.yaml").write_text(definition.replace("name: think", "name: all"))
    loader = YAMLTypeLoader()
    assert loader.load_directory(tmp_path) == ["all"]
    with pytest.raises(ValueError, match="can't be called 'all'"):
        loader.register_all()
    assert ResponseTypes.get("all") is None
