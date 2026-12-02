"""T5: ``returns`` / ``excludes`` choose the template's outputs; T6: results serialise."""

import asyncio
import json

import pytest

import struckdown as sd
from struckdown.incremental import SlotCompleted, SlotStreamStart
from struckdown.parsing import TemplateSyntaxError
from struckdown.results import StruckdownResult
from struckdown.tests import frontmatter_corpus as corpus

MODEL = sd.LLM(model_name="test")
THREE = "One [[a]]\n\nTwo [[b]]\n\nThree [[c]]\n"


def complete(text: str, **kwargs):
    sink: list = []
    with corpus.answering(sink, response="OWLS", triggered=True, reason="rude"):
        result = sd.complete(
            text, kwargs.pop("context", {}), model=MODEL, credentials=corpus.CREDS, **kwargs
        )
    return result, sink


def events(text: str, stream: bool) -> list:
    async def collect():
        return [
            e
            async for e in sd.complete_incremental_async(
                text, model=MODEL, credentials=corpus.CREDS, stream=stream
            )
        ]

    with corpus.answering([], response="OWLS"):
        return asyncio.run(collect())


# --- errors ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "block, message",
    [
        ("returns: [a]\nexcludes: [b]", "not both"),
        ("returns: a", "must be a list"),
        ("excludes: [1, 2]", "must be a list"),
        ("returns:", "must be a list"),
        ("excludes:", "must be a list"),
        ("returns: [a, nope]", "nope, which is not a slot"),
        ("excludes: [x, y]", "x, y, which are not slots"),
    ],
)
def test_bad_outputs_raise_at_compile_time(block, message):
    sink: list = []
    with pytest.raises(TemplateSyntaxError, match=message), corpus.recording(sink), sd.no_cache():
        sd.complete(f"---\n{block}\n---\n{THREE}", {}, model=MODEL, credentials=corpus.CREDS)
    assert sink == [], "a model was called before the error"


def test_a_slot_from_an_include_can_be_named():
    text = '---\nreturns: [verdict]\n---\n<include src="fm_slot_partial.sd"/>\n\nWhy? [[why]]'
    result, _ = complete(text, template_path=corpus.FIXTURES / "main.sd")
    assert result.output_keys == ["verdict"]
    assert dict(result.outputs) == {"verdict": "OWLS"}
    # the include's own returns is ignored, and doesn't reach meta
    assert result.meta == {"returns": ["verdict"]}


# --- outputs ------------------------------------------------------------------------------


def test_returns_filters_outputs_and_results_keep_every_slot():
    result, _ = complete(f"---\nreturns: [c, a]\n---\n{THREE}")
    assert result.output_keys == ["c", "a"]
    assert dict(result.outputs) == {"a": "OWLS", "c": "OWLS"}
    assert set(result.results) == {"a", "b", "c"}
    assert result["b"] == "OWLS"


def test_excludes_filters_outputs():
    result, _ = complete(f"---\nexcludes: [b]\n---\n{THREE}")
    assert result.output_keys == ["a", "c"]
    assert list(result.outputs) == ["a", "c"]


def test_empty_lists_mean_what_they_say():
    nothing, _ = complete(f"---\nreturns: []\n---\n{THREE}")
    everything, _ = complete(f"---\nexcludes: []\n---\n{THREE}")
    assert dict(nothing.outputs) == {}
    assert list(everything.outputs) == ["a", "b", "c"]
    assert len(nothing.results) == len(everything.results) == 3


def test_without_outputs_keys_everything_is_an_output():
    for text in (THREE, f"---\nassesses: quality\n---\n{THREE}"):
        result, _ = complete(text)
        assert result.output_keys is None
        assert list(result.outputs) == ["a", "b", "c"]


def test_meta_is_the_top_level_block_as_written():
    result, _ = complete(f"---\nexcludes: [b]\nassesses: quality\nwhen: 2026-12-02\n---\n{THREE}")
    assert result.meta == {"excludes": ["b"], "assesses": "quality", "when": "2026-12-02"}
    plain, _ = complete(THREE)
    assert plain.meta == {}


def test_later_segments_read_excluded_slots():
    text = (
        "---\nexcludes: [animal]\n---\nName one [[animal]]\n\n<checkpoint>\n\n"
        "About {{animal}} [[desc]]"
    )
    result, sink = complete(text)
    assert list(result.outputs) == ["desc"]
    assert any("About OWLS" in json.dumps(call["messages"]) for call in sink)


def test_stop_at_outputs_only_what_ran():
    text = "---\nreturns: [a, c]\n---\nOne [[a]]\n\nTwo [[b]]\n\n<checkpoint>\n\nThree [[c]]"
    result, _ = complete(text, stop_at="b")
    assert set(result.results) == {"a", "b"}
    assert dict(result.outputs) == {"a": "OWLS"}


def test_a_halted_run_outputs_what_was_filled_before_the_halt():
    text = (
        "---\nreturns: [reply, more]\n---\nReply [[reply]]\n\n<checkpoint>\n\n"
        "Is {{reply}} rude? [[halt:rude]]\n\n<checkpoint>\n\nAfter {{rude}} [[more]]"
    )
    result, _ = complete(text, on_halt="return")
    assert set(result.results) == {"reply", "rude"}
    assert dict(result.outputs) == {"reply": "OWLS"}
    with pytest.raises(sd.Halted) as halted:
        complete(text)
    assert dict(halted.value.results.outputs) == {"reply": "OWLS"}


# --- events --------------------------------------------------------------------------------


def flags(evts) -> dict:
    return {
        (type(e).__name__, e.slot_key): e.excluded
        for e in evts
        if isinstance(e, (SlotCompleted, SlotStreamStart))
    }


@pytest.mark.parametrize("stream", [True, False])
def test_events_flag_excluded_slots_in_one_segment(stream):
    found = flags(events(f"---\nexcludes: [b]\n---\n{THREE}", stream))
    assert found[("SlotCompleted", "a")] is False
    assert found[("SlotCompleted", "b")] is True
    if stream:
        assert found[("SlotStreamStart", "b")] is True
        assert found[("SlotStreamStart", "c")] is False


@pytest.mark.parametrize("stream", [True, False])
def test_events_flag_excluded_slots_in_parallel_segments(stream):
    # independent segments run as one parallel batch, whose events are collected
    text = "---\nreturns: [b]\n---\nOne [[a]]\n\n<checkpoint>\n\nTwo [[b]]"
    found = flags(events(text, stream))
    assert found == {("SlotCompleted", "a"): True, ("SlotCompleted", "b"): False}
    final = events(text, stream)[-1].result
    assert dict(final.outputs) == {"b": "OWLS"}


def test_events_are_unflagged_without_outputs_keys():
    found = flags(events(THREE, stream=True))
    assert found and not any(found.values())


# --- T6: serialisation ---------------------------------------------------------------------


def test_meta_and_output_keys_round_trip_through_json():
    meta = {
        "excludes": ["b"],
        "when": "2026-12-02",
        "context": {"tone": "formal", "criteria": ["argument", {"weight": 1.5}], "x": None},
    }
    result, _ = complete(f"---\n{_yaml(meta)}---\n{THREE}")
    assert result.meta == meta
    loaded = StruckdownResult.model_validate_json(result.model_dump_json())
    assert loaded.meta == meta
    assert loaded.output_keys == ["a", "c"]
    assert dict(loaded.outputs) == dict(result.outputs)
    assert loaded.strip_debug_data().output_keys == ["a", "c"]


def test_json_from_0_21_loads_with_defaults():
    old = (corpus.FIXTURES / "result_0.21.0.json").read_text()
    assert "meta" not in json.loads(old)
    loaded = StruckdownResult.model_validate_json(old)
    assert loaded.meta == {}
    assert loaded.output_keys is None
    assert list(loaded.outputs) == ["colour", "why"]


def _yaml(meta: dict) -> str:
    import yaml

    return yaml.safe_dump(meta, sort_keys=False)
