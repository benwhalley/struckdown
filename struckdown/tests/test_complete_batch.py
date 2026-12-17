"""Tests for complete_batch/complete_batch_async -- the parallel batch processing layer."""

import asyncio
import time

import pytest
from unittest.mock import MagicMock, patch

from struckdown import (LLM, LLMCredentials, StruckdownResult, SlotResult,
                        complete, complete_async, complete_batch, complete_batch_async)

_DUMMY_CREDS = LLMCredentials(api_key="test", base_url="http://test")


def _make_mock_chat(delay=0, fail_for_contexts=None):
    """
    Build a mock for structured_chat that returns a response derived from
    the context variable 'name', so we can verify each context was routed
    correctly.
    """
    fail_for_contexts = fail_for_contexts or set()
    calls = []

    def mock_structured_chat(*args, **kwargs):
        messages = kwargs.get("messages", [])
        user_text = messages[-1]["content"] if messages else ""
        calls.append(user_text)

        for name in fail_for_contexts:
            if name in user_text:
                raise ValueError(f"Deliberate failure for {name}")

        if delay:
            time.sleep(delay)

        mock_res = MagicMock()
        mock_res.response = f"reply:{user_text.strip()}"
        mock_res.model_dump.return_value = {"response": mock_res.response}
        mock_com = {"_cached": False, "usage": {}}
        return mock_res, mock_com

    return mock_structured_chat, calls


# -- result ordering ----------------------------------------------------------


def test_results_preserve_input_order():
    """Results list matches the order of the input contexts, not completion order."""
    mock_chat, _ = _make_mock_chat()
    contexts = [{"name": f"ctx_{i}"} for i in range(6)]

    async def run():
        with patch("struckdown.llm.structured_chat", side_effect=mock_chat):
            return await complete_batch_async(
                "hello {{name}} [[reply]]",
                contexts,
                model=LLM(), credentials=_DUMMY_CREDS,
            )

    results = asyncio.run(run())

    assert len(results) == 6
    for i, r in enumerate(results):
        assert isinstance(r, StruckdownResult)
        assert f"ctx_{i}" in r.response


# -- per-context isolation ----------------------------------------------------


def test_each_context_receives_its_own_variables():
    """Each context dict is passed independently to the internal processor."""
    mock_chat, calls = _make_mock_chat()
    contexts = [{"name": "alice"}, {"name": "bob"}, {"name": "carol"}]

    async def run():
        with patch("struckdown.llm.structured_chat", side_effect=mock_chat):
            return await complete_batch_async(
                "greet {{name}} [[reply]]",
                contexts,
                model=LLM(), credentials=_DUMMY_CREDS,
            )

    results = asyncio.run(run())

    combined = " ".join(calls)
    assert "alice" in combined
    assert "bob" in combined
    assert "carol" in combined

    assert "alice" in results[0].response
    assert "bob" in results[1].response
    assert "carol" in results[2].response


# -- error handling -----------------------------------------------------------


def test_single_failure_does_not_block_others():
    """One context raising should not prevent other contexts from completing."""
    mock_chat, _ = _make_mock_chat(fail_for_contexts={"bob"})
    contexts = [{"name": "alice"}, {"name": "bob"}, {"name": "carol"}]

    async def run():
        with patch("struckdown.llm.structured_chat", side_effect=mock_chat):
            return await complete_batch_async(
                "greet {{name}} [[reply]]",
                contexts,
                model=LLM(), credentials=_DUMMY_CREDS,
            )

    results = asyncio.run(run())

    assert isinstance(results[0], StruckdownResult)
    assert "alice" in results[0].response

    assert isinstance(results[1], (Exception, ValueError))

    assert isinstance(results[2], StruckdownResult)
    assert "carol" in results[2].response


def test_all_failures_returns_all_exceptions():
    """If every context fails, the result list is all exceptions."""
    mock_chat, _ = _make_mock_chat(fail_for_contexts={"a", "b", "c"})
    contexts = [{"name": "a"}, {"name": "b"}, {"name": "c"}]

    async def run():
        with patch("struckdown.llm.structured_chat", side_effect=mock_chat):
            return await complete_batch_async(
                "greet {{name}} [[reply]]",
                contexts,
                model=LLM(), credentials=_DUMMY_CREDS,
            )

    results = asyncio.run(run())

    assert len(results) == 3
    for r in results:
        assert isinstance(r, Exception)


# -- on_complete callback -----------------------------------------------------


def test_on_complete_called_for_each_context():
    """on_complete receives (index, result) for every context."""
    mock_chat, _ = _make_mock_chat()
    contexts = [{"name": "a"}, {"name": "b"}, {"name": "c"}]
    completions = []

    async def run():
        with patch("struckdown.llm.structured_chat", side_effect=mock_chat):
            return await complete_batch_async(
                "greet {{name}} [[reply]]",
                contexts,
                model=LLM(), credentials=_DUMMY_CREDS,
                on_complete=lambda idx, res: completions.append((idx, res)),
            )

    asyncio.run(run())

    indices = sorted(idx for idx, _ in completions)
    assert indices == [0, 1, 2]
    for _, res in completions:
        assert isinstance(res, StruckdownResult)


def test_on_complete_called_for_errors_too():
    """on_complete should fire even when a context raises."""
    mock_chat, _ = _make_mock_chat(fail_for_contexts={"b"})
    contexts = [{"name": "a"}, {"name": "b"}]
    completions = []

    async def run():
        with patch("struckdown.llm.structured_chat", side_effect=mock_chat):
            return await complete_batch_async(
                "greet {{name}} [[reply]]",
                contexts,
                model=LLM(), credentials=_DUMMY_CREDS,
                on_complete=lambda idx, res: completions.append((idx, type(res))),
            )

    asyncio.run(run())

    completions.sort(key=lambda x: x[0])
    assert completions[0] == (0, StruckdownResult)
    assert completions[1] == (1, ValueError)


# -- concurrency control ------------------------------------------------------


def test_max_concurrent_limits_parallelism():
    """With max_concurrent=1, contexts should run one at a time."""
    from struckdown import _complete_single_async

    timestamps = {}
    mock_chat, _ = _make_mock_chat()

    async def recording_complete_async(
        multipart_prompt, context, model=None, credentials=None, **kw
    ):
        name = context["name"]
        timestamps[name] = {"start": time.monotonic()}
        await asyncio.sleep(0.05)
        with patch("struckdown.llm.structured_chat", side_effect=mock_chat):
            result = await _complete_single_async(
                multipart_prompt,
                model=model,
                credentials=credentials,
                context=context,
                **kw,
            )
        timestamps[name]["end"] = time.monotonic()
        return result

    contexts = [{"name": "first"}, {"name": "second"}, {"name": "third"}]

    async def run():
        with patch(
            "struckdown._complete_single_async", side_effect=recording_complete_async
        ):
            return await complete_batch_async(
                "greet {{name}} [[reply]]",
                contexts,
                model=LLM(), credentials=_DUMMY_CREDS,
                max_concurrent=1,
            )

    asyncio.run(run())

    # sort by start time and verify no overlap
    ordered = sorted(timestamps.items(), key=lambda x: x[1]["start"])
    for i in range(len(ordered) - 1):
        earlier = ordered[i][1]
        later = ordered[i + 1][1]
        assert earlier["end"] <= later["start"] + 0.01, (
            f"{ordered[i][0]} ended at {earlier['end']:.3f} but "
            f"{ordered[i + 1][0]} started at {later['start']:.3f}"
        )


# -- empty input --------------------------------------------------------------


def test_empty_contexts_returns_empty_list():
    async def run():
        return await complete_batch_async("hello [[reply]]", [], model=LLM(), credentials=_DUMMY_CREDS)

    results = asyncio.run(run())
    assert results == []


# -- kwargs forwarding --------------------------------------------------------


def test_kwargs_forwarded_to_internal_processor():
    """Extra kwargs like extra_kwargs should reach the internal processor."""
    received_kwargs = {}

    async def spy_complete_async(
        multipart_prompt,
        context,
        model=None,
        credentials=None,
        extra_kwargs=None,
        **kwargs,
    ):
        received_kwargs["multipart_prompt"] = multipart_prompt
        received_kwargs["context"] = context
        received_kwargs["extra_kwargs"] = extra_kwargs
        r = StruckdownResult()
        r["reply"] = SlotResult(name="reply", output="ok", prompt="")
        return r

    async def run():
        with patch("struckdown._api._complete_single_async", side_effect=spy_complete_async):
            return await complete_batch_async(
                "hello [[reply]]",
                [{"name": "test"}],
                model=LLM(), credentials=_DUMMY_CREDS,
                extra_kwargs={"temperature": 0.5},
            )

    asyncio.run(run())

    assert received_kwargs["extra_kwargs"] == {"temperature": 0.5}
    assert received_kwargs["context"] == {"name": "test"}
    assert received_kwargs["multipart_prompt"] == "hello [[reply]]"


# -- sync wrapper -------------------------------------------------------------


def test_complete_batch_sync():
    """The sync complete_batch should produce the same results."""
    mock_chat, _ = _make_mock_chat()
    contexts = [{"name": "x"}, {"name": "y"}]

    with patch("struckdown.llm.structured_chat", side_effect=mock_chat):
        results = complete_batch(
            "greet {{name}} [[reply]]",
            contexts,
            model=LLM(), credentials=_DUMMY_CREDS,
        )

    assert len(results) == 2
    assert isinstance(results[0], StruckdownResult)
    assert isinstance(results[1], StruckdownResult)
    assert "x" in results[0].response
    assert "y" in results[1].response


def test_complete_rejects_list():
    with pytest.raises(TypeError, match="complete_batch"):
        complete("hello [[reply]]", [{"name": "x"}], model=LLM(), credentials=_DUMMY_CREDS)
