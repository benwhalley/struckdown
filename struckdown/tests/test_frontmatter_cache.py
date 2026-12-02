"""T7: frontmatter and the response cache.

``returns``, ``excludes`` and host keys don't change what is sent, so they don't change the
cache key: changing only them costs no new call. Slot defaults change the call's settings, so
they change the key exactly as the same option written on the slot does. A ``context`` default
changes it only through the text it renders to.
"""

from unittest.mock import patch

import pytest
from joblib import Memory

import struckdown as sd
from struckdown import llm as llm_module
from struckdown.tests import frontmatter_corpus as corpus

MODEL = sd.LLM(model_name="test")
BODY = "Name a colour. [[colour]]\n\nWhy that one? [[why]]"


@pytest.fixture
def calls(tmp_path):
    """Run templates against a fresh on-disk cache; return the model calls each one made."""
    memory = Memory(location=str(tmp_path), verbose=0)
    cached = memory.cache(ignore=["return_type", "llm", "credentials", "strict_params"])(
        llm_module._call_llm_cached.func
    )

    def run(text: str, context: dict | None = None) -> int:
        sink: list = []
        with corpus.recording(sink), corpus.no_network():
            sd.complete(text, context or {}, model=MODEL, credentials=corpus.CREDS)
        return len(sink)

    with patch.object(llm_module, "_call_llm_cached", cached):
        yield run


def test_outputs_and_host_keys_share_the_cached_response(calls):
    assert calls(BODY) == 2
    assert calls(f"---\nreturns: [colour]\n---\n{BODY}") == 0
    assert calls(f"---\nexcludes: [why]\nname: x\nassesses: taste\n---\n{BODY}") == 0
    assert calls(f"---\ndescription: another host's key\n---\n\n{BODY}") == 0


def test_a_slot_default_changes_the_key_as_the_slot_option_does(calls):
    assert calls(BODY) == 2
    assert calls(f"---\ntemperature: 0.3\n---\n{BODY}") == 2
    written = BODY.replace("[[colour]]", "[[colour|temperature=0.3]]").replace(
        "[[why]]", "[[why|temperature=0.3]]"
    )
    assert calls(written) == 0
    assert calls(f"---\ntemperature:\n  respond: 0.3\nreturns: [why]\n---\n{BODY}") == 0
    assert calls(f"---\nseed: 4\n---\n{BODY}") == 2


def test_a_context_default_changes_the_key_only_through_its_text(calls):
    text = "Name a {{kind}} colour. [[colour]]"
    assert calls(f"---\ncontext:\n  kind: warm\n---\n{text}") == 1
    assert calls(text, {"kind": "warm"}) == 0
    assert calls(f"---\ncontext:\n  kind: cool\n---\n{text}") == 1
    assert calls(f"---\ncontext:\n  kind: cool\n  unused: [1, 2]\n---\n{text}") == 0
