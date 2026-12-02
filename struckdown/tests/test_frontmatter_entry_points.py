"""T3: a frontmatter block of host keys changes nothing a run sends, through any entry point.

Each feature template (plain, ``<system>`` straight after the block, ``<header>``,
``<checkpoint>``, ``<include>``, an action, ``[[halt]]``, ``stop_at``, tools, ``<together>``,
slot options) is run as it is and with a block added in front, and what reaches the model
must be identical. The as-it-is runs are also pinned to the pre-frontmatter baseline by T1.
"""

from pathlib import Path

import pytest

from struckdown.tests import frontmatter_corpus as corpus

HOST_BLOCK = (
    "---\nname: feature\ndescription: a host-keys-only block\nassesses: quality\n"
    "inputs: [essay]\napplies_when: always\n---\n"
)


def run(name: str, entry: str, block: str = "") -> dict:
    spec = corpus.FEATURES[name]
    path = spec.get("path")
    text = Path(path).read_text(encoding="utf-8") if path else spec["text"]
    kwargs = {k: v for k, v in spec.items() if k not in ("text", "path")}
    return corpus.run_template(block + text, Path(path) if path else None, entry=entry, **kwargs)


@pytest.mark.parametrize("entry", corpus.ENTRY_POINTS)
@pytest.mark.parametrize("name", list(corpus.FEATURES))
def test_host_keys_change_nothing_sent(name, entry):
    plain = run(name, entry)
    with_block = run(name, entry, HOST_BLOCK)
    assert plain["calls"], "the feature template made no model call"
    assert with_block == plain


@pytest.mark.parametrize("name", list(corpus.FEATURES))
def test_a_crlf_block_with_a_bom_changes_nothing_sent(name):
    block = "﻿" + HOST_BLOCK.replace("\n", "\r\n")
    assert run(name, "complete", block) == run(name, "complete")


def test_the_block_text_never_reaches_the_model():
    sent = str(run("system", "complete", HOST_BLOCK)["calls"])
    assert "assesses" not in sent
    assert "applies_when" not in sent
