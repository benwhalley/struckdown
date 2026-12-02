"""T1: templates without frontmatter compile and send exactly what they did before.

The baseline (``snapshots/compile_baseline.json``) was recorded before frontmatter existed;
see ``frontmatter_corpus``. Never regenerate it to make this test pass.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from struckdown.tests import frontmatter_corpus as corpus

BASELINE = corpus.load_baseline()


@pytest.fixture(scope="module")
def replayed(tmp_path_factory) -> dict:
    baseline = tmp_path_factory.mktemp("corpus") / "baseline.json"
    out = baseline.with_name("now.json")
    baseline.write_text(json.dumps(BASELINE), encoding="utf-8")
    subprocess.run(
        [sys.executable, "-m", "struckdown.tests.frontmatter_corpus", "replay", baseline, out],
        check=True,
        cwd=corpus.ROOT,
        capture_output=True,
    )
    return json.loads(Path(out).read_text(encoding="utf-8"))


def test_the_corpus_is_not_empty():
    assert len(BASELINE) > 300
    assert sum(bool(e["run"]["calls"]) for e in BASELINE.values()) > 250


def test_the_example_files_are_unchanged():
    for entry in BASELINE.values():
        if entry["path"]:
            assert corpus.stored_path(entry).read_text(encoding="utf-8") == entry["text"]


@pytest.mark.parametrize("part", ["compile", "parse", "run"])
def test_every_template_matches_the_baseline(replayed, part):
    changed = [key for key, entry in BASELINE.items() if replayed[key][part] != entry[part]]
    assert not changed, f"{len(changed)} templates changed their {part}: {changed[:10]}"


def test_split_frontmatter_is_identity_on_the_corpus():
    from struckdown.frontmatter import split_frontmatter

    for key, entry in BASELINE.items():
        fm = split_frontmatter(entry["text"])
        assert fm.body is entry["text"], key
        assert fm.meta == {}, key
        assert fm.body_line_offset == 0, key
