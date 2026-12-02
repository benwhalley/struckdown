"""T4: an included file's frontmatter is removed before it is inlined.

``fm_main.sd`` includes ``fm_partial.sd``, which includes ``fm_nested.sd``; both partials have
frontmatter. Without their blocks they are exactly ``main.sd`` and ``partial.sd``.
"""

from struckdown.parsing import parse_syntax, resolve_includes
from struckdown.tests import frontmatter_corpus as corpus

FIXTURES = corpus.FIXTURES
CONTEXT = {"course": "PSYC525", "essay": "Owls are birds."}


def test_included_blocks_are_not_inlined():
    with_blocks = resolve_includes((FIXTURES / "fm_main.sd").read_text(), FIXTURES, [])
    without = resolve_includes((FIXTURES / "main.sd").read_text(), FIXTURES, [])
    assert with_blocks == without
    assert "---" not in with_blocks
    assert "assesses" not in with_blocks


def test_nested_includes_send_the_same_messages():
    def sent(name: str) -> dict:
        path = FIXTURES / name
        return corpus.run_template(path.read_text(), path, context=CONTEXT)

    plain = sent("main.sd")
    assert plain["calls"]
    assert sent("fm_main.sd") == plain


def test_an_included_files_slots_are_parsed_without_its_block():
    text = resolve_includes((FIXTURES / "fm_main.sd").read_text(), FIXTURES, [])
    keys = [key for segment in parse_syntax(text) for key in segment]
    assert keys == ["grade", "reason"]


def test_an_included_files_metadata_is_not_in_result_meta():
    import struckdown as sd

    path = FIXTURES / "fm_main.sd"
    top = "---\nname: top\n---\n"
    with corpus.recording([]), sd.no_cache():
        bare = sd.complete(
            path.read_text(),
            CONTEXT,
            model=sd.LLM(model_name="test"),
            credentials=corpus.CREDS,
            template_path=path,
        )
        framed = sd.complete(
            top + path.read_text(),
            CONTEXT,
            model=sd.LLM(model_name="test"),
            credentials=corpus.CREDS,
            template_path=path,
        )
    assert bare.meta == {}
    assert framed.meta == {"name": "top"}
    assert bare.output_keys is None and framed.output_keys is None
