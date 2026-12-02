"""A corpus of templates and what each one compiles to and sends, for identity checks.

For every template the record holds:

- ``compile``: ``split_by_checkpoint(resolve_includes(text))``;
- ``parse``: the ``parse_syntax`` structure (segment slot keys, types and options);
- ``run``: the messages and model settings a dry run sends to a recording model, and the
  slot outputs it produces.

The corpus is every ``.sd`` file under ``examples/`` plus the inline templates gathered from
the existing tests (frozen into the snapshot, so later edits to the tests don't move it).
``STRUCKDOWN_CORPUS=path:path`` adds downstream folders of ``.sd`` files when building a local
baseline; those aren't committed.

Build the committed baseline (only ever from code that predates frontmatter)::

    uv run python -m struckdown.tests.frontmatter_corpus build \
        struckdown/tests/snapshots/compile_baseline.json

Point the identity test at a local baseline with ``STRUCKDOWN_CORPUS_BASELINE=file.json``.
"""

import ast
import asyncio
import hashlib
import json
import os
import re
import socket
import sys
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

from pydantic_ai.models.test import TestModel

import struckdown as sd
from struckdown.parsing import parse_syntax, resolve_includes, split_by_checkpoint

ROOT = Path(__file__).resolve().parents[2]
TESTS = Path(__file__).resolve().parent
SNAPSHOT = TESTS / "snapshots" / "compile_baseline.json"

CREDS = sd.LLMCredentials(api_key="test")

_ADDRESS = re.compile(r"0x[0-9a-fA-F]+")
_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?([+-]\d{2}:?\d{2}|Z)?")
_TMP = re.compile(r"/(?:private/)?(?:var|tmp)/[^\s'\"]+")


_EXPECTED = re.compile(r"((?:\n\t\* [^\n]+)+)")


def _sorted_expected(match: re.Match) -> str:
    # Lark lists the tokens it expected in set order, which varies between processes
    return "\n".join(sorted(match.group(1).split("\n")))


def normalise(text: str) -> str:
    """Strip what changes between runs: addresses, clock times, temp paths, set order."""
    text = _TMP.sub("<tmp>", _TIMESTAMP.sub("<time>", _ADDRESS.sub("0x?", text)))
    return _EXPECTED.sub(_sorted_expected, text)


def _jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, default=lambda v: normalise(repr(v)), sort_keys=True))


# --- gathering ---------------------------------------------------------------------------


def inline_templates() -> list[str]:
    """String constants in the existing tests that look like templates."""
    found = {
        node.value
        for path in sorted(TESTS.glob("test_*.py"))
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and "[[" in node.value
        and "]]" in node.value
    }
    return sorted(found)


_SKIP_DIRS = {".venv", "node_modules", ".claude", "site-packages", ".git"}


def file_templates(folders: list[Path]) -> list[tuple[str, Path]]:
    return [
        (str(path.relative_to(folder.parent)), path)
        for folder in folders
        for path in sorted(folder.rglob("*.sd"))
        if path.is_file() and not _SKIP_DIRS & set(path.relative_to(folder).parts)
    ]


def corpus_folders() -> list[Path]:
    extra = [Path(p).expanduser() for p in os.environ.get("STRUCKDOWN_CORPUS", "").split(":") if p]
    return [ROOT / "examples", *extra]


# --- recording ---------------------------------------------------------------------------


class _Recorder(TestModel):
    """TestModel that notes the model name, messages and settings of every request."""

    def __init__(self, model_name: str, sink: list, **kw):
        super().__init__(**kw)
        self._asked_for = model_name
        self._sink = sink

    def _note(self, messages, settings, params):
        self._sink.append(
            {
                "model": self._asked_for,
                "messages": [_message(m) for m in messages],
                "settings": _jsonable(dict(settings or {})),
                "output_mode": params.output_mode,
                "output_tools": [_tool(t) for t in params.output_tools],
                "function_tools": [_tool(t) for t in params.function_tools],
                "thinking": _jsonable(params.thinking),
            }
        )

    async def request(self, messages, model_settings, model_request_parameters):
        self._note(messages, model_settings, model_request_parameters)
        return await super().request(messages, model_settings, model_request_parameters)

    @asynccontextmanager
    async def request_stream(self, messages, model_settings, model_request_parameters, *a, **kw):
        self._note(messages, model_settings, model_request_parameters)
        async with super().request_stream(
            messages, model_settings, model_request_parameters, *a, **kw
        ) as response:
            yield response


def _tool(tool) -> dict:
    schema = json.dumps(tool.parameters_json_schema, sort_keys=True)
    return {"name": tool.name, "schema": hashlib.md5(schema.encode()).hexdigest()}


def _content(content) -> Any:
    if isinstance(content, str):
        return normalise(content)
    if isinstance(content, (list, tuple)):
        return [_content(c) for c in content]
    data = getattr(content, "data", None)
    if isinstance(data, bytes):
        return {"binary": hashlib.md5(data).hexdigest(), "media_type": content.media_type}
    return _jsonable(content)


def _part(part) -> dict:
    out = {"kind": part.part_kind}
    for field in ("content", "tool_name", "args"):
        if hasattr(part, field):
            out[field] = _content(getattr(part, field))
    return out


def _message(message) -> dict:
    out = {"kind": message.kind, "parts": [_part(p) for p in message.parts]}
    if getattr(message, "instructions", None):
        out["instructions"] = normalise(message.instructions)
    return out


@contextmanager
def no_network():
    def refuse(*_a, **_k):
        raise OSError("network disabled for the corpus run")

    # ddgs talks HTTP from native code, past the socket module
    with (
        patch.object(socket.socket, "connect", refuse),
        patch.object(socket, "create_connection", refuse),
        patch.object(socket, "getaddrinfo", refuse),
        patch("struckdown.actions.search.DDGS", refuse),
    ):
        yield


@contextmanager
def recording(sink: list):
    """Every model a run asks for is a recorder writing to ``sink``."""
    with patch.object(
        sd.LLM, "get_pydantic_model", lambda self, creds=None: _Recorder(self.model_name, sink)
    ):
        yield


def _error(exc: BaseException) -> str:
    return normalise(f"{type(exc).__name__}: {exc}")


def _canonical(calls: list) -> list:
    # parallel segments make request order nondeterministic
    return sorted(calls, key=lambda c: json.dumps(c, sort_keys=True))


def record_compile(text: str, template_path: Path | None = None) -> Any:
    base = template_path.parent if template_path else None
    try:
        return [list(s) for s in split_by_checkpoint(resolve_includes(text, base, []))]
    except Exception as exc:  # noqa: BLE001 -- the error is the record
        return {"error": _error(exc)}


def _slot(part) -> dict:
    return {
        "key": part.key,
        "return_type": getattr(part.return_type, "__name__", repr(part.return_type)),
        "action_type": part.action_type,
        "options": [normalise(repr(o)) for o in (part.options or [])],
        "llm_kwargs": _jsonable(part.llm_kwargs),
        "quantifier": _jsonable(part.quantifier),
        "line_number": part.line_number,
        "together_group": part.together_group,
        "block": part.block,
        "is_function": part.is_function,
        "text": normalise(part.text),
        "system_message": normalise(part.system_message),
        "header_message": normalise(part.header_message),
    }


def record_parse(text: str) -> Any:
    try:
        return [[_slot(part) for part in segment.values()] for segment in parse_syntax(text)]
    except Exception as exc:  # noqa: BLE001 -- the error is the record
        return {"error": _error(exc)}


def run_template(
    text: str,
    template_path: Path | None = None,
    *,
    entry: str = "complete",
    context: dict | None = None,
    **kwargs,
) -> dict:
    """Dry-run ``text`` through one public entry point; what was sent and what came back."""
    sink: list = []
    context = context or {}
    common: dict = dict(  # noqa: C408
        model=sd.LLM(model_name="test"), credentials=CREDS, template_path=template_path
    )
    common.update(kwargs)
    if "tools" in common:
        common["tools"] = [TOOLS[name] for name in common["tools"]]
    outputs: Any = None
    trace: list | None = None
    with sd.no_cache(), no_network(), recording(sink):
        try:
            if entry == "complete":
                result = sd.complete(text, context, **common)
            elif entry == "complete_async":
                result = asyncio.run(sd.complete_async(text, context, **common))
            elif entry == "complete_batch":
                [result] = sd.complete_batch(text, [context], **common)
                if isinstance(result, Exception):
                    raise result
            elif entry in ("complete_incremental", "complete_incremental_stream"):
                events = (
                    list(sd.complete_incremental(text, context=context, **common))
                    if entry == "complete_incremental"
                    else asyncio.run(_collect(text, context, common))
                )
                trace = [[e.type, getattr(e, "slot_key", None)] for e in events]
                errors = [e.error_message for e in events if e.type == "error"]
                if errors:
                    raise RuntimeError(errors[0])
                result = events[-1].result
            else:
                raise ValueError(entry)
            outputs = {k: normalise(str(v.output)) for k, v in result.results.items()}
        except BaseException as exc:
            if isinstance(exc, KeyboardInterrupt):
                raise
            outputs = {"error": _error(exc)}
    run = {"calls": _canonical(sink), "outputs": outputs}
    return run if trace is None else {**run, "events": trace}


async def _collect(text: str, context: dict, common: dict) -> list:
    return [
        e async for e in sd.complete_incremental_async(text, context=context, stream=True, **common)
    ]


def lookup_module(code: str) -> str:
    """Look up a module by its code."""
    return f"{code}: Cognition, 20 credits"


TOOLS = {"lookup_module": lookup_module}

FIXTURES = TESTS / "fixtures" / "frontmatter"

# T3: one template per feature, run through every public entry point
ENTRY_POINTS = (
    "complete",
    "complete_async",
    "complete_batch",
    "complete_incremental",
    "complete_incremental_stream",
)

FEATURES: dict[str, dict] = {
    "plain": {"text": "Tell me a joke about {{topic}}. [[joke]]", "context": {"topic": "owls"}},
    "system": {"text": "<system>Be brief.</system>\n\nSay hello to {{name}}. [[greeting]]"},
    "header": {
        "text": "<header>Case notes: {{notes}}</header>\n\nSummarise. [[summary]]\n\n"
        "Is it urgent? [[bool:urgent]]",
        "context": {"notes": "fell over"},
    },
    "checkpoint": {
        "text": "Pick a colour. [[pick:colour|red,green,blue]]\n\n<checkpoint>\n\n"
        "Name a fruit that is {{colour}}. [[fruit]]\n\nHow many? [[int:count]]"
    },
    "include": {"path": str(FIXTURES / "main.sd"), "context": {"course": "PSYC525"}},
    "action": {"text": "[[@set:topic|value=owls]]\n\nWrite about {{topic}}. [[essay]]"},
    "halt": {
        "text": "Is this message abusive? {{message}} [[halt:abuse]]\n\nReply. [[reply]]",
        "context": {"message": "hello"},
    },
    "stop_at": {
        "text": "First [[a]]\n\nSecond [[b]]\n\n<checkpoint>\n\nThird [[c]]",
        "stop_at": "b",
    },
    "tools": {
        "text": "Which module is PSY525? [[answer|use_tools=true, max_iter=2]]",
        "tools": ["lookup_module"],
    },
    "together": {
        "text": "Read this: {{essay}}\n\n<together>\nTone? [[pick:tone|warm,cold]]\n\n"
        "Length? [[int:words]]\n\nTitle? [[title]]\n</together>\n\nNow sum up. [[summary]]",
        "context": {"essay": "Owls are birds."},
    },
    "options": {
        "text": "Think hard. [[think:plan|temperature=0.3, max_tokens=50]]\n\n"
        "Choose. [[pick:choice|a,b,thinking=low]]\n\nWrite. [[poem:verse]]"
    },
}


def feature_entries() -> list[dict]:
    def entry(name: str, spec: dict, entry_point: str) -> dict:
        kwargs = {k: v for k, v in spec.items() if k not in ("text", "path")}
        path = spec.get("path")
        text = Path(path).read_text(encoding="utf-8") if path else spec["text"]
        return {
            "id": f"feature:{name}:{entry_point}",
            "path": path,
            "text": text,
            "entry": entry_point,
            "kwargs": kwargs,
        }

    return [entry(n, spec, e) for n, spec in FEATURES.items() for e in ENTRY_POINTS]


def record(
    text: str,
    template_path: Path | None = None,
    entry: str = "complete",
    kwargs: dict | None = None,
) -> dict:
    return {
        "compile": record_compile(text, template_path),
        "parse": record_parse(text),
        "run": run_template(text, template_path, entry=entry, **(kwargs or {})),
    }


def corpus_entries() -> list[dict]:
    """The corpus as it stands: example files, extra folders, inline test templates."""
    files = [
        {"id": f"file:{name}", "path": str(path), "text": path.read_text(encoding="utf-8")}
        for name, path in file_templates(corpus_folders())
    ]
    inline = [
        {"id": f"inline:{hashlib.md5(t.encode()).hexdigest()[:12]}", "path": None, "text": t}
        for t in inline_templates()
    ]
    return files + inline + feature_entries()


def stored_path(entry: dict) -> Path | None:
    """Committed paths are relative to the repo root; local extras stay absolute."""
    if entry["path"] is None:
        return None
    path = Path(entry["path"])
    return path if path.is_absolute() else ROOT / path


def build(entries: list[dict]) -> dict:
    def relative(path: str | None) -> str | None:
        if path is None:
            return None
        p = Path(path)
        return str(p.relative_to(ROOT)) if ROOT in p.parents else str(p)

    return {
        e["id"]: {
            "path": relative(e["path"]),
            "text": e["text"],
            "entry": e.get("entry", "complete"),
            "kwargs": e.get("kwargs", {}),
            **record(
                e["text"],
                Path(e["path"]) if e["path"] else None,
                e.get("entry", "complete"),
                e.get("kwargs"),
            ),
        }
        for e in entries
    }


def load_baseline() -> dict:
    path = Path(os.environ.get("STRUCKDOWN_CORPUS_BASELINE", SNAPSHOT))
    return json.loads(path.read_text(encoding="utf-8"))


def replay(baseline: dict) -> dict:
    """Record the baseline's own entries again, with the code as it is now."""
    return build(
        [
            {**e, "id": key, "path": str(stored_path(e)) if e["path"] else None}
            for key, e in baseline.items()
        ]
    )


def _write(snapshot: dict, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(snapshot, indent=1, sort_keys=True, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    # build OUT: gather the corpus and record it. replay BASELINE OUT: record BASELINE's
    # entries again. Run in a fresh interpreter, so types and actions that tests register
    # at import don't change what a template means.
    import logging
    import warnings

    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    command, *paths = sys.argv[1:]
    if command == "build":
        snapshot = build(corpus_entries())
    else:
        snapshot = replay(json.loads(Path(paths.pop(0)).read_text(encoding="utf-8")))
    _write(snapshot, Path(paths[0]))
    print(f"{len(snapshot)} templates -> {paths[0]}")


# --- for behaviour tests: a recorder that gives chosen answers -----------------------------


class _Answering(_Recorder):
    """A recorder whose answers are chosen by the fields the requested output has."""

    def __init__(self, model_name: str, sink: list, answers: dict):
        super().__init__(model_name, sink)
        self._answers = answers

    def _choose(self, params) -> None:
        tools = params.output_tools
        fields = tools[0].parameters_json_schema.get("properties", {}) if tools else {}
        self.custom_output_args = {k: v for k, v in self._answers.items() if k in fields} or None

    async def request(self, messages, model_settings, model_request_parameters):
        self._choose(model_request_parameters)
        return await super().request(messages, model_settings, model_request_parameters)

    @asynccontextmanager
    async def request_stream(self, messages, model_settings, model_request_parameters, *a, **kw):
        self._choose(model_request_parameters)
        async with super().request_stream(
            messages, model_settings, model_request_parameters, *a, **kw
        ) as response:
            yield response


@contextmanager
def answering(sink: list, **answers):
    """Like ``recording``, answering each output field named in ``answers`` with its value."""
    with (
        sd.no_cache(),
        no_network(),
        patch.object(
            sd.LLM,
            "get_pydantic_model",
            lambda self, creds=None: _Answering(self.model_name, sink, answers),
        ),
    ):
        yield
