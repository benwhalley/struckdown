"""YAML frontmatter for struckdown templates.

A template may open with a YAML block between two ``---`` lines. It is removed before Lark or
Jinja see the text: struckdown reads a few keys from it (see ``STRUCKDOWN_KEYS``) and passes the
rest through for the host. See ``docs/reference/frontmatter.md``.
"""

import difflib
import logging
import re
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import yaml
from yaml.constructor import ConstructorError

from .parsing import TemplateSyntaxError

logger = logging.getLogger(__name__)

BOM = "﻿"
OPENING = "---"
CLOSING = ("---", "...")

OUTPUT_KEYS = ("returns", "excludes")
DEFAULT_KEYS = ("thinking", "model", "temperature", "max_tokens", "seed", "mode")
STRUCKDOWN_KEYS = (*OUTPUT_KEYS, *DEFAULT_KEYS, "context")
RESERVED_KEYS = ("name", "description", "version")


# --- the loader --------------------------------------------------------------------------

_BOOL = "tag:yaml.org,2002:bool"
_TIMESTAMP = "tag:yaml.org,2002:timestamp"
_MERGE = "tag:yaml.org,2002:merge"


class DuplicateKeyError(ConstructorError):
    """A mapping in the frontmatter names the same key twice."""


class FrontmatterLoader(yaml.SafeLoader):
    """SafeLoader with YAML 1.2 booleans, no dates, and no duplicate keys.

    ``off``, ``on``, ``yes`` and ``no`` stay strings, so ``thinking: off`` and ``tone: no`` mean
    what they say; ``2026-12-02`` stays a string, so ``meta`` survives a JSON round trip; and
    a key given twice is an error rather than silently keeping the last.
    """

    def construct_mapping(self, node, deep=False):
        if isinstance(node, yaml.MappingNode):
            seen: list = []  # a list, so an unhashable key reaches PyYAML's own error
            for key_node, _ in node.value:
                if key_node.tag == _MERGE:
                    continue
                key = self.construct_object(key_node, deep=True)
                if key in seen:
                    raise DuplicateKeyError(
                        "while constructing a mapping",
                        node.start_mark,
                        f"found duplicate key {key!r}",
                        key_node.start_mark,
                    )
                seen.append(key)
        return super().construct_mapping(node, deep=deep)


# The resolver table is a class attribute shared by every loader: copy it before changing it,
# or types/*.yaml would lose their dates and yes/no booleans too.
FrontmatterLoader.yaml_implicit_resolvers = {
    first: [(tag, regexp) for tag, regexp in resolvers if tag not in (_BOOL, _TIMESTAMP)]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
FrontmatterLoader.add_implicit_resolver(
    _BOOL, re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF")
)


# --- splitting ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Frontmatter:
    meta: dict[str, Any] = field(default_factory=dict)  # {} when absent
    body: str = ""  # the template without the block
    body_line_offset: int = 0  # lines removed, for error messages


def _line(raw: str) -> str:
    return raw.removesuffix("\r")


def _yaml_problem(exc: yaml.YAMLError) -> str:
    """A YAML error as one line, with its line number counted in the template file."""
    mark = getattr(exc, "problem_mark", None)
    problem = getattr(exc, "problem", None) or str(exc)
    where = f" (line {mark.line + 2})" if mark is not None else ""
    return f"{problem}{where}"


def _doubtful(text: str, reason: str, strict: bool) -> Frontmatter:
    """A leading ``---`` that may just be a Markdown rule: leave the text, or raise."""
    if strict:
        raise TemplateSyntaxError(f"Frontmatter: {reason}")
    logger.warning(f"Template starts with '---' but it isn't frontmatter ({reason}); sent as text")
    return Frontmatter(meta={}, body=text, body_line_offset=0)


def split_frontmatter(text: str, strict: bool = False) -> Frontmatter:
    """Split a template's YAML frontmatter from its body.

    Frontmatter is recognised only when the first line (after an optional BOM) is exactly
    ``---``; it ends at the next line that is exactly ``---`` or ``...``. With none, ``meta``
    is ``{}`` and ``body`` is ``text`` itself, untouched.

    A block with no closing line, YAML that doesn't parse, or YAML that isn't a mapping may be a
    Markdown rule: by default the text is left as it is and a warning logged; with
    ``strict=True`` each raises ``TemplateSyntaxError``. A duplicate key raises either way.
    """
    absent = Frontmatter(meta={}, body=text, body_line_offset=0)
    lines = text.removeprefix(BOM).split("\n")
    if _line(lines[0]) != OPENING:
        return absent

    closing = next((i for i, raw in enumerate(lines[1:], 1) if _line(raw) in CLOSING), None)
    if closing is None:
        return _doubtful(text, "no closing '---' line", strict)

    try:
        meta = yaml.load("\n".join(lines[1:closing]), Loader=FrontmatterLoader)
    except DuplicateKeyError as exc:
        raise TemplateSyntaxError(f"Frontmatter: {_yaml_problem(exc)}") from None
    except yaml.YAMLError as exc:
        return _doubtful(text, f"invalid YAML: {_yaml_problem(exc)}", strict)

    meta = {} if meta is None else meta
    if not isinstance(meta, dict):
        return _doubtful(text, f"YAML is a {type(meta).__name__}, not a mapping", strict)

    warn_near_misses(meta)
    return Frontmatter(
        meta=meta, body="\n".join(lines[closing + 1 :]), body_line_offset=closing + 1
    )


# --- keys --------------------------------------------------------------------------------


def near_misses(meta: dict) -> dict[str, str]:
    """Keys struckdown doesn't read that look like a misspelling of one it does."""
    known = (*STRUCKDOWN_KEYS, *RESERVED_KEYS)
    return {
        key: match[0]
        for key in meta
        if isinstance(key, str) and key not in known
        for match in [difflib.get_close_matches(key, known, n=1, cutoff=0.8)]
        if match
    }


def warn_near_misses(meta: dict) -> None:
    for key, known in near_misses(meta).items():
        logger.warning(f"Frontmatter: unknown key `{key}`: did you mean `{known}`?")


def read_keys(meta: dict) -> list[str]:
    """The keys in ``meta`` that struckdown reads."""
    return [k for k in meta if k in STRUCKDOWN_KEYS]


def passed_through(meta: dict) -> list[str]:
    """The keys in ``meta`` left for the host."""
    return [k for k in meta if k not in STRUCKDOWN_KEYS]


# --- outputs: returns / excludes ----------------------------------------------------------


def _slot_list(meta: dict, key: str) -> list[str]:
    value = meta[key]
    if not (isinstance(value, list) and all(isinstance(v, str) for v in value)):
        raise TemplateSyntaxError(
            f"Frontmatter: `{key}` must be a list of slot names, such as [{key[:-1]}_a], "
            f"got {value!r}"
        )
    return list(dict.fromkeys(value))


def validate_outputs_meta(meta: dict, slot_names: list[str]) -> None:
    """Raise ``TemplateSyntaxError`` unless ``returns`` / ``excludes`` are usable.

    ``slot_names`` are the template's slots, after includes are resolved.
    """
    given = [k for k in OUTPUT_KEYS if k in meta]
    if len(given) == 2:
        raise TemplateSyntaxError("Frontmatter: give `returns` or `excludes`, not both")
    for key in given:
        unknown = [n for n in _slot_list(meta, key) if n not in slot_names]
        if unknown:
            raise TemplateSyntaxError(
                f"Frontmatter: `{key}` names {', '.join(unknown)}, which "
                f"{'is not a slot' if len(unknown) == 1 else 'are not slots'} in the template "
                f"(slots: {', '.join(slot_names) or 'none'})"
            )


def output_keys(meta: dict, slot_names: list[str]) -> list[str] | None:
    """The slots that are the template's outputs, or None when every slot is.

    ``returns: [a, b]`` gives ``[a, b]``; ``excludes: [a]`` gives every other slot, in template
    order. Validated first (see ``validate_outputs_meta``).
    """
    validate_outputs_meta(meta, slot_names)
    if "returns" in meta:
        return _slot_list(meta, "returns")
    if "excludes" in meta:
        excluded = _slot_list(meta, "excludes")
        return [n for n in slot_names if n not in excluded]
    return None


# --- slot defaults: thinking, model, temperature, max_tokens, seed, mode -----------------

ALL_SLOTS = "all"
# filled into a slot's own options, where routing reads them; they override the run's model
ROUTING_KEYS = ("model", "mode")
# go in under the caller's extra_kwargs, so the caller can override them
SETTING_KEYS = ("thinking", "temperature", "max_tokens", "seed")


def _registered(name: str):
    from .response_types import ResponseTypes

    return ResponseTypes.get(name)


def _check_value(key: str, where: str, value: Any) -> Any:
    """One default, validated as the same option on a slot would be; the value to use."""
    from pydantic import ValidationError

    from .return_type_models import LLMConfig

    try:
        return getattr(LLMConfig.model_validate({key: value}, strict=False), key)
    except ValidationError as exc:
        reason = exc.errors()[0]["msg"] if exc.errors() else str(exc)
        raise TemplateSyntaxError(
            f"Frontmatter: `{key}` for {where} can't be {value!r}: {reason}"
        ) from None


def _defaults_table(meta: dict) -> dict[str, dict[str, Any]]:
    """The slot defaults in ``meta``, validated: ``{key: {"all" | type name: value}}``.

    A scalar is the default for all slots; a mapping is keyed by slot type, with ``all`` as
    the catch-all. A key, or a type, whose value is None is absent.
    """
    table: dict[str, dict[str, Any]] = {}
    for key in DEFAULT_KEYS:
        value = meta.get(key)
        if value is None:
            continue
        by_type = value if isinstance(value, dict) else {ALL_SLOTS: value}
        unknown = [t for t in by_type if t != ALL_SLOTS and _registered(str(t)) is None]
        if unknown:
            raise TemplateSyntaxError(
                f"Frontmatter: `{key}` is keyed by slot type, and {', '.join(map(str, unknown))} "
                f"{'is not a registered type' if len(unknown) == 1 else 'are not registered types'}"
                f" (use `{ALL_SLOTS}` for every slot)"
            )
        types = [t for t in by_type if t != ALL_SLOTS and by_type[t] is not None]
        same = [
            (a, b)
            for i, a in enumerate(types)
            for b in types[i + 1 :]
            if _registered(a) is _registered(b)
        ]
        if same:
            a, b = same[0]
            raise TemplateSyntaxError(
                f"Frontmatter: `{key}` gives both `{a}` and `{b}`, which are the same slot type"
            )
        if key == "mode" and by_type.get(ALL_SLOTS) is not None:
            raise TemplateSyntaxError(
                "Frontmatter: `mode` can't be set for all slots, only by type "
                "(mode: {pick: decision}): other types can't run on a decision model"
            )
        table[key] = {
            t: _check_value(key, "all slots" if t == ALL_SLOTS else f"`{t}` slots", v)
            for t, v in by_type.items()
            if v is not None
        }
    return table


def validate_defaults_meta(meta: dict) -> None:
    """Raise ``TemplateSyntaxError`` unless the slot defaults in ``meta`` are usable."""
    _defaults_table(meta)


def _pick(table: dict[str, Any], slot_type: str) -> tuple[Any, bool] | None:
    """(value, from_all) for a slot of ``slot_type``: its type's default over all slots'."""
    rt = _registered(slot_type)
    typed = [v for t, v in table.items() if t != ALL_SLOTS and _registered(t) is rt]
    if typed:
        return typed[0], False
    if ALL_SLOTS in table:
        return table[ALL_SLOTS], True
    return None


def defaults_for(meta: dict, slot_info) -> dict:
    """The frontmatter's defaults for one slot: by type over all slots.

    Actions make no model call and get none. An all-slots ``model`` skips decision slots
    (``decide``, or ``mode=decision`` from the slot or from the frontmatter's ``mode``); a
    by-type ``model`` applies to them.
    """
    from .parsing import get_completion_type

    if not meta:
        return {}
    slot_type = get_completion_type(slot_info)
    if slot_type == "action":
        return {}
    chosen = {
        key: picked
        for key, table in _defaults_table(meta).items()
        if (picked := _pick(table, slot_type)) is not None
    }
    own = slot_info.llm_kwargs or {}
    mode = own.get("mode") or (chosen["mode"][0] if "mode" in chosen else None)
    decision = slot_info.action_type == "decide" or mode == "decision"
    return {
        key: value
        for key, (value, from_all) in chosen.items()
        if not (key == "model" and from_all and decision)
    }


def with_slot_defaults(meta: dict, slot_info):
    """``slot_info`` with the frontmatter's ``model`` and ``mode`` filled into its options,
    where it doesn't set them itself. The other defaults go in at call time, under the
    caller's settings (``segment_processor.slot_call_kwargs``)."""
    defaults = defaults_for(meta, slot_info)
    own = slot_info.llm_kwargs or {}
    fill = {k: defaults[k] for k in ROUTING_KEYS if k in defaults and k not in own}
    if not fill:
        return slot_info
    return slot_info._replace(llm_kwargs={**fill, **own})


def setting_defaults_for(meta: dict, slot_info) -> dict:
    """The defaults that go in under the caller's settings for one slot's call."""
    defaults = defaults_for(meta, slot_info)
    return {k: defaults[k] for k in SETTING_KEYS if k in defaults}


def model_names(meta: dict) -> dict[str, str]:
    """The ``model`` defaults: ``{"all" | type name: model name}``."""
    return _defaults_table(meta).get("model", {})


# --- context defaults ----------------------------------------------------------------------


class ContextDefault(NamedTuple):
    """A default value for a template variable, and the file that set it."""

    value: Any
    source: str


def context_of(meta: dict, source: str) -> dict[str, ContextDefault]:
    """The ``context`` defaults in one file's frontmatter, validated."""
    context = meta.get("context")
    if context is None:
        return {}
    if not isinstance(context, dict):
        raise TemplateSyntaxError(
            f"Frontmatter in {source}: `context` must be a mapping of variable names to "
            f"values, got {type(context).__name__}"
        )
    bad = [k for k in context if not (isinstance(k, str) and k.isidentifier())]
    if bad:
        raise TemplateSyntaxError(
            f"Frontmatter in {source}: `context` keys must be variable names, got "
            f"{', '.join(map(repr, bad))}"
        )
    return {name: ContextDefault(value, source) for name, value in context.items()}


def check_context_against_slots(defaults: dict[str, ContextDefault], slot_names) -> None:
    clash = [n for n in defaults if n in slot_names]
    if clash:
        where = ", ".join(f"`{n}` (from {defaults[n].source})" for n in clash)
        raise TemplateSyntaxError(
            f"Frontmatter: `context` sets {where}, which "
            f"{'is a slot' if len(clash) == 1 else 'are slots'} in the template; a slot's "
            f"value comes from the model"
        )


def validate_context_meta(meta: dict, slot_names) -> None:
    """Raise ``TemplateSyntaxError`` unless ``meta``'s ``context`` is usable."""
    check_context_against_slots(context_of(meta, "the template"), slot_names)


def merge_sibling_defaults(
    found: list[dict[str, ContextDefault]], overridden
) -> dict[str, ContextDefault]:
    """The defaults of the files one file includes, merged.

    Two of them disagreeing about a variable the including file doesn't set itself is an
    error: the order of inclusion never decides.
    """
    merged: dict[str, ContextDefault] = {}
    for defaults in found:
        for name, default in defaults.items():
            earlier = merged.setdefault(name, default)
            if earlier.value != default.value and name not in overridden:
                raise TemplateSyntaxError(
                    f"Frontmatter: included files disagree about the default for `{name}`: "
                    f"{earlier.source} sets {earlier.value!r}, {default.source} sets "
                    f"{default.value!r}. Set `{name}` in the `context` of the file that "
                    f"includes them."
                )
    return merged


# --- for sd check --------------------------------------------------------------------------


def key_lines(text: str) -> dict[str, int]:
    """The file line of each top-level frontmatter key. The block must be valid."""
    frontmatter = split_frontmatter(text, strict=True)
    if not frontmatter.body_line_offset:
        return {}
    lines = text.removeprefix(BOM).split("\n")[1 : frontmatter.body_line_offset - 1]
    node = yaml.compose("\n".join(line.removesuffix("\r") for line in lines), FrontmatterLoader)
    return {key.value: key.start_mark.line + 2 for key, _ in node.value} if node else {}


def _problem(key: str, check) -> list[tuple[str, str]]:
    try:
        check()
    except TemplateSyntaxError as error:
        return [(key, str(error))]
    return []


def frontmatter_problems(
    meta: dict, slot_names, context_defaults: dict[str, ContextDefault]
) -> list[tuple[str, str]]:
    """Every problem with ``meta``, as ``(key, message)``, rather than only the first.

    ``context_defaults`` are the effective defaults, from the template and its includes.
    """
    both = all(k in meta for k in OUTPUT_KEYS)
    return [
        *([("excludes", "Frontmatter: give `returns` or `excludes`, not both")] if both else []),
        *(
            problem
            for key in (*OUTPUT_KEYS, *DEFAULT_KEYS)
            if key in meta
            for problem in _problem(
                key,
                lambda key=key: (
                    validate_outputs_meta({key: meta[key]}, slot_names)
                    if key in OUTPUT_KEYS
                    else validate_defaults_meta({key: meta[key]})
                ),
            )
        ),
        *_problem("context", lambda: check_context_against_slots(context_defaults, slot_names)),
    ]
