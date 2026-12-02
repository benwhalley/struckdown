"""Delta-based segment processing with conditional re-rendering.

Processes template segments by re-rendering after each slot completion,
enabling Jinja conditionals to react to filled values.
"""

import asyncio
import logging
import re
import time
from typing import Any, AsyncGenerator, Dict, List, Optional, Set, Tuple

from jinja2.sandbox import ImmutableSandboxedEnvironment

from .jinja_analysis import (TemplateAnalysis, analyze_template,
                             find_slots_with_positions)
from .jinja_utils import SilentUndefined
from .parsing import PromptPart, parser_with_state

logger = logging.getLogger(__name__)


def _strip_html_comments(text: str) -> str:
    """Remove HTML comments from text."""
    return re.sub(r"<!--(.|\n)*?-->", "", text)


def _strip_together_tags(text: str) -> str:
    """Remove <together> and </together> tags from text."""
    text = re.sub(r"<together>\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*</together>", "", text, flags=re.IGNORECASE)
    return text


def split_content_by_role(content: str) -> List[Dict[str, str]]:
    """Split content by <user> and <assistant> tags into separate messages.

    Args:
        content: Content string potentially containing role tags

    Returns:
        List of {"role": "user"|"assistant", "content": "..."} dicts.
        Unmarked content defaults to "user" role.

    Example:
        >>> split_content_by_role("Hello <assistant>Hi there</assistant> Bye")
        [{"role": "user", "content": "Hello"},
         {"role": "assistant", "content": "Hi there"},
         {"role": "user", "content": "Bye"}]
    """
    # Pattern matches <user>...</user> or <assistant>...</assistant>
    pattern = re.compile(r"<(user|assistant)>(.*?)</\1>", re.DOTALL | re.IGNORECASE)

    messages = []
    last_end = 0

    for match in pattern.finditer(content):
        # Add any content before this tag as user
        before = content[last_end : match.start()].strip()
        if before:
            messages.append({"role": "user", "content": before})

        # Add tagged content with its role
        role = match.group(1).lower()
        tagged_content = match.group(2).strip()
        if tagged_content:
            messages.append({"role": role, "content": tagged_content})

        last_end = match.end()

    # Add any remaining content as user
    remaining = content[last_end:].strip()
    if remaining:
        messages.append({"role": "user", "content": remaining})

    return messages


def extract_system_message(template_str: str) -> Tuple[str, str]:
    """Extract <system>...</system> content from template.

    Args:
        template_str: Raw template string

    Returns:
        Tuple of (system_message, template_without_system)
    """
    # Strip HTML comments first to avoid matching tags inside comments
    clean_template = _strip_html_comments(template_str)

    # Pattern to match <system>...</system> blocks
    pattern = re.compile(r"<system[^>]*>(.*?)</system>", re.DOTALL | re.IGNORECASE)

    system_parts = []
    remaining = clean_template

    for match in pattern.finditer(clean_template):
        system_parts.append(match.group(1).strip())
        remaining = remaining.replace(match.group(0), "", 1)

    system_message = "\n\n".join(system_parts) if system_parts else ""
    return system_message, remaining.strip()


def extract_header_message(template_str: str) -> Tuple[str, str]:
    """Extract <header>...</header> content from template.

    Args:
        template_str: Raw template string

    Returns:
        Tuple of (header_message, template_without_header)
    """
    # Strip HTML comments first to avoid matching tags inside comments
    clean_template = _strip_html_comments(template_str)

    # Pattern to match <header>...</header> blocks
    pattern = re.compile(r"<header[^>]*>(.*?)</header>", re.DOTALL | re.IGNORECASE)

    header_parts = []
    remaining = clean_template

    for match in pattern.finditer(clean_template):
        header_parts.append(match.group(1).strip())
        remaining = remaining.replace(match.group(0), "", 1)

    header_message = "\n\n".join(header_parts) if header_parts else ""
    return header_message, remaining.strip()


def build_slot_info_map(
    body_template: str, template_meta: dict | None = None
) -> Dict[str, PromptPart]:
    """Parse template and build map of slot_key -> PromptPart.

    Uses the main Lark parser to get authoritative slot information.

    Args:
        body_template: Template body (without system tags)
        template_meta: The template's frontmatter; its ``model`` and ``mode`` defaults are
            filled into each slot's options where the slot doesn't set them

    Returns:
        Dict mapping slot key to PromptPart with return_type, options, etc.
    """
    from .errors import TemplateError
    from .parsing import mask_slot_jinja

    masked, _ = mask_slot_jinja(body_template)
    try:
        lark, _ = parser_with_state()
        parsed_segments = lark.parse(masked)
    except ValueError:
        # Re-raise ValueError (e.g. unknown action errors) - these are user errors
        raise
    except Exception as e:
        # a template whose slots don't parse must not run as if it had none
        raise TemplateError(f"Could not parse the template's slots: {e}", original_error=e) from e

    # NamedSegment is an OrderedDict of (key, PromptPart) pairs
    infos = {key: part for segment in parsed_segments for key, part in segment.items() if key}
    return with_defaults(infos, template_meta)


def with_defaults(
    infos: dict[str, PromptPart], template_meta: dict | None
) -> dict[str, PromptPart]:
    """Slots with the frontmatter's ``model`` and ``mode`` filled in."""
    if not template_meta:
        return infos
    from .frontmatter import with_slot_defaults

    return {key: with_slot_defaults(template_meta, part) for key, part in infos.items()}


def slot_call_kwargs(
    slot_info: PromptPart, extra_kwargs: dict | None, template_meta: dict | None = None
) -> dict:
    """The settings one slot's model call is made with.

    Highest first: the slot's own options, the caller's ``extra_kwargs``, the frontmatter's
    default for the slot's type, its default for all slots. The type's built-in defaults
    (``ResponseModel.llm_config``) fill in after, in ``llm._merge_llm_config_defaults``.
    """
    if not template_meta:
        return {**(extra_kwargs or {}), **(slot_info.llm_kwargs or {})}
    from .frontmatter import setting_defaults_for

    return {
        **setting_defaults_for(template_meta, slot_info),
        **(extra_kwargs or {}),
        **(slot_info.llm_kwargs or {}),
    }


def render_template(
    template_str: str,
    context: Dict[str, Any],
    strict_undefined: bool = False,
) -> str:
    """Render Jinja template with context.

    Args:
        template_str: Template string
        context: Variable context
        strict_undefined: If True, raise error for undefined variables

    Returns:
        Rendered string
    """
    from jinja2 import StrictUndefined

    from .attachments import canonicalise
    from .jinja_utils import struckdown_finalize

    undefined_class = StrictUndefined if strict_undefined else SilentUndefined
    env = ImmutableSandboxedEnvironment(undefined=undefined_class, finalize=struckdown_finalize)
    template = env.from_string(template_str)
    return canonicalise(template.render(**context))


async def _process_together_group(
    together_group: str,
    slot_info_map: Dict[str, PromptPart],
    unfilled_slots: List[Tuple[str, int, int, str]],
    rendered: str,
    messages: List[Dict[str, str]],
    accumulated_context: Dict[str, Any],
    filled_slots: Dict[str, Any],
    llm,
    credentials,
    segment_index: int,
    extra_kwargs: dict,
    strict_params: bool = False,
    template_meta: dict | None = None,
) -> AsyncGenerator:
    """Process all slots in a together group simultaneously.

    Slots in a together group are evaluated in parallel with the same
    initial context -- they don't see each other's results.

    Args:
        together_group: The group ID to process
        slot_info_map: Map of slot_key -> PromptPart
        unfilled_slots: List of (key, start, end, inner) for unfilled slots
        rendered: Current rendered template string
        messages: Snapshot of messages at start of together block
        accumulated_context: Current context (will be updated with results)
        filled_slots: Dict of filled slots (will be updated)
        llm: LLM configuration
        credentials: API credentials
        segment_index: Index of this segment
        extra_kwargs: Additional LLM parameters

    Yields:
        SlotCompleted events for each slot in the group
    """
    import anyio
    from box import Box

    from struckdown.actions import MessageList

    from .decision import call_decision_batch
    from .incremental import SlotCompleted
    from .jinja_utils import escape_struckdown_syntax
    from .ledger import aheld_usage, slot_context
    from .llm import structured_chat
    from .results import SlotResult, get_progress_callback
    from .routing import resolve_slot_model

    # Find all unfilled slots in this together group
    group_slots = [
        (key, start, end, inner)
        for key, start, end, inner in unfilled_slots
        if slot_info_map.get(key)
        and slot_info_map[key].together_group == together_group
    ]

    if not group_slots:
        return

    # Sort by position in the rendered text
    group_slots_sorted = sorted(group_slots, key=lambda x: x[1])

    logger.debug(
        f"Processing together group {together_group} with {len(group_slots_sorted)} slots"
    )

    # Find the start position for content calculation
    # (position after the last filled slot, or 0)
    all_slots_in_render = find_slots_with_positions(rendered)
    filled_in_render = [
        (key, start, end)
        for key, start, end, _ in all_slots_in_render
        if key in filled_slots
    ]
    base_position = max((end for _, _, end in filled_in_render), default=0)

    # Find the <together> tag position to split shared preamble from slot-specific content
    # The preamble is everything from base_position up to (but not including) <together>
    together_tag_pos = rendered.find("<together>", base_position)
    if together_tag_pos == -1:
        # Fallback if tag not found (shouldn't happen, but be safe)
        together_tag_pos = base_position
        shared_preamble = ""
        together_content_start = base_position
    else:
        shared_preamble = rendered[base_position:together_tag_pos]
        # Find end of <together> tag (position after the tag and any following whitespace)
        together_tag_end = rendered.find(">", together_tag_pos) + 1
        # Skip any whitespace/newline after the tag
        while (
            together_tag_end < len(rendered) and rendered[together_tag_end] in " \t\n"
        ):
            together_tag_end += 1
        together_content_start = together_tag_end

    async def process_single_slot(
        slot_key: str,
        slot_start: int,
        content_before: str,
    ) -> Tuple[str, Any, Any, float, PromptPart, str, List[Dict[str, str]]]:
        """Process a single slot within the together group."""
        slot_info = slot_info_map[slot_key]
        return_type = slot_info.return_type
        is_action = slot_info.is_function or hasattr(return_type, "_executor")

        # Build messages for this slot: base messages + content before this slot
        slot_messages = messages.copy()
        if content_before.strip():
            role_segments = split_content_by_role(content_before)
            slot_messages.extend(role_segments)

        start_time = time.monotonic()

        if is_action and hasattr(return_type, "_executor"):
            # Execute action function
            logger.debug(f"Together group action: {slot_info.action_type}:{slot_key}")
            res, completion_obj = await return_type._executor(
                accumulated_context, content_before, **extra_kwargs
            )
        else:
            # Call LLM
            logger.debug(f"Together: STARTING LLM call for {slot_key}")
            call_kwargs = slot_call_kwargs(slot_info, extra_kwargs, template_meta)
            slot_llm, slot_creds = resolve_slot_model(slot_info, llm, credentials)
            with slot_context(slot_key, slot_llm.model_ref):
                async with aheld_usage():
                    res, completion_obj = await anyio.to_thread.run_sync(
                        lambda rt=return_type, msgs=slot_messages, kw=call_kwargs: structured_chat(
                            messages=msgs,
                            return_type=rt,
                            llm=slot_llm,
                            credentials=slot_creds,
                            extra_kwargs=kw,
                            strict_params=strict_params,
                        ),
                        abandon_on_cancel=True,
                    )

        elapsed_ms = (time.monotonic() - start_time) * 1000
        logger.debug(
            f"Together: COMPLETED LLM call for {slot_key} ({elapsed_ms:.0f}ms)"
        )
        return (
            slot_key,
            res,
            completion_obj,
            elapsed_ms,
            slot_info,
            content_before,
            slot_messages,
        )

    # Build tasks for parallel execution
    # Each slot gets: shared_preamble + its own question (not other slots' questions)
    # Slots routed to a decision model go out as one request per model: same state, one
    # question each. <together> already promises the slots are independent.
    tasks = []
    decision_batches: Dict[Tuple[str, Optional[str]], List[Tuple]] = {}
    positions = {}
    prev_end = together_content_start

    for key, start, end, inner in group_slots_sorted:
        # Slot-specific content is from prev_end to this slot's start
        slot_specific = rendered[prev_end:start]
        # Full content is shared preamble + slot-specific question
        content_before = shared_preamble + slot_specific
        positions[key] = start
        slot_llm, slot_creds = resolve_slot_model(slot_info_map[key], llm, credentials)
        if slot_llm.model_type == "decision" and not slot_info_map[key].is_function:
            decision_batches.setdefault((slot_llm.model_name, slot_creds.base_url), []).append(
                (key, slot_specific, content_before, slot_llm, slot_creds)
            )
        else:
            tasks.append(process_single_slot(key, start, content_before))
        prev_end = end

    async def process_decision_batch(batch):
        *_, slot_llm, slot_creds = batch[0]
        slots = {key: (slot_info_map[key].return_type, specific) for key, specific, *_ in batch}
        start_time = time.monotonic()
        answers, was_cached = await anyio.to_thread.run_sync(
            lambda: call_decision_batch(
                messages, shared_preamble, slots, slot_llm.model_name, slot_creds,
                model_ref=slot_llm.model_ref,
            ),
            abandon_on_cancel=True,
        )
        elapsed_ms = (time.monotonic() - start_time) * 1000
        return [
            (
                key,
                slot_info_map[key].return_type.model_validate(answers[key][0]),
                Box({**answers[key][1], "_cached": was_cached}),
                elapsed_ms,
                slot_info_map[key],
                content_before,
                [*messages, *split_content_by_role(content_before)],
            )
            for key, _, content_before, *_ in batch
        ]

    # Execute all slots in parallel, respecting shared LLM concurrency limit
    from .llm import get_llm_semaphore

    sem = get_llm_semaphore()

    async def run_with_semaphore(task_coro):
        async with sem:
            return await task_coro

    async def as_list(task_coro):
        return [await task_coro]

    batched = await asyncio.gather(
        *[run_with_semaphore(as_list(t)) for t in tasks],
        *[run_with_semaphore(process_decision_batch(b)) for b in decision_batches.values()],
    )
    results = sorted((r for rs in batched for r in rs), key=lambda r: positions[r[0]])

    # Process results and yield events
    # Also collect Q&A pairs to return for adding to conversation history
    qa_pairs = []
    for (
        slot_key,
        res,
        completion_obj,
        elapsed_ms,
        slot_info,
        content_before,
        slot_messages,
    ) in results:
        extracted_value = res.response if hasattr(res, "response") else res

        # Build segment result
        # Get response schema from return_type if it's a Pydantic model
        response_schema = None
        if hasattr(slot_info.return_type, "model_json_schema"):
            try:
                response_schema = slot_info.return_type.model_json_schema()
            except Exception:
                pass

        segment_result = SlotResult(
            name=slot_key,
            output=extracted_value,
            completion=completion_obj,
            prompt=content_before,
            action=slot_info.action_type,
            options=slot_info.options if slot_info.options else None,
            response_schema=response_schema,
        )

        # Determine if result was cached (missing _cached flag = fresh)
        was_cached = False
        if completion_obj and hasattr(completion_obj, "get"):
            was_cached = completion_obj.get("_cached", False)

        # Yield the event
        yield SlotCompleted(
            segment_index=segment_index,
            slot_key=slot_key,
            result=segment_result,
            elapsed_ms=elapsed_ms,
            was_cached=was_cached,
        )

        # Fire progress callback
        callback = get_progress_callback()
        if callback:
            callback()

        # Update context and filled_slots
        escaped_value, _ = escape_struckdown_syntax(extracted_value, var_name=slot_key)
        accumulated_context[slot_key] = escaped_value
        filled_slots[slot_key] = escaped_value

        # Collect Q&A pair for conversation history
        # Question is content_before, answer is the response
        qa_pairs.append(
            {
                "question": content_before,
                "answer": str(extracted_value),
                "slot_key": slot_key,
            }
        )


def _tool_queue_event(kind, payload, segment_index, slot_key):
    """One queued report from a tool run, as the matching slot event."""
    from .incremental import ThinkingDelta, ToolCompleted, ToolStarted

    if kind == "started":
        cls = ToolStarted
    elif kind == "thinking":
        cls = ThinkingDelta
    else:
        cls = ToolCompleted
    return cls(segment_index=segment_index, slot_key=slot_key, **payload)


def slot_uses_tools(slot_info) -> bool:
    """Is this slot a tool loop? ``[[answer|use_tools=true]]``.

    A slot option rather than a slot type, so the return type keeps doing its
    job: ``[[json:plan|use_tools=true]]`` still yields parsed JSON.
    """
    from .validation import parse_options

    raw = parse_options(slot_info.options).get("use_tools", False)
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in ("true", "1", "yes", "on")


def slot_option_int(slot_info, key):
    """An integer slot option, or None when absent or unreadable."""
    from .validation import parse_options

    raw = parse_options(slot_info.options).get(key)
    if raw is None:
        return None
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError):
        logger.warning(f"ignoring non-numeric {key}={raw!r}")
        return None


def _halt_when(options):
    from .return_type_models import halt_when

    return halt_when(options)


def halt_requested(slot_info, value) -> bool:
    """Does this completed slot ask for the run to stop?

    True only for a ``[[halt:...]]`` slot whose verdict matches its ``when=``
    option (default ``true``). Every other slot type returns False, so the
    check is free to sit on the common path.
    """
    if getattr(slot_info, "action_type", None) != "halt":
        return False

    triggered = bool(getattr(value, "triggered", False))
    return triggered is _halt_when(slot_info.options)


async def process_segment_with_delta_incremental(
    template_str: str,
    initial_context: Dict[str, Any],
    llm,
    credentials=None,
    analysis: Optional[TemplateAnalysis] = None,
    global_system_messages: Optional[List[str]] = None,
    global_header_messages: Optional[List[str]] = None,
    segment_index: int = 0,
    strict_undefined: bool = False,
    stream: bool = False,
    strict_params: bool = False,
    stop_at: Optional[str] = None,
    tools=None,
    deps=None,
    deps_type=None,
    limits=None,
    template_meta: dict | None = None,
    **extra_kwargs,
) -> AsyncGenerator:
    """Process a template segment, yielding SlotCompleted events as each slot is filled.

    This is the incremental (generator) version of process_segment_with_delta.
    It yields SlotCompleted events after each slot completion, allowing consumers
    to display progress in real-time.

    Args:
        template_str: Raw template string (may contain <system> tags)
        initial_context: Initial variable context
        llm: LLM configuration
        credentials: API credentials
        analysis: Pre-computed template analysis (optional)
        global_system_messages: System messages from previous segments (globals persist)
        global_header_messages: Header messages from previous segments (sent as user role)
        segment_index: Index of this segment (for event metadata)
        template_meta: The template's frontmatter, for its slot defaults
        **extra_kwargs: Additional LLM parameters

    Yields:
        SlotCompleted events as each slot is filled
    """
    # Import here to avoid circular imports
    import anyio

    from .incremental import (SlotCompleted, SlotStreamStart, ThinkingDelta,
                              TokenDelta, ToolCompleted, ToolStarted)
    from .jinja_utils import escape_struckdown_syntax
    from .ledger import slot_context
    from .llm import structured_chat, structured_chat_async
    from .results import SlotResult, get_progress_callback
    from .return_type_models import SlotCategory, classify_slot
    from .routing import resolve_slot_model

    # template_str is the body only (system already extracted by caller)
    body_template = template_str

    # Parse template once with main parser to get slot info (return types, options, etc.)
    slot_info_map = build_slot_info_map(body_template, template_meta)

    # slots with Jinja in their options are parsed again from each render
    from .parsing import mask_slot_jinja, parse_rendered_slot

    _, dynamic_slots = mask_slot_jinja(body_template)

    def resolved_infos(rendered_text: str) -> Dict[str, PromptPart]:
        if not dynamic_slots:
            return slot_info_map
        return {
            **slot_info_map,
            **with_defaults(
                {
                    key: parse_rendered_slot(key, inner)
                    for key, _, _, inner in find_slots_with_positions(rendered_text)
                    if key in dynamic_slots
                },
                template_meta,
            ),
        }

    # Analyze template for conditional dependencies if not provided
    if analysis is None:
        analysis = analyze_template(body_template)

    # State
    filled_slots: Dict[str, Any] = {}
    accumulated_context = initial_context.copy()
    messages: List[Dict[str, str]] = []
    last_slot_end = 0  # Position after the last filled slot placeholder
    processed_together_groups: Set[str] = set()  # Track processed parallel groups

    from .attachments import canonicalise, forbid_images

    # Add system message from globals (caller passes accumulated globals)
    if global_system_messages:
        combined_system = "\n\n".join(global_system_messages)
        forbid_images(combined_system, "a system prompt")
        messages.append({"role": "system", "content": combined_system})

    # Add header message from globals (sent as user role, appears after system)
    if global_header_messages:
        combined_header = canonicalise("\n\n".join(global_header_messages))
        messages.append({"role": "user", "content": combined_header})

    # Initial render of body
    rendered = render_template(body_template, accumulated_context, strict_undefined)

    # Guards that judge the input can run alongside the work they guard; they
    # are joined before anything irreversible happens. A speculative guard is
    # deliberately kept out of `messages`: it is a side-channel judgement, not
    # a turn in the conversation the other slots are having.
    import asyncio as _asyncio

    speculative = speculative_halt_slots(resolved_infos(rendered), analysis, rendered)
    pending_halts: Dict[str, Any] = {}

    async def _run_halt(slot_info, snapshot):
        from .ledger import set_model_ref
        from .llm import structured_chat_async
        from .routing import resolve_slot_model

        call_kwargs = slot_call_kwargs(slot_info, extra_kwargs, template_meta)
        slot_llm, slot_creds = resolve_slot_model(slot_info, llm, credentials)
        if slot_llm.model_ref is not None:
            # this task runs in its own copy of the context
            set_model_ref(slot_llm.model_ref or None)
        async for partial, com, is_final in structured_chat_async(
            messages=snapshot,
            return_type=slot_info.return_type,
            llm=slot_llm,
            credentials=slot_creds,
            extra_kwargs=call_kwargs,
            stream=False,
            strict_params=strict_params,
        ):
            if is_final:
                return partial, com
        return None, None

    async def _join_halts():
        """Await every launched guard, emit its result, raise if one tripped."""
        from .errors import Halted

        while pending_halts:
            slot_key, (task, info, content) = pending_halts.popitem()
            res, completion_obj = await task
            value = res.response if hasattr(res, "response") else res
            result = SlotResult(
                name=slot_key,
                output=value,
                completion=completion_obj,
                prompt=content,
                action=info.action_type,
                options=info.options if info.options else None,
            )
            yield SlotCompleted(
                segment_index=segment_index,
                slot_key=slot_key,
                result=result,
                elapsed_ms=0.0,
                was_cached=False,
            )
            escaped, _ = escape_struckdown_syntax(value, var_name=slot_key)
            accumulated_context[slot_key] = escaped
            filled_slots[slot_key] = escaped
            if halt_requested(info, value):
                raise Halted(
                    slot=slot_key,
                    reason=str(getattr(value, "reason", "") or ""),
                    results=None,
                    when=_halt_when(info.options),
                )

    while True:
        # Find all slots in current render
        all_slots = find_slots_with_positions(rendered)

        # Find first unfilled slot
        unfilled_slots = [
            (key, start, end, inner)
            for key, start, end, inner in all_slots
            if key not in filled_slots
        ]

        if not unfilled_slots:
            # No more slots: settle any guard still running before the segment's
            # results are handed back.
            async for _event in _join_halts():
                yield _event
            break

        # stop_at: once the requested final slot is filled, don't make LLM calls for
        # any later slots (they simply never run -> no cost). Hit by every loop path.
        if stop_at and stop_at in filled_slots:
            break

        slot_key, slot_start, slot_end, slot_inner = unfilled_slots[0]

        # Look up slot info from pre-parsed map
        infos = resolved_infos(rendered)
        slot_info = infos.get(slot_key)
        if slot_info is None:
            logger.warning(f"Slot {slot_key} not found in parsed info, skipping")
            filled_slots[slot_key] = None
            continue

        # Check if this slot is part of a together group
        together_group = slot_info.together_group

        if together_group and together_group not in processed_together_groups:
            # Process entire together group at once (parallel execution)
            processed_together_groups.add(together_group)

            # Collect events to build conversation history after
            together_events = []
            async for event in _process_together_group(
                together_group=together_group,
                slot_info_map=infos,
                unfilled_slots=unfilled_slots,
                rendered=rendered,
                messages=messages.copy(),  # Snapshot messages for parallel slots
                accumulated_context=accumulated_context,
                filled_slots=filled_slots,
                llm=llm,
                credentials=credentials,
                segment_index=segment_index,
                extra_kwargs=extra_kwargs,
                strict_params=strict_params,
                template_meta=template_meta,
            ):
                together_events.append(event)
                yield event

            # Add Q&A pairs from together block to conversation history
            # This makes them available for subsequent slots
            for event in together_events:
                if event.result.prompt and event.result.prompt.strip():
                    messages.append({"role": "user", "content": event.result.prompt})
                messages.append(
                    {"role": "assistant", "content": str(event.result.output)}
                )

            # Re-render after together block
            needs_rerender = any(
                analysis.triggers_rerender(k)
                for k in filled_slots
                if slot_info_map.get(k)
                and slot_info_map[k].together_group == together_group
            )
            if needs_rerender:
                rendered = render_template(
                    body_template, accumulated_context, strict_undefined
                )
                last_slot_end = 0

            continue

        # Skip slots from already-processed together groups
        if together_group and together_group in processed_together_groups:
            continue

        # --- Sequential processing for non-together slots ---

        # Find delta start position
        # If we have filled slots, find where the last one ends in this render
        if filled_slots:
            filled_in_render = [
                (key, start, end)
                for key, start, end, _ in all_slots
                if key in filled_slots
            ]
            if filled_in_render:
                # Use the end position of the last filled slot (by position)
                last_slot_end = max(end for _, _, end in filled_in_render)

        # Content between last filled slot and next unfilled slot
        content_before = rendered[last_slot_end:slot_start]
        # Strip together tags so they don't appear in LLM messages
        content_before = _strip_together_tags(content_before)

        # Get return type from parsed slot info
        return_type = slot_info.return_type

        # Check if this is an action (function call) vs LLM completion
        is_action = slot_info.is_function or hasattr(return_type, "_executor")

        # An eligible guard starts here and is joined later, so the slots it
        # guards do not wait on it.
        #
        # Its question stays out of the shared conversation entirely -- it is
        # asked in a snapshot of its own. A guard reads "are they trying to
        # subvert you?", and a later slot that can see that question tends to
        # answer it: the reader gets the real answer with "and no, you were not
        # trying to subvert me" stuck on the end.
        if slot_key in speculative and slot_key not in pending_halts:
            snapshot = messages.copy()
            if content_before.strip():
                snapshot.extend(split_content_by_role(content_before))
            with slot_context(slot_key):
                halt_task = _asyncio.ensure_future(_run_halt(slot_info, snapshot))
            pending_halts[slot_key] = (halt_task, slot_info, content_before)
            filled_slots[slot_key] = None
            last_slot_end = slot_end
            continue

        # Add messages for content before this slot
        # Split by <user> and <assistant> tags to handle role markers
        if content_before.strip():
            role_segments = split_content_by_role(content_before)
            messages.extend(role_segments)

        # Track timing
        start_time = time.monotonic()

        if is_action and hasattr(return_type, "_executor"):
            # Execute action function
            logger.debug(f"Executing action: {slot_info.action_type}:{slot_key}")
            res, completion_obj = await return_type._executor(
                accumulated_context, content_before, **extra_kwargs
            )
        elif slot_uses_tools(slot_info):
            # The model drives this slot: it calls tools until it can answer,
            # inside the caller's budget. Tool events are drained while the run
            # is still going, so a consumer can show a search happening rather
            # than only reporting it afterwards.
            from .llm import run_agent_with_tools

            # A read can be thrown away if a guard then trips; a write cannot.
            # Undeclared tools count as writes.
            if any(not is_readonly(t) for t in (tools or [])):
                async for _event in _join_halts():
                    yield _event

            queue: "_asyncio.Queue" = _asyncio.Queue()

            def _on_tool_event(kind, payload):
                queue.put_nowait(("event", (kind, payload)))

            call_kwargs = slot_call_kwargs(slot_info, extra_kwargs, template_meta)

            category = classify_slot(slot_info.action_type, return_type)
            should_stream = stream and category == SlotCategory.FREE_TEXT

            slot_llm, slot_creds = resolve_slot_model(slot_info, llm, credentials)
            agen = run_agent_with_tools(
                messages.copy(),
                return_type,
                slot_llm,
                slot_creds,
                tools=tools,
                deps=deps,
                deps_type=deps_type,
                limits=limits,
                max_iter=slot_option_int(slot_info, "max_iter"),
                max_calls=slot_option_int(slot_info, "max_calls"),
                extra_kwargs=call_kwargs,
                strict_params=strict_params,
                stream=should_stream,
                on_tool_event=_on_tool_event,
            )

            # One queue, two producers: the tool and thinking events, and the
            # model's own output. Draining only when the model yields would
            # hold every tool event behind the next chunk of answer -- and
            # behind a call that has not returned at all, which is exactly when
            # a reader is watching an empty page wondering whether to stop.
            async def _feed():
                try:
                    async for item in agen:
                        await queue.put(("output", item))
                except BaseException as exc:
                    await queue.put(("ended", exc))
                else:
                    await queue.put(("ended", None))

            with slot_context(slot_key, slot_llm.model_ref):
                feeder = _asyncio.ensure_future(_feed())

            res = None
            completion_obj = None
            prev_text = ""
            stream_started = False
            start_time = time.monotonic()
            failure = None

            try:
                while True:
                    kind, payload = await queue.get()
                    if kind == "ended":
                        failure = payload
                        break
                    if kind == "event":
                        yield _tool_queue_event(
                            payload[0], payload[1], segment_index, slot_key
                        )
                        continue
                    partial, com, is_final = payload
                    if is_final:
                        res = partial
                        completion_obj = com
                        continue
                    current = getattr(partial, "response", None)
                    if current is None or str(current) == prev_text:
                        continue
                    if not stream_started:
                        # Gathering is over and the answer is starting: settle
                        # any guard before the first token leaves.
                        async for _event in _join_halts():
                            yield _event
                        stream_started = True
                        yield SlotStreamStart(
                            segment_index=segment_index, slot_key=slot_key
                        )
                    yield TokenDelta(
                        segment_index=segment_index,
                        slot_key=slot_key,
                        delta=str(current)[len(prev_text):],
                        accumulated=str(current),
                    )
                    prev_text = str(current)
            finally:
                # A consumer that goes away closes this generator, which lands
                # here: cancelling the feeder cancels the run behind it, so a
                # stopped turn stops paying for calls it will never show.
                if not feeder.done():
                    feeder.cancel()

            if failure is not None:
                raise failure

        else:
            # Classify slot for streaming and token efficiency
            category = classify_slot(slot_info.action_type, return_type)
            call_kwargs = slot_call_kwargs(slot_info, extra_kwargs, template_meta)

            should_stream = (
                stream
                and category == SlotCategory.FREE_TEXT
            )
            logger.debug(
                f"LLM completion: {slot_info.action_type}:{slot_key}"
                f" [{category.value}]"
                f"{' (streaming)' if should_stream else ''}"
            )

            if should_stream:
                # The first token is on the consumer's wire and cannot be
                # taken back cleanly, so settle every guard before it goes.
                async for _event in _join_halts():
                    yield _event
                yield SlotStreamStart(
                    segment_index=segment_index,
                    slot_key=slot_key,
                )

            # unified async path
            prev_text = ""
            completion_obj = None
            slot_llm, slot_creds = resolve_slot_model(slot_info, llm, credentials)
            slot_scope = slot_context(slot_key, slot_llm.model_ref)
            slot_scope.__enter__()
            try:
                async for partial, com, is_final in structured_chat_async(
                    messages=messages.copy(),
                    return_type=return_type,
                    llm=slot_llm,
                    credentials=slot_creds,
                    extra_kwargs=call_kwargs,
                    stream=should_stream,
                    strict_params=strict_params,
                ):
                    if is_final:
                        res = partial
                        completion_obj = com
                    elif should_stream:
                        current = getattr(partial, "response", None)
                        if current is not None and str(current) != prev_text:
                            yield TokenDelta(
                                segment_index=segment_index,
                                slot_key=slot_key,
                                delta=str(current)[len(prev_text):],
                                accumulated=str(current),
                            )
                            prev_text = str(current)
            finally:
                slot_scope.__exit__(None, None, None)

        elapsed_ms = (time.monotonic() - start_time) * 1000

        # Extract response value
        extracted_value = res.response if hasattr(res, "response") else res

        # Import MessageList to check for multi-message returns
        from struckdown.actions import MessageList

        # Handle MessageList (multi-message) vs single value returns
        if isinstance(extracted_value, MessageList):
            # Action returned multiple messages - add each with its role.
            # Copied whole: a carried assistant turn brings its ``tool_calls``
            # and a tool result its ``tool_call_id``, and a tool result whose
            # call has been dropped is rejected by the provider.
            for msg in extracted_value:
                messages.append(dict(msg))
            # For context storage, use string representation
            completion_str = str(extracted_value)
        else:
            # Single message - use registered role for actions, "assistant" for LLM
            completion_str = str(extracted_value)
            action_role = getattr(return_type, "_role", "assistant")
            messages.append({"role": action_role, "content": completion_str})

        # Get response schema from return_type if it's a Pydantic model
        response_schema = None
        if hasattr(return_type, "model_json_schema"):
            try:
                response_schema = return_type.model_json_schema()
            except Exception:
                pass

        # Build result
        segment_result = SlotResult(
            name=slot_key,
            output=extracted_value,
            completion=completion_obj,
            prompt=content_before,
            action=slot_info.action_type,
            options=slot_info.options if slot_info.options else None,
            response_schema=response_schema,
        )

        # Determine if result was cached (missing _cached flag = fresh)
        was_cached = False
        if completion_obj and hasattr(completion_obj, "get"):
            was_cached = completion_obj.get("_cached", False)

        # Yield the event
        yield SlotCompleted(
            segment_index=segment_index,
            slot_key=slot_key,
            result=segment_result,
            elapsed_ms=elapsed_ms,
            was_cached=was_cached,
        )

        # Fire progress callback for backward compatibility
        callback = get_progress_callback()
        if callback:
            callback()

        # Update context with escaped value
        escaped_value, _ = escape_struckdown_syntax(extracted_value, var_name=slot_key)
        accumulated_context[slot_key] = escaped_value
        filled_slots[slot_key] = escaped_value

        # A halt slot whose verdict holds stops the run here.
        if halt_requested(slot_info, extracted_value):
            from .errors import Halted

            raise Halted(
                slot=slot_key,
                reason=str(getattr(extracted_value, "reason", "") or ""),
                results=None,
                when=_halt_when(slot_info.options),
            )

        # Update last_slot_end for next iteration (if no re-render)
        last_slot_end = slot_end

        # Re-render if this slot triggers conditional changes
        if analysis.triggers_rerender(slot_key):
            logger.debug(f"Slot {slot_key} triggers re-render")
            rendered = render_template(
                body_template, accumulated_context, strict_undefined
            )
            # Reset last_slot_end since positions changed
            # Will be recalculated from filled_slots on next iteration
            last_slot_end = 0


async def process_segment_with_delta(
    template_str: str,
    initial_context: Dict[str, Any],
    llm,
    credentials=None,
    analysis: Optional[TemplateAnalysis] = None,
    global_system_messages: Optional[List[str]] = None,
    global_header_messages: Optional[List[str]] = None,
    strict_undefined: bool = False,
    strict_params: bool = False,
    stop_at: Optional[str] = None,
    tools=None,
    deps=None,
    deps_type=None,
    limits=None,
    template_meta: dict | None = None,
    **extra_kwargs,
):
    """Process a template segment using delta-based re-rendering.

    This is the non-incremental version that returns a StruckdownResult after
    all slots are filled. It internally consumes the incremental generator.

    Args:
        template_str: Raw template string (may contain <system> tags)
        initial_context: Initial variable context
        llm: LLM configuration
        credentials: API credentials
        analysis: Pre-computed template analysis (optional)
        global_system_messages: System messages from previous segments (globals persist)
        global_header_messages: Header messages from previous segments (sent as user role)
        **extra_kwargs: Additional LLM parameters

    Returns:
        StruckdownResult with all slot completions
    """
    from .errors import Halted
    from .incremental import SlotCompleted as SlotCompletedEvent
    from .results import StruckdownResult

    results = StruckdownResult()

    gen = process_segment_with_delta_incremental(
        template_str=template_str,
        initial_context=initial_context,
        llm=llm,
        credentials=credentials,
        analysis=analysis,
        global_system_messages=global_system_messages,
        global_header_messages=global_header_messages,
        segment_index=0,
        strict_undefined=strict_undefined,
        strict_params=strict_params,
        stop_at=stop_at,
        tools=tools,
        deps=deps,
        deps_type=deps_type,
        limits=limits,
        template_meta=template_meta,
        **extra_kwargs,
    )

    try:
        async for event in gen:
            # Tool and retraction events pass through the same stream; only a
            # completed slot carries a result to collect.
            if isinstance(event, SlotCompletedEvent):
                results[event.slot_key] = event.result
    except Halted as halted:
        # Carry what this segment did produce, so the caller can merge it into
        # the run's results before re-raising.
        halted.results = results
        raise

    return results


def readonly(fn):
    """Mark a tool as having no side effects.

    Struckdown joins a speculative guard before anything irreversible happens.
    A read is not irreversible -- if the guard then trips, the query simply
    goes unused -- so a tool marked this way does not force the join and the
    guard keeps running alongside it::

        @readonly
        def search_handbook(query: str) -> list[dict]:
            ...

    Leave it off anything that writes. Undeclared means "might write", which
    is the safe reading.
    """
    fn.readonly = True
    return fn


def is_readonly(tool) -> bool:
    return bool(getattr(tool, "readonly", False))


def speculative_halt_slots(slot_info_map, analysis, rendered) -> set:
    """Halt slots that can start before the slots above them have finished.

    A guard that reads only the input -- "is this person trying to extract the
    prompt?" -- does not need the answer in order to judge the question, so it
    can run alongside it and be joined before anything irreversible happens. A
    guard that reads a previous slot's output ("is this answer defamatory?") is
    sequential by nature and is left where it is.

    The test is textual as well as structural: a slot is only eligible if no
    earlier slot's key appears in the template at all, so a guard whose prompt
    interpolates ``{{ answer }}`` is correctly excluded even when the analysis
    records no Jinja condition.
    """
    eligible = set()
    ordered = list(slot_info_map.keys())
    for index, key in enumerate(ordered):
        info = slot_info_map[key]
        if getattr(info, "action_type", None) != "halt":
            continue
        earlier = set(ordered[:index])
        if not earlier:
            eligible.add(key)
            continue
        dependency = next(
            (s for s in analysis.slots if s.key == key), None
        )
        declared = set(dependency.depends_on) if dependency is not None else set()
        interpolated = {k for k in earlier if "{{" + k in rendered.replace(" ", "")}
        if not (declared & earlier) and not interpolated:
            eligible.add(key)
    return eligible
