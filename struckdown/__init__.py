"""Struckdown -- structured LLM prompting with template syntax."""

# Fix SSL certificate issues on macOS with uv-managed Python
# Must be set before any httpx clients are created
import os

try:
    import certifi

    if not os.environ.get("SSL_CERT_FILE"):
        os.environ["SSL_CERT_FILE"] = certifi.where()
except ImportError:
    pass

import logging
import warnings
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import (Any, AsyncGenerator, Callable, Dict, Generator, List, Optional,
                    Sequence, Union)

import anyio
from jinja2.sandbox import ImmutableSandboxedEnvironment

# Version - reads from package metadata (set in pyproject.toml)
try:
    from importlib.metadata import PackageNotFoundError, version

    __version__ = version("struckdown")
except PackageNotFoundError:
    __version__ = "0.0.0+dev"

# Suppress Pydantic serialization warnings from OpenAI/Anthropic SDK completion objects
warnings.filterwarnings("ignore", message=".*Pydantic serializer warnings.*")

logger = logging.getLogger(__name__)

# Re-export from other modules
from .actions import ActionNotAllowed, Actions, restrict_actions
from .cache import clear_cache, no_cache
from .privacy import is_private, private
# Re-export from errors module
from .errors import (AuthError, BadRequestError, ConnectionError,
                     ContentFilterError, ContextWindowError, FetchError,
                     LLMError, RateLimitError, Safe, TemplateError)
# Re-export from execution module
from .execution import SegmentDependencyGraph, merge_contexts
# Re-export from incremental module
from .incremental import (CheckpointReached, IncrementalEvent, ThinkingDelta,
                          ProcessingComplete, ProcessingError, SlotCompleted,
                          SlotRetracted,
                          SlotStreamStart, TokenDelta)
# Import internal modules for complete implementation
from .errors import Halted, OnHalt
from .jinja_analysis import TemplateAnalysis, analyze_template
from .messages import to_openai_messages, to_pydantic_messages
from .attachments import (Attachment, AttachmentList, ImageDetail,
                          StruckdownAttachmentError, attach)
from .attachments import new_scope as new_image_scope
from .attachments import reset_scope as reset_image_scope
from .segment_processor import readonly
# Re-export from jinja_utils module
from .jinja_utils import (SilentUndefined, escape_context_dict,
                          escape_struckdown_syntax, extract_jinja_variables,
                          make_strict_undefined, mark_struckdown_safe,
                          struckdown_finalize)
# Re-export from llm module
from .model_spec import PROVIDERS, ModelRegistry, ModelSpec, ProviderInfo
from .ledger import (CostBreakdown, UsagePayload, UsageRecord, deferred_usage,
                     flush_usage, held_usage, register_usage_handler, set_model_ref,
                     unregister_usage_handler, usage_tracking)
from .llm import (LC, LLM, MAX_EMBEDDING_CONCURRENCY,
                  MAX_EMBEDDING_TOKENS_PER_BATCH, MAX_LLM_CONCURRENCY,
                  EmbeddingCostCallback, EmbeddingResult, EmbeddingResultList,
                  LLMCredentials, ProgressCallback, _call_llm_cached,
                  disable_api_debug, enable_api_debug,
                  get_cross_encoder_scores, get_embedding, get_embedding_async,
                  get_embedding_semaphore, get_llm_semaphore, set_llm_concurrency,
                  set_model_pricing, set_registry_pricing, structured_chat,
                  structured_chat_async)
from .audio import (TranscriptionResult, set_audio_pricing, transcribe,
                    transcribe_async)
from .audio_probe import (AudioValidation, probe_audio_duration,
                          validate_audio_for_transcription)
from .extract import (ExtractionError, extract_rows, extract_text,
                      is_spreadsheet, is_supported)
from .frontmatter import (ContextDefault, Frontmatter,
                          check_context_against_slots, context_of,
                          output_keys, split_frontmatter,
                          validate_defaults_meta)
try:
    from pydantic_ai.models import parse_model_id
except ImportError:
    def parse_model_id(model_id: str) -> tuple:
        if ":" in model_id:
            provider, name = model_id.split(":", 1)
            return provider, name
        return "openai", model_id
from .parsing import (SlotInfo, _add_default_completion_if_needed,
                      extract_slot_variable_refs, extract_slots,
                      find_slots_with_positions,
                      format_parse_error, parser, parser_with_state,
                      resolve_includes,  # noqa: F401 (kept importable from struckdown)
                      resolve_includes_with_context,
                      split_by_checkpoint)
from .response_types import ResponseTypes
# Re-export from results module
from .results import (StruckdownResult, CostSummary, SlotResult,
                      progress_tracking)
from .return_type_models import (ACTION_LOOKUP, LLMConfig, SlotCategory,
                                THINKING_LEVELS, classify_slot)
from .reasoning import validate_thinking
from .routing import check_frontmatter_models, set_active_registry
from .segment_processor import (process_segment_with_delta,
                                process_segment_with_delta_incremental)
from .validation import (ParsedOptions, parse_options,
                         validate_number_constraints)
from pydantic_ai import Tool
from pydantic_ai.usage import UsageLimits

# a tool for [[slot|use_tools=true]]: a pydantic-ai Tool or a plain function
ToolLike = Union[Tool, Callable[..., Any]]


def _resolve_spec_kwargs(
    model: Optional[LLM],
    credentials: Optional[LLMCredentials],
    spec: Optional[ModelSpec],
    registry: Optional[ModelRegistry],
):
    """Resolve spec/registry kwargs to model + credentials, for backwards compat.

    Also sets pricing context var if the resolved spec has pricing fields, and makes the
    registry (a ModelRegistry or a list of ModelSpec) available to per-slot `model=` options.
    """
    if isinstance(registry, list):
        registry = ModelRegistry.from_specs(registry)
    set_active_registry(registry)
    set_registry_pricing(registry.models.values() if registry is not None else [])
    resolved_spec = None
    if spec is not None and model is None:
        resolved_spec = spec
        model = spec.as_llm()
        if credentials is None:
            credentials = spec.as_credentials()
    elif registry is not None and model is None:
        resolved_spec = registry.resolve()
        model = resolved_spec.as_llm()
        if credentials is None:
            credentials = resolved_spec.as_credentials()

    # set pricing context var if spec has pricing
    if resolved_spec is not None:
        set_model_pricing(
            resolved_spec.input_cost_per_mtok,
            resolved_spec.output_cost_per_mtok,
            resolved_spec.cache_read_cost_per_mtok,
            resolved_spec.cache_write_cost_per_mtok,
        )
        set_model_ref(resolved_spec.model_ref)

    return model, credentials


@dataclass(frozen=True)
class Compiled:
    """A template after the compile-time steps, before anything is rendered."""

    frontmatter: Frontmatter
    segments: list[tuple]  # (segment text, checkpoint name), as split_by_checkpoint gives
    output_keys: list[str] | None = None
    # variable name -> ContextDefault (value, source file), from the template and its includes
    context_defaults: dict[str, ContextDefault] = field(default_factory=dict)

    def context(self, caller_context: dict[str, Any]) -> dict[str, Any]:
        """The run's starting context: the caller's values over the template's defaults."""
        if not self.context_defaults:
            return caller_context.copy()  # as before frontmatter: a caller's Box stays a Box
        defaults = {name: d.value for name, d in self.context_defaults.items()}
        return {**defaults, **caller_context}


def _compile(
    template: str, template_path: Path | None, include_paths: list[Path] | None
) -> Compiled:
    """The compile-time steps both run paths share.

    Split off the frontmatter (leniently), resolve includes in the body, split by checkpoint.
    """
    frontmatter = split_frontmatter(template)
    meta = frontmatter.meta
    search_paths = [template_path.parent] if template_path else []
    if include_paths:
        search_paths.extend(include_paths)
    search_paths = [p for p in search_paths if p.exists() and p.is_dir()]

    own = context_of(meta, str(template_path or "the template"))
    resolved, from_includes = resolve_includes_with_context(
        frontmatter.body,
        template_path.parent if template_path else None,
        search_paths,
        frozenset(own),
    )
    segments = split_by_checkpoint(resolved)
    logger.debug(f"Split into {len(segments)} raw segments")
    context_defaults = {**from_includes, **own}
    if not (meta or context_defaults):
        return Compiled(frontmatter=frontmatter, segments=segments)

    slot_names = list(dict.fromkeys(key for key, *_ in find_slots_with_positions(resolved)))
    validate_defaults_meta(meta)
    check_context_against_slots(context_defaults, slot_names)
    return Compiled(
        frontmatter=frontmatter,
        segments=segments,
        output_keys=output_keys(meta, slot_names),
        context_defaults=context_defaults,
    )


def _new_result(compiled: Compiled) -> StruckdownResult:
    """An empty result carrying the template's frontmatter and outputs."""
    if not compiled.frontmatter.meta:
        return StruckdownResult()
    return StruckdownResult(meta=compiled.frontmatter.meta, output_keys=compiled.output_keys)


def _flag_excluded(event, keys: list[str] | None):
    """Mark a slot event whose slot isn't one of the template's outputs."""
    if keys is None or not isinstance(event, (SlotCompleted, SlotStreamStart)):
        return event
    return event.model_copy(update={"excluded": event.slot_key not in keys})


def _check_caller_settings(extra_kwargs: dict | None) -> None:
    """Validate the caller's settings before anything compiles or runs.

    ``thinking`` follows one rule wherever it comes from (see ``reasoning.validate_thinking``),
    whatever ``strict_params`` says.
    """
    if extra_kwargs and "thinking" in extra_kwargs:
        validate_thinking(extra_kwargs["thinking"])


def _earlier_blocks(segment_data, batch, seg_idx, key, context) -> List[str]:
    """Rendered `key` blocks (system or header) of batch segments before `seg_idx`."""
    return [
        ImmutableSandboxedEnvironment(undefined=SilentUndefined, finalize=struckdown_finalize)
        .from_string(segment_data[i][key])
        .render(**context)
        for i in sorted(batch)
        if i < seg_idx and segment_data[i][key]
    ]


async def _complete_single_async(
    *args,
    image_max_side: Optional[int] = None,
    max_images: Optional[int] = None,
    image_detail: Optional[ImageDetail] = None,
    **kwargs,
) -> StruckdownResult:
    """Internal: one context, run in its own image scope (see ``attachments``)."""
    token = new_image_scope(image_max_side, max_images, image_detail)
    try:
        return await _complete_single_run(*args, **kwargs)
    finally:
        reset_image_scope(token)


async def _complete_single_run(
    multipart_prompt: str,
    model: Optional[LLM] = None,
    credentials: Optional[LLMCredentials] = None,
    context: Dict[str, Any] = {},
    extra_kwargs: Optional[Dict[str, Any]] = None,
    template_path: Optional[Path] = None,
    include_paths: Optional[List[Path]] = None,
    strict_undefined: bool = False,
    strict_params: bool = False,
    stop_at: Optional[str] = None,
    on_halt: OnHalt = "raise",
    tools: Optional[Sequence[ToolLike]] = None,
    deps: Any = None,
    deps_type: Optional[type] = None,
    limits: Optional[UsageLimits] = None,
) -> StruckdownResult:
    """Internal: process a single context through a struckdown template."""
    import asyncio

    from .parsing import parse_syntax
    from .segment_processor import (extract_header_message,
                                    extract_system_message)

    if model is None:
        model = LLM()

    logger.debug(f"\n\n{LC.ORANGE}Chatter Prompt: {multipart_prompt}{LC.RESET}\n\n")

    compiled = _compile(multipart_prompt, template_path, include_paths)
    raw_segments = compiled.segments
    template_meta = compiled.frontmatter.meta or None
    check_frontmatter_models(template_meta)

    # EXECUTION TIME: Process segments in batches (parallel within each batch)
    final = _new_result(compiled)
    accumulated_context = compiled.context(context)

    # Track global system messages (persist across checkpoints)
    accumulated_globals: List[str] = []
    # Track global header messages (persist across checkpoints, sent as user role)
    accumulated_header_globals: List[str] = []

    # Pre-extract system/header messages and analyze each segment
    segment_data = []
    for seg_idx, (raw_segment_text, segment_name) in enumerate(raw_segments):
        system_template, body_after_system = extract_system_message(raw_segment_text)
        header_template, body_template = extract_header_message(body_after_system)
        analysis = analyze_template(body_template)
        segment_data.append(
            {
                "idx": seg_idx,
                "name": segment_name,
                "system_template": system_template,
                "header_template": header_template,
                "body_template": body_template,
                "analysis": analysis,
                "has_slots": len(analysis.slots) > 0,
            }
        )

    # stop_at: find the segment that produces the requested slot; drop every later
    # segment so its slots are never scheduled (segment order == document order).
    stop_seg_idx = None
    if stop_at is not None:
        for data in segment_data:
            if stop_at in {s.key for s in data["analysis"].slots}:
                stop_seg_idx = data["idx"]
                break

    # Build dependency graph from raw segments (only those with slots)
    # Map: parsed_idx -> raw_idx for segments that have slots
    slots_by_raw_idx = {}
    for data in segment_data:
        if data["has_slots"] and (stop_seg_idx is None or data["idx"] <= stop_seg_idx):
            # analysis.slots is a list of SlotDependency namedtuples
            slots_by_raw_idx[data["idx"]] = {s.key for s in data["analysis"].slots}

    # Build dependency graph: which raw segments depend on which others
    def get_referenced_vars(body: str) -> set:
        """Get all variable references from template body (Jinja + action params)."""
        return extract_jinja_variables(body) | extract_slot_variable_refs(body)

    def find_dependencies(raw_idx: int, referenced_vars: set) -> set:
        """Find earlier segments that define variables this segment references."""
        return {
            earlier_idx
            for earlier_idx in range(raw_idx)
            if earlier_idx in slots_by_raw_idx
            and referenced_vars & slots_by_raw_idx[earlier_idx]
        }

    raw_dependencies = {
        raw_idx: find_dependencies(
            raw_idx, get_referenced_vars(segment_data[raw_idx]["body_template"])
        )
        for raw_idx in slots_by_raw_idx
    }

    # Build execution plan from raw segment dependencies
    def get_raw_execution_plan():
        remaining = set(raw_dependencies.keys())
        plan = []
        while remaining:
            ready = {
                idx
                for idx in remaining
                if all(dep not in remaining for dep in raw_dependencies[idx])
            }
            if not ready and remaining:
                logger.warning(f"Circular dependency in segments: {remaining}")
                plan.extend([[idx] for idx in remaining])
                break
            plan.append(sorted(ready))
            remaining -= ready
        return plan

    execution_plan = get_raw_execution_plan()
    logger.debug(f"Execution plan (raw indices): {execution_plan}")

    async def process_single_segment(
        seg_idx: int,
        ctx_snapshot: dict,
        globals_snapshot: list,
        header_globals_snapshot: list,
    ):
        """Process a single segment with the given context snapshot."""
        data = segment_data[seg_idx]
        body_template = data["body_template"]

        # Extract and render system/header messages with current context
        local_globals = globals_snapshot.copy()
        local_header_globals = header_globals_snapshot.copy()

        if data["system_template"]:
            env = ImmutableSandboxedEnvironment(
                undefined=SilentUndefined, finalize=struckdown_finalize
            )
            rendered_system = env.from_string(data["system_template"]).render(
                **ctx_snapshot
            )
            if rendered_system.strip():
                local_globals.append(rendered_system)

        if data["header_template"]:
            env = ImmutableSandboxedEnvironment(
                undefined=SilentUndefined, finalize=struckdown_finalize
            )
            rendered_header = env.from_string(data["header_template"]).render(
                **ctx_snapshot
            )
            if rendered_header.strip():
                local_header_globals.append(rendered_header)

        logger.debug(
            f"Segment {seg_idx} analysis: "
            f"{len(data['analysis'].slots)} slots, triggers={data['analysis'].triggers}"
        )

        result = await process_segment_with_delta(
            body_template,
            ctx_snapshot.copy(),
            model,
            credentials,
            analysis=data["analysis"],
            global_system_messages=local_globals,
            global_header_messages=local_header_globals,
            strict_undefined=strict_undefined,
            strict_params=strict_params,
            stop_at=stop_at,
            tools=tools,
            deps=deps,
            deps_type=deps_type,
            limits=limits,
            template_meta=template_meta,
            **(extra_kwargs or {}),
        )
        return seg_idx, result, data["system_template"], data["header_template"]

    # Process segments without slots first (they just accumulate system/header messages)
    for seg_idx, data in enumerate(segment_data):
        if not data["has_slots"]:
            if data["system_template"]:
                env = ImmutableSandboxedEnvironment(
                    undefined=SilentUndefined, finalize=struckdown_finalize
                )
                rendered_system = env.from_string(data["system_template"]).render(
                    **accumulated_context
                )
                accumulated_globals.append(rendered_system)
            if data["header_template"]:
                env = ImmutableSandboxedEnvironment(
                    undefined=SilentUndefined, finalize=struckdown_finalize
                )
                rendered_header = env.from_string(data["header_template"]).render(
                    **accumulated_context
                )
                accumulated_header_globals.append(rendered_header)

    # Process batches according to execution plan
    for batch in execution_plan:
        if len(batch) > 1:
            logger.debug(f"Processing {len(batch)} segments in parallel: {batch}")

        # each segment in a parallel batch also sees the blocks of earlier-indexed
        # segments in the batch; it adds its own, so they are left out here
        tasks = [
            process_single_segment(
                seg_idx,
                accumulated_context,
                accumulated_globals
                + _earlier_blocks(segment_data, batch, seg_idx, "system_template", accumulated_context),
                accumulated_header_globals
                + _earlier_blocks(segment_data, batch, seg_idx, "header_template", accumulated_context),
            )
            for seg_idx in batch
        ]

        try:
            results = await asyncio.gather(*tasks)

            # Process results in segment order for deterministic output
            for seg_idx, result, sys_tpl, hdr_tpl in sorted(
                results, key=lambda x: x[0]
            ):
                final.update(result.results)

                # Accumulate system/header messages
                if sys_tpl:
                    env = ImmutableSandboxedEnvironment(
                        undefined=SilentUndefined, finalize=struckdown_finalize
                    )
                    rendered_system = env.from_string(sys_tpl).render(
                        **accumulated_context
                    )
                    accumulated_globals.append(rendered_system)
                if hdr_tpl:
                    env = ImmutableSandboxedEnvironment(
                        undefined=SilentUndefined, finalize=struckdown_finalize
                    )
                    rendered_header = env.from_string(hdr_tpl).render(
                        **accumulated_context
                    )
                    accumulated_header_globals.append(rendered_header)

                # Update context
                for key, seg_result in result.results.items():
                    escaped_value, _ = escape_struckdown_syntax(
                        seg_result.output, var_name=key
                    )
                    accumulated_context[key] = escaped_value

        except Halted as halted:
            # Stop here: no later segment runs. Merge the partial results this
            # segment produced before the guard fired into the run's results,
            # so the caller sees everything that was actually done.
            logger.info(f"Halted at [[halt:{halted.slot}]]: {halted.reason}")
            partial = getattr(halted.results, "results", None) or {}
            for key, seg_result in partial.items():
                final[key] = seg_result
            halted.results = final
            if on_halt == "raise":
                raise
            return final

        except Exception as e:
            logger.error(f"Batch {batch} error: {e}")
            raise

        # stop_at: the requested final slot is done -> skip any later segments entirely
        if stop_at and stop_at in final.results:
            break

    logger.debug(f"\n\n{LC.GREEN}Chatter Response: {final.response}{LC.RESET}\n\n")
    return final


async def complete_async(
    multipart_prompt: str,
    context: Dict[str, Any] = {},
    *,
    model: Optional[LLM] = None,
    credentials: Optional[LLMCredentials] = None,
    spec: Optional[ModelSpec] = None,
    registry: Optional[Union[ModelRegistry, List[ModelSpec]]] = None,
    extra_kwargs: Optional[Dict[str, Any]] = None,
    template_path: Optional[Path] = None,
    include_paths: Optional[List[Path]] = None,
    strict_undefined: bool = False,
    strict_params: bool = False,
    stop_at: Optional[str] = None,
    on_halt: OnHalt = "raise",
    tools: Optional[Sequence[ToolLike]] = None,
    deps: Any = None,
    deps_type: Optional[type] = None,
    limits: Optional[UsageLimits] = None,
    image_max_side: Optional[int] = None,
    max_images: Optional[int] = None,
    image_detail: Optional[ImageDetail] = None,
) -> StruckdownResult:
    """
    Process a struckdown template with one context.

    For many contexts in parallel, use complete_batch_async().

    Example:
        result = await complete_async("tell a joke about {{topic}} [[joke]]", {"topic": "cats"})

    Args:
        multipart_prompt: Struckdown template string
        context: Variables for the template
        model: LLM configuration (default: LLM() reads DEFAULT_LLM)
        credentials: API credentials -- required; pass explicitly, or via spec/registry,
            or use LLMCredentials.from_env() for env-based config
        spec: ModelSpec combining model + credentials (alternative to model/credentials)
        registry: ModelRegistry, or a list of ModelSpec, for alias resolution and per-slot
            `model=` options (alternative to model/credentials)
        extra_kwargs: Additional LLM parameters
        template_path: Path to template file (for includes)
        include_paths: Additional directories to search for <include> files
        strict_undefined: If True, raise error when template variables not found
        image_max_side: Images are resized to at most this many px on the long side (default 2048)
        max_images: Most images allowed in one request, counting earlier turns (default 50)
        image_detail: Detail setting sent with each image (default "auto"; see attach())
    """
    if isinstance(context, list):
        raise TypeError("complete() takes one context dict; use complete_batch() for a list")
    _check_caller_settings(extra_kwargs)
    model, credentials = _resolve_spec_kwargs(model, credentials, spec, registry)
    return await _complete_single_async(
        multipart_prompt=multipart_prompt,
        context=context,
        model=model,
        credentials=credentials,
        extra_kwargs=extra_kwargs,
        template_path=template_path,
        include_paths=include_paths,
        strict_undefined=strict_undefined,
        strict_params=strict_params,
        stop_at=stop_at,
        on_halt=on_halt,
        tools=tools,
        deps=deps,
        deps_type=deps_type,
        limits=limits,
        image_max_side=image_max_side,
        max_images=max_images,
        image_detail=image_detail,
    )


def complete(
    multipart_prompt: str,
    context: Dict[str, Any] = {},
    *,
    model: Optional[LLM] = None,
    credentials: Optional[LLMCredentials] = None,
    spec: Optional[ModelSpec] = None,
    registry: Optional[Union[ModelRegistry, List[ModelSpec]]] = None,
    extra_kwargs: Optional[Dict[str, Any]] = None,
    template_path: Optional[Path] = None,
    include_paths: Optional[List[Path]] = None,
    strict_undefined: bool = False,
    strict_params: bool = False,
    stop_at: Optional[str] = None,
    on_halt: OnHalt = "raise",
    tools: Optional[Sequence[ToolLike]] = None,
    deps: Any = None,
    deps_type: Optional[type] = None,
    limits: Optional[UsageLimits] = None,
    image_max_side: Optional[int] = None,
    max_images: Optional[int] = None,
    image_detail: Optional[ImageDetail] = None,
) -> StruckdownResult:
    """Synchronous wrapper for complete_async.

    Usage records made inside the run are dispatched here, in the caller's
    thread once the loop has finished, whether or not it raised (see
    ``ledger.held_usage``).
    """
    with held_usage():
        return anyio.run(
            partial(
                complete_async,
                multipart_prompt,
                context,
                model=model,
                credentials=credentials,
                spec=spec,
                registry=registry,
                extra_kwargs=extra_kwargs,
                template_path=template_path,
                include_paths=include_paths,
                strict_undefined=strict_undefined,
                strict_params=strict_params,
                stop_at=stop_at,
                on_halt=on_halt,
                tools=tools,
                deps=deps,
                deps_type=deps_type,
                limits=limits,
                image_max_side=image_max_side,
                max_images=max_images,
                image_detail=image_detail,
            )
        )


async def complete_batch_async(
    multipart_prompt: str,
    contexts: Sequence[Dict[str, Any]],
    *,
    model: Optional[LLM] = None,
    credentials: Optional[LLMCredentials] = None,
    spec: Optional[ModelSpec] = None,
    registry: Optional[Union[ModelRegistry, List[ModelSpec]]] = None,
    extra_kwargs: Optional[Dict[str, Any]] = None,
    template_path: Optional[Path] = None,
    include_paths: Optional[List[Path]] = None,
    strict_undefined: bool = False,
    strict_params: bool = False,
    max_concurrent: Optional[int] = None,
    on_complete: Optional[Callable[[int, Union[StruckdownResult, Exception]], None]] = None,
    stop_at: Optional[str] = None,
    on_halt: OnHalt = "raise",
    tools: Optional[Sequence[ToolLike]] = None,
    deps: Any = None,
    deps_type: Optional[type] = None,
    limits: Optional[UsageLimits] = None,
    image_max_side: Optional[int] = None,
    max_images: Optional[int] = None,
    image_detail: Optional[ImageDetail] = None,
) -> List[Union[StruckdownResult, Exception]]:
    """
    Process a struckdown template once per context, in parallel.

    A context that fails does not stop the others: its exception takes its place
    in the returned list, which is in the order of ``contexts``.

    Example:
        results = await complete_batch_async(
            "tell a joke about {{topic}} [[joke]]",
            [{"topic": "cats"}, {"topic": "dogs"}],
        )

    Args:
        contexts: One dict of template variables per run
        max_concurrent: Most runs at once (default: SD_MAX_CONCURRENCY)
        on_complete: Called with (index, result or exception) as each run finishes

    Other arguments are as for complete_async().
    """
    _check_caller_settings(extra_kwargs)
    model, credentials = _resolve_spec_kwargs(model, credentials, spec, registry)
    sem = anyio.Semaphore(max_concurrent) if max_concurrent else get_llm_semaphore()
    results: List[Union[StruckdownResult, Exception]] = [None] * len(contexts)

    async def run_and_store(index: int, context: Dict[str, Any]) -> None:
        async with sem:
            try:
                result = await _complete_single_async(
                    multipart_prompt=multipart_prompt,
                    context=context,
                    model=model,
                    credentials=credentials,
                    extra_kwargs=extra_kwargs,
                    template_path=template_path,
                    include_paths=include_paths,
                    strict_undefined=strict_undefined,
                    strict_params=strict_params,
                    stop_at=stop_at,
                    on_halt=on_halt,
                    tools=tools,
                    deps=deps,
                    deps_type=deps_type,
                    limits=limits,
                    image_max_side=image_max_side,
                    max_images=max_images,
                    image_detail=image_detail,
                )
            except Exception as e:
                logger.error(f"Error processing context {index}: {e}")
                result = e
            results[index] = result
            if on_complete:
                on_complete(index, result)

    async with anyio.create_task_group() as tg:
        for index, context in enumerate(contexts):
            tg.start_soon(run_and_store, index, context)

    return results


def complete_batch(
    multipart_prompt: str,
    contexts: Sequence[Dict[str, Any]],
    *,
    model: Optional[LLM] = None,
    credentials: Optional[LLMCredentials] = None,
    spec: Optional[ModelSpec] = None,
    registry: Optional[Union[ModelRegistry, List[ModelSpec]]] = None,
    extra_kwargs: Optional[Dict[str, Any]] = None,
    template_path: Optional[Path] = None,
    include_paths: Optional[List[Path]] = None,
    strict_undefined: bool = False,
    strict_params: bool = False,
    max_concurrent: Optional[int] = None,
    on_complete: Optional[Callable[[int, Union[StruckdownResult, Exception]], None]] = None,
    stop_at: Optional[str] = None,
    on_halt: OnHalt = "raise",
    tools: Optional[Sequence[ToolLike]] = None,
    deps: Any = None,
    deps_type: Optional[type] = None,
    limits: Optional[UsageLimits] = None,
    image_max_side: Optional[int] = None,
    max_images: Optional[int] = None,
    image_detail: Optional[ImageDetail] = None,
) -> List[Union[StruckdownResult, Exception]]:
    """Synchronous wrapper for complete_batch_async."""
    with held_usage():
        return anyio.run(
            partial(
                complete_batch_async,
                multipart_prompt,
                contexts,
                model=model,
                credentials=credentials,
                spec=spec,
                registry=registry,
                extra_kwargs=extra_kwargs,
                template_path=template_path,
                include_paths=include_paths,
                strict_undefined=strict_undefined,
                strict_params=strict_params,
                max_concurrent=max_concurrent,
                on_complete=on_complete,
                stop_at=stop_at,
                on_halt=on_halt,
                tools=tools,
                deps=deps,
                deps_type=deps_type,
                limits=limits,
                image_max_side=image_max_side,
                max_images=max_images,
                image_detail=image_detail,
            )
        )


async def complete_incremental_async(
    multipart_prompt: str,
    *,
    model: Optional[LLM] = None,
    credentials: Optional[LLMCredentials] = None,
    context: Dict[str, Any] = {},
    extra_kwargs: Optional[Dict[str, Any]] = None,
    template_path: Optional[Path] = None,
    include_paths: Optional[List[Path]] = None,
    strict_undefined: bool = False,
    stream: bool = True,
    strict_params: bool = False,
    stop_at: Optional[str] = None,
    on_halt: OnHalt = "raise",
    tools: Optional[Sequence[ToolLike]] = None,
    deps: Any = None,
    deps_type: Optional[type] = None,
    limits: Optional[UsageLimits] = None,
    image_max_side: Optional[int] = None,
    max_images: Optional[int] = None,
    image_detail: Optional[ImageDetail] = None,
    spec: Optional[ModelSpec] = None,
    registry: Optional[Union[ModelRegistry, List[ModelSpec]]] = None,
) -> AsyncGenerator[IncrementalEvent, None]:
    """
    Process a struckdown template, yielding events as slots complete.

    This is the incremental (generator) version of complete_async. It yields
    events after each slot completion, allowing consumers to display progress
    in real-time. Independent segments are processed in parallel.

    Example:
        async for event in complete_incremental_async("tell a joke [[joke]]"):
            if event.type == "slot_completed":
                print(f"{event.slot_key}: {event.result.output}")

    Args:
        multipart_prompt: Struckdown template string
        model: LLM configuration (default: LLM() reads DEFAULT_LLM)
        credentials: API credentials -- required; pass explicitly, or via spec/registry,
            or use LLMCredentials.from_env() for env-based config
        context: Initial context variables
        extra_kwargs: Additional LLM parameters
        template_path: Path to template file (for includes)
        include_paths: Additional directories to search for <include> files
        strict_undefined: If True, raise error when template variables not found

    Yields:
        IncrementalEvent objects:
        - SlotCompleted: after each slot is filled
        - CheckpointReached: after a <checkpoint> boundary
        - ProcessingComplete: final event with aggregated StruckdownResult
        - ProcessingError: if an error occurs (includes partial results)
    """
    _check_caller_settings(extra_kwargs)
    new_image_scope(image_max_side, max_images, image_detail)
    import asyncio

    from .segment_processor import (extract_header_message,
                                    extract_system_message)

    model, credentials = _resolve_spec_kwargs(model, credentials, spec, registry)

    if model is None:
        model = LLM()

    logger.debug(
        f"\n\n{LC.ORANGE}Chatter Incremental Prompt: {multipart_prompt}{LC.RESET}\n\n"
    )

    compiled = _compile(multipart_prompt, template_path, include_paths)
    raw_segments = compiled.segments
    template_meta = compiled.frontmatter.meta or None
    check_frontmatter_models(template_meta)

    # EXECUTION TIME: Process segments in batches (parallel within each batch)
    all_results = _new_result(compiled)
    keys = compiled.output_keys
    accumulated_context = compiled.context(context)
    # slot_key -> segment_index for slots that have started streaming and not
    # yet completed; they are retracted if the run fails partway through.
    streaming_slots: Dict[str, int] = {}

    # Track global system messages (persist across checkpoints)
    accumulated_globals: List[str] = []
    # Track global header messages (persist across checkpoints, sent as user role)
    accumulated_header_globals: List[str] = []

    # Pre-extract system/header messages and analyze each segment
    segment_data = []
    for seg_idx, (raw_segment_text, segment_name) in enumerate(raw_segments):
        system_template, body_after_system = extract_system_message(raw_segment_text)
        header_template, body_template = extract_header_message(body_after_system)
        analysis = analyze_template(body_template)
        segment_data.append(
            {
                "idx": seg_idx,
                "name": segment_name,
                "system_template": system_template,
                "header_template": header_template,
                "body_template": body_template,
                "analysis": analysis,
                "has_slots": len(analysis.slots) > 0,
            }
        )

    # stop_at: find the segment that produces the requested slot; drop every later
    # segment so its slots are never scheduled (segment order == document order).
    stop_seg_idx = None
    if stop_at is not None:
        for data in segment_data:
            if stop_at in {s.key for s in data["analysis"].slots}:
                stop_seg_idx = data["idx"]
                break

    # Build dependency graph from raw segments (only those with slots)
    slots_by_raw_idx = {}
    for data in segment_data:
        if data["has_slots"] and (stop_seg_idx is None or data["idx"] <= stop_seg_idx):
            slots_by_raw_idx[data["idx"]] = {s.key for s in data["analysis"].slots}

    # Build dependency graph
    def get_referenced_vars(body: str) -> set:
        """Get all variable references from template body (Jinja + action params)."""
        return extract_jinja_variables(body) | extract_slot_variable_refs(body)

    def find_dependencies(raw_idx: int, referenced_vars: set) -> set:
        """Find earlier segments that define variables this segment references."""
        return {
            earlier_idx
            for earlier_idx in range(raw_idx)
            if earlier_idx in slots_by_raw_idx
            and referenced_vars & slots_by_raw_idx[earlier_idx]
        }

    raw_dependencies = {
        raw_idx: find_dependencies(
            raw_idx, get_referenced_vars(segment_data[raw_idx]["body_template"])
        )
        for raw_idx in slots_by_raw_idx
    }

    # Build execution plan
    def get_raw_execution_plan():
        remaining = set(raw_dependencies.keys())
        plan = []
        while remaining:
            ready = {
                idx
                for idx in remaining
                if all(dep not in remaining for dep in raw_dependencies[idx])
            }
            if not ready and remaining:
                logger.warning(f"Circular dependency in segments: {remaining}")
                plan.extend([[idx] for idx in remaining])
                break
            plan.append(sorted(ready))
            remaining -= ready
        return plan

    execution_plan = get_raw_execution_plan()
    logger.debug(f"Incremental execution plan (raw indices): {execution_plan}")

    # Process segments without slots first (they just accumulate system/header messages)
    for seg_idx, data in enumerate(segment_data):
        if not data["has_slots"]:
            if data["system_template"]:
                env = ImmutableSandboxedEnvironment(
                    undefined=SilentUndefined, finalize=struckdown_finalize
                )
                rendered_system = env.from_string(data["system_template"]).render(
                    **accumulated_context
                )
                accumulated_globals.append(rendered_system)
            if data["header_template"]:
                env = ImmutableSandboxedEnvironment(
                    undefined=SilentUndefined, finalize=struckdown_finalize
                )
                rendered_header = env.from_string(data["header_template"]).render(
                    **accumulated_context
                )
                accumulated_header_globals.append(rendered_header)

    async def process_segment_collect_events(
        seg_idx: int,
        ctx_snapshot: dict,
        globals_snapshot: list,
        header_globals_snapshot: list,
    ):
        """Process a segment and collect all events."""
        data = segment_data[seg_idx]
        body_template = data["body_template"]

        local_globals = globals_snapshot.copy()
        local_header_globals = header_globals_snapshot.copy()

        if data["system_template"]:
            env = ImmutableSandboxedEnvironment(
                undefined=SilentUndefined, finalize=struckdown_finalize
            )
            rendered_system = env.from_string(data["system_template"]).render(
                **ctx_snapshot
            )
            if rendered_system.strip():
                local_globals.append(rendered_system)

        if data["header_template"]:
            env = ImmutableSandboxedEnvironment(
                undefined=SilentUndefined, finalize=struckdown_finalize
            )
            rendered_header = env.from_string(data["header_template"]).render(
                **ctx_snapshot
            )
            if rendered_header.strip():
                local_header_globals.append(rendered_header)

        events = []
        try:
            async for event in process_segment_with_delta_incremental(
                body_template,
                ctx_snapshot.copy(),
                model,
                credentials,
                analysis=data["analysis"],
                global_system_messages=local_globals,
                global_header_messages=local_header_globals,
                segment_index=seg_idx,
                strict_undefined=strict_undefined,
                strict_params=strict_params,
                stop_at=stop_at,
                template_meta=template_meta,
                **(extra_kwargs or {}),
            ):
                events.append(event)
        except Halted as halted:
            # This segment's events are buffered here, not yielded as they
            # happen, so they would die with this frame. Carry the slots that
            # did finish out on the exception -- they were paid for, and the
            # caller is promised the work done before the guard fired.
            halted.partial_events = events
            raise

        return (
            seg_idx,
            events,
            data["system_template"],
            data["header_template"],
            data["name"],
        )

    try:
        # Process batches according to execution plan
        for batch in execution_plan:
            if len(batch) > 1:
                logger.debug(f"Processing {len(batch)} segments in parallel: {batch}")

            if len(batch) == 1 and stream:
                # single-segment batch: yield events directly for real-time
                # streaming (don't buffer into a list)
                seg_idx = batch[0]
                data = segment_data[seg_idx]
                local_globals = accumulated_globals.copy()
                local_header_globals = accumulated_header_globals.copy()
                if data["system_template"]:
                    env = ImmutableSandboxedEnvironment(
                        undefined=SilentUndefined,
                        finalize=struckdown_finalize,
                    )
                    rendered = env.from_string(
                        data["system_template"]
                    ).render(**accumulated_context)
                    local_globals.append(rendered)
                if data["header_template"]:
                    env = ImmutableSandboxedEnvironment(
                        undefined=SilentUndefined,
                        finalize=struckdown_finalize,
                    )
                    rendered = env.from_string(
                        data["header_template"]
                    ).render(**accumulated_context)
                    local_header_globals.append(rendered)

                slot_events = []
                async for event in process_segment_with_delta_incremental(
                    data["body_template"],
                    accumulated_context.copy(),
                    model,
                    credentials,
                    analysis=data["analysis"],
                    global_system_messages=local_globals,
                    global_header_messages=local_header_globals,
                    segment_index=seg_idx,
                    strict_undefined=strict_undefined,
                    stream=stream,
                    strict_params=strict_params,
                    stop_at=stop_at,
                    tools=tools,
                    deps=deps,
                    deps_type=deps_type,
                    limits=limits,
                    template_meta=template_meta,
                    **(extra_kwargs or {}),
                ):
                    event = _flag_excluded(event, keys)
                    yield event
                    # Track slots whose tokens are already on the consumer's
                    # wire but which have not produced a final value: only
                    # those need retracting if the run fails.
                    if isinstance(event, SlotStreamStart):
                        streaming_slots[event.slot_key] = seg_idx
                    if isinstance(event, SlotCompleted):
                        streaming_slots.pop(event.slot_key, None)
                        all_results[event.slot_key] = event.result
                        slot_events.append(event)

                # synthesise a results list for checkpoint/context update below
                results = [(
                    seg_idx,
                    slot_events,
                    data["system_template"],
                    data["header_template"],
                    data["name"],
                )]
            else:
                # multi-segment batch: collect all events then yield in order.
                # each segment also sees the blocks of earlier-indexed segments in
                # the batch; it adds its own, so they are left out here
                tasks = [
                    process_segment_collect_events(
                        seg_idx,
                        accumulated_context,
                        accumulated_globals
                        + _earlier_blocks(
                            segment_data, batch, seg_idx, "system_template", accumulated_context
                        ),
                        accumulated_header_globals
                        + _earlier_blocks(
                            segment_data, batch, seg_idx, "header_template", accumulated_context
                        ),
                    )
                    for seg_idx in batch
                ]
                results = await asyncio.gather(*tasks)

            # Yield events in segment order for determinism
            # (for streaming single-segment case, events were already yielded above)
            for seg_idx, events, sys_tpl, hdr_tpl, seg_name in sorted(
                results, key=lambda x: x[0]
            ):
                if not (len(batch) == 1 and stream):
                    # only yield events here for non-streaming batches
                    for event in events:
                        if isinstance(event, SlotCompleted):
                            all_results[event.slot_key] = event.result
                        yield _flag_excluded(event, keys)

                # Yield checkpoint event
                yield CheckpointReached(
                    segment_index=seg_idx,
                    segment_name=seg_name,
                    accumulated_results=dict(all_results.results),
                )

                # Accumulate system/header messages
                if sys_tpl:
                    env = ImmutableSandboxedEnvironment(
                        undefined=SilentUndefined, finalize=struckdown_finalize
                    )
                    rendered_system = env.from_string(sys_tpl).render(
                        **accumulated_context
                    )
                    accumulated_globals.append(rendered_system)
                if hdr_tpl:
                    env = ImmutableSandboxedEnvironment(
                        undefined=SilentUndefined, finalize=struckdown_finalize
                    )
                    rendered_header = env.from_string(hdr_tpl).render(
                        **accumulated_context
                    )
                    accumulated_header_globals.append(rendered_header)

                # Update context from this segment's results
                for event in events:
                    if not isinstance(event, SlotCompleted):
                        continue
                    escaped_value, _ = escape_struckdown_syntax(
                        event.result.output, var_name=event.slot_key
                    )
                    accumulated_context[event.slot_key] = escaped_value

            # stop_at: requested final slot done -> don't process later segments
            if stop_at and stop_at in all_results.results:
                break

    except Halted as halted:
        # A guard tripped. Anything streamed was written on the strength of
        # input the guard has now rejected, so retract it before saying so.
        logger.info(f"Halted at [[halt:{halted.slot}]]: {halted.reason}")
        # Recover the buffered results of a segment that was collecting rather
        # than streaming: without this a non-streaming run halts with nothing
        # to bill or log. The events stay unyielded on purpose -- a slot that
        # finished beside the guard was written on input the guard has now
        # rejected, and showing it is exactly what retraction prevents.
        for event in getattr(halted, "partial_events", ()):
            if isinstance(event, SlotCompleted):
                all_results[event.slot_key] = event.result
        for slot_key, seg_idx in streaming_slots.items():
            yield SlotRetracted(
                segment_index=seg_idx, slot_key=slot_key, reason="halted"
            )
        halted.results = all_results
        yield ProcessingComplete(result=all_results, early_termination=True)
        if on_halt == "raise":
            raise
        return

    except Exception as e:
        # exception(), not error(): this catches anything the run raised,
        # including bugs that have nothing to do with the model, and one line
        # of str(e) is not enough to find them from.
        logger.exception(f"Incremental processing error: {e}")
        # Half-streamed slots are on screen and will never be completed.
        # Tell the consumer to drop them before reporting the error.
        for slot_key, seg_idx in streaming_slots.items():
            yield SlotRetracted(
                segment_index=seg_idx, slot_key=slot_key, reason="errored"
            )
        yield ProcessingError(
            segment_index=0,
            slot_key=None,
            error_message=str(e),
            partial_results=all_results,
        )
        return

    logger.debug(
        f"\n\n{LC.GREEN}Chatter Incremental Complete: {all_results.response}{LC.RESET}\n\n"
    )
    yield ProcessingComplete(result=all_results, early_termination=False)


def complete_incremental(
    multipart_prompt: str,
    *,
    model: Optional[LLM] = None,
    credentials: Optional[LLMCredentials] = None,
    context: Dict[str, Any] = {},
    extra_kwargs: Optional[Dict[str, Any]] = None,
    template_path: Optional[Path] = None,
    include_paths: Optional[List[Path]] = None,
    strict_undefined: bool = False,
    stream: bool = False,
    strict_params: bool = False,
    stop_at: Optional[str] = None,
    on_halt: OnHalt = "raise",
    tools: Optional[Sequence[ToolLike]] = None,
    deps: Any = None,
    deps_type: Optional[type] = None,
    limits: Optional[UsageLimits] = None,
    image_max_side: Optional[int] = None,
    max_images: Optional[int] = None,
    image_detail: Optional[ImageDetail] = None,
    spec: Optional[ModelSpec] = None,
    registry: Optional[Union[ModelRegistry, List[ModelSpec]]] = None,
) -> Generator[IncrementalEvent, None, None]:
    """Synchronous wrapper for complete_incremental_async.

    Note: This collects all events then yields them. For true incremental
    processing, use complete_incremental_async() in an async context.
    Streaming is disabled by default since it provides no benefit
    when events are collected synchronously.
    """
    _check_caller_settings(extra_kwargs)
    model, credentials = _resolve_spec_kwargs(model, credentials, spec, registry)

    if model is None:
        model = LLM()

    async def collect():
        return [
            e
            async for e in complete_incremental_async(
                multipart_prompt,
                model=model,
                credentials=credentials,
                context=context,
                extra_kwargs=extra_kwargs,
                template_path=template_path,
                include_paths=include_paths,
                strict_undefined=strict_undefined,
                stream=stream,
                strict_params=strict_params,
                stop_at=stop_at,
                on_halt=on_halt,
                tools=tools,
                deps=deps,
                deps_type=deps_type,
                limits=limits,
                image_max_side=image_max_side,
                max_images=max_images,
                image_detail=image_detail,
                spec=spec,
                registry=registry,
            )
        ]

    with held_usage():
        events = anyio.run(collect)
    yield from events


# Public API exports
__all__ = [
    "ActionNotAllowed",
    "restrict_actions",
    "no_cache",
    "private",
    "is_private",
    # Version
    "__version__",
    # Main entry points
    "complete",
    "complete_async",
    "complete_incremental",
    "complete_incremental_async",
    "complete_batch",
    "complete_batch_async",
    "structured_chat",
    # Conversation storage
    "to_openai_messages",
    "to_pydantic_messages",
    "attach",
    "Attachment",
    "AttachmentList",
    "StruckdownAttachmentError",
    "get_embedding",
    "get_embedding_async",
    "get_cross_encoder_scores",
    "EmbeddingResult",
    "EmbeddingResultList",
    # Transcription / STT
    "transcribe",
    "transcribe_async",
    "TranscriptionResult",
    "set_audio_pricing",
    "probe_audio_duration",
    "validate_audio_for_transcription",
    "AudioValidation",
    # Document extraction
    "extract_text",
    "extract_rows",
    "is_spreadsheet",
    "is_supported",
    "ExtractionError",
    # Incremental events
    "IncrementalEvent",
    "SlotCompleted",
    "CheckpointReached",
    "ProcessingComplete",
    "ProcessingError",
    "SlotRetracted",
    "ThinkingDelta",
    "Halted",
    "readonly",
    # Results
    "SlotResult",
    "StruckdownResult",
    "CostSummary",
    # LLM
    "LLM",
    "LLMCredentials",
    "LLMConfig",
    # Errors (new names)
    "Safe",
    "TemplateError",
    "LLMError",
    "ContentFilterError",
    "RateLimitError",
    "ContextWindowError",
    "AuthError",
    "BadRequestError",
    "ConnectionError",
    "FetchError",
    # Actions
    "Actions",
    "ResponseTypes",
    "ACTION_LOOKUP",
    # Utilities
    "mark_struckdown_safe",
    "escape_struckdown_syntax",
    "escape_context_dict",
    "extract_jinja_variables",
    "progress_tracking",
    "clear_cache",
    # Usage ledger
    "UsageRecord",
    "UsagePayload",
    "CostBreakdown",
    "usage_tracking",
    "register_usage_handler",
    "unregister_usage_handler",
    "set_model_ref",
    # Validation
    "ParsedOptions",
    "parse_options",
    "validate_number_constraints",
    # Template introspection
    "Frontmatter",
    "split_frontmatter",
    "SlotInfo",
    "extract_slots",
    "format_parse_error",
    # Internal (for advanced use)
    "SegmentDependencyGraph",
    "merge_contexts",
    "SilentUndefined",
    "make_strict_undefined",
    "struckdown_finalize",
    "LC",
]
