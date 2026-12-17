"""Struckdown -- structured LLM prompting with template syntax."""
# ruff: noqa: F405  (__all__ names come from _api, loaded on first use)

# Fix SSL certificate issues on macOS with uv-managed Python
# Must be set before any httpx clients are created
import os

try:
    import certifi

    if not os.environ.get("SSL_CERT_FILE"):
        os.environ["SSL_CERT_FILE"] = certifi.where()
except ImportError:
    pass

import warnings

# Version - reads from package metadata (set in pyproject.toml)
try:
    from importlib.metadata import PackageNotFoundError, version

    __version__ = version("struckdown")
except PackageNotFoundError:
    __version__ = "0.0.0+dev"

# Suppress Pydantic serialization warnings from OpenAI/Anthropic SDK completion objects
warnings.filterwarnings("ignore", message=".*Pydantic serializer warnings.*")

# The API lives in struckdown/_api.py and loads on first use of any name from
# it (PEP 562), not at import: importing struckdown, or one of its submodules
# (the ledger, the Django app), would otherwise load pydantic_ai, openai and
# the rest of the LLM stack, about a second. `from struckdown import complete`
# and `struckdown.complete` work as before; so does patching them.
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._api import *  # noqa: F401,F403
    from ._api import (_call_llm_cached, _complete_single_async,  # noqa: F401
                       resolve_includes)


def _load_api():
    # import_module, not `from . import _api`: that form asks this module for
    # `_api` first, which would land back in __getattr__
    from importlib import import_module

    return import_module("struckdown._api")


def __getattr__(name: str):
    if name.startswith("__") or name == "_api":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    api = _load_api()
    if hasattr(api, name):
        return getattr(api, name)
    # a submodule the API imported (struckdown.parsing, struckdown.llm, ...)
    if name in globals():
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(dir(_load_api())))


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
