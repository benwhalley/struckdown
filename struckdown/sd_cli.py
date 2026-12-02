import json
import logging
import os
import random
import string
import sys
import traceback
from functools import partial, reduce
from glob import glob
from pathlib import Path
from typing import List, Optional

import anyio
import typer
from decouple import config as env_config
from jinja2 import meta
from jinja2.sandbox import ImmutableSandboxedEnvironment
from lark.exceptions import UnexpectedCharacters, UnexpectedToken
from rich.console import Console
from rich.progress import (BarColumn, Progress, SpinnerColumn,
                           TaskProgressColumn, TextColumn, TimeRemainingColumn)

from . import (ACTION_LOOKUP, LLM, CostSummary, LLMCredentials, LLMError,
               TemplateError, __version__, complete, complete_async,
               get_embedding, progress_tracking, structured_chat)
from .actions import discover_actions, load_actions
from .attachments import Attachment, AttachmentList, attach, readable
from .errors import Halted
from .output_formatters import render_template, write_output
from .frontmatter import split_frontmatter
from .parsing import find_slots_with_positions
from .type_loader import discover_yaml_types, load_yaml_types
from .url_fetch import is_url, read_input_url

app = typer.Typer(
    help="struckdown: structured conversations with language models",
    # help text is full of [[slot]] examples, which Rich markup would swallow
    rich_markup_mode="markdown",
)

logger = logging.getLogger(__name__)


def format_parse_error(e: UnexpectedToken | UnexpectedCharacters) -> str:
    """Format Lark parse error with user-friendly message."""
    parts = [f"Error: Parse error at line {e.line}, column {e.column}"]

    if hasattr(e, "expected") and e.expected:
        parts.append(f"  Expected: {', '.join(sorted(e.expected))}")

    if hasattr(e, "token"):
        token_type = e.token.type
        token_value = repr(e.token.value)
        # For anonymous tokens, just show the value
        if token_type.startswith("__ANON"):
            parts.append(f"  Got: {token_value}")
        else:
            parts.append(f"  Got: {token_type} ({token_value})")
    elif hasattr(e, "char"):
        parts.append(f"  Got: {repr(e.char)}")

    return "\n".join(parts)


# Concurrency settings - use shared semaphore from llm module
from .llm import MAX_LLM_CONCURRENCY, get_llm_semaphore

MAX_CONCURRENCY = MAX_LLM_CONCURRENCY  # Keep for backward compatibility


def version_callback(value: bool):
    """Print version and exit."""
    if value:
        typer.echo(__version__)
        raise typer.Exit()


@app.callback()
def main(
    version: Optional[bool] = typer.Option(
        None,
        "--version",
        "-V",
        help="Show version and exit",
        callback=version_callback,
        is_eager=True,
    )
):
    """struckdown: structured conversations with language models"""
    pass


def _template_search_paths(prompt_file: Path) -> List[Path]:
    """Where the command line looks for a template's includes."""
    search_paths = [
        prompt_file.parent,
        prompt_file.parent / "templates",
        Path.cwd(),
        Path.cwd() / "includes",
        Path.cwd() / "templates",
        Path.home() / ".struckdown" / "includes",
    ]
    # at minimum, the template's directory
    return [p for p in search_paths if p.exists() and p.is_dir()] or [prompt_file.parent]


def _resolve_template_includes(prompt_file: Path) -> str:
    """Resolve both <include> tags and Jinja2 includes in a template file.

    Args:

        prompt_file: Path to the template file

    Returns:

        The template content with all includes resolved

    Raises:

        Exception: If template rendering fails (e.g., include file not found)
    """
    from jinja2 import FileSystemLoader
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    from struckdown import SilentUndefined
    from struckdown.frontmatter import split_frontmatter
    from struckdown.parsing import DYNAMIC_TOKEN, mask_slot_jinja, resolve_includes

    class BodyLoader(FileSystemLoader):
        """A {% include %}d file without its frontmatter."""

        def get_source(self, environment, template):
            source, filename, uptodate = super().get_source(environment, template)
            return split_frontmatter(source).body, filename, uptodate

    # Read template; its own frontmatter is kept as it is, so line numbers still match the file
    template_text = prompt_file.read_text()
    frontmatter = split_frontmatter(template_text)
    block = template_text[: len(template_text) - len(frontmatter.body)]
    template_text = frontmatter.body

    search_paths = _template_search_paths(prompt_file)

    # First resolve <include src="..."/> tags (compile-time struckdown includes)
    template_text = resolve_includes(template_text, prompt_file.parent, search_paths)

    # Then resolve Jinja2 {% include %} tags
    # NOTE: We don't use struckdown_finalize here because we're just expanding
    # includes, not substituting variables. The struckdown syntax must remain intact.
    env = ImmutableSandboxedEnvironment(undefined=SilentUndefined, loader=BodyLoader(search_paths))
    # rendering with an empty context blanks every {{ }}, which would leave a slot
    # with Jinja in its options as [[pick:x|]]; mask those options and restore them
    masked, dynamic = mask_slot_jinja(template_text)
    rendered = env.from_string(masked).render()
    return block + reduce(
        lambda text, inner: text.replace(
            f"[[{inner.partition('|')[0]}|{DYNAMIC_TOKEN}]]", f"[[{inner}]]"
        ),
        dynamic.values(),
        rendered,
    )


def _thinking_option(value: str) -> str:
    """``--thinking``: one of the six levels, or exit with an error."""
    from .reasoning import THINKING_LEVELS

    if value not in THINKING_LEVELS:
        typer.echo(f"Error: --thinking must be one of {', '.join(THINKING_LEVELS)}", err=True)
        raise typer.Exit(1)
    return value


def auto_prepend_input(prompt: str) -> str:
    """
    Auto-prepend {{input}} to the prompt if no template variables are referenced.

    Logic:
    - If {{input}} or {{content}} is already referenced: do nothing
    - If other placeholders exist (e.g., {{name}}, {{price}}): do nothing
    - If NO placeholders exist at all: prepend {{input}}

    Uses Jinja2's meta.find_undeclared_variables to parse the template
    and detect variable references.
    """
    env = ImmutableSandboxedEnvironment()
    try:
        # Parse the template to find all variable references
        ast = env.parse(prompt)
        variables = meta.find_undeclared_variables(ast)

        # If any template variables exist, don't prepend
        if variables:
            return prompt
        else:
            # Auto-prepend {{input}} if no variables are referenced
            logger.debug("Auto-prepending {{input}} to prompt")
            return f"{{{{input}}}}\n\n{prompt}"
    except Exception as e:
        # If parsing fails, return prompt unchanged
        logger.warning(f"Failed to parse template for auto-prepend: {e}")
        return prompt


def setup_logging(verbosity: int):
    """Set up logging based on verbosity level.

    Levels:

        0 (no -v): WARNING only
        1 (-v): WARNING only (quiet, just outputs)
        2 (-vv): INFO logs
        3+ (-vvv): DEBUG logs
    """
    if verbosity >= 3:
        level = logging.DEBUG
    elif verbosity >= 2:
        level = logging.INFO
    else:
        level = logging.WARNING

    logging.basicConfig(
        level=level,
        format="%(levelname)s: %(message)s",
    )


async def _run_chat_incremental(
    prompt_str: str,
    model: "LLM",
    credentials: "LLMCredentials",
    context: dict,
    extra_kwargs: Optional[dict],
    prompt_file: Optional[Path],
    include_paths: Optional[List[Path]],
    verbose: int,
    show_context: bool,
    stream: bool = True,
    strict_params: bool = False,
    image_options: Optional[dict] = None,
    all_slots: bool = False,
) -> "StruckdownResult":
    """Process prompt incrementally, printing results as slots complete.

    When stream=True, free-text slots are streamed word-by-word to the console. Only the
    template's outputs are printed, unless ``all_slots``.

    Verbosity levels:

        0: just slot outputs (slot_key: output)
        1 (-v): messages list + slot outputs
        2 (-vv): detailed slot info (timing, segment) + messages + outputs
        3+ (-vvv): all above + response schema
    """
    from . import complete_incremental_async
    from .incremental import (CheckpointReached, ProcessingComplete,
                              ProcessingError, SlotCompleted,
                              SlotStreamStart, TokenDelta)
    from .results import StruckdownResult

    final_result = None
    slot_count = 0
    streaming_slot = None  # track which slot is currently streaming
    hidden = set()  # slots that aren't outputs, while they stream

    async for event in complete_incremental_async(
        multipart_prompt=prompt_str,
        model=model,
        credentials=credentials,
        context=context,
        extra_kwargs=extra_kwargs,
        template_path=prompt_file,
        include_paths=include_paths,
        stream=stream,
        strict_params=strict_params,
        **(image_options or {}),
    ):
        if isinstance(event, (SlotStreamStart, SlotCompleted)) and not _shown(event, all_slots):
            hidden.add(event.slot_key)
            slot_count += isinstance(event, SlotCompleted)
            continue

        if isinstance(event, TokenDelta) and event.slot_key in hidden:
            continue

        if isinstance(event, SlotStreamStart):
            # start streaming a slot -- print the label prefix
            streaming_slot = event.slot_key
            sys.stderr.write(f"\033[1m{event.slot_key}\033[0m: ")
            sys.stderr.flush()

        elif isinstance(event, TokenDelta):
            # print incremental text as it arrives
            sys.stderr.write(event.delta)
            sys.stderr.flush()

        elif isinstance(event, SlotCompleted):
            slot_count += 1
            seg_result = event.result

            # if we were streaming this slot, finish the line
            if streaming_slot == event.slot_key:
                sys.stderr.write("\n")
                sys.stderr.flush()
                streaming_slot = None
                # don't re-print the output -- it was already streamed
                # but still handle history
                if event.slot_key == "history":
                    continue

                # verbose headers
                if verbose >= 1:
                    typer.echo(f"  [{event.elapsed_ms:.0f}ms]", err=True)
                continue

            # Skip history slot
            if event.slot_key == "history":
                continue

            # Get messages from completion if available
            request_messages = None
            if seg_result.completion:
                request_messages = seg_result.completion.get("_request_messages")

            # -v and above: show segment header and messages
            if verbose >= 1:
                typer.echo(f"\n{'='*72}")
                typer.echo(f"SLOT: {event.slot_key} (segment {event.segment_index})")
                if verbose >= 2:
                    typer.echo(
                        f"  Elapsed: {event.elapsed_ms:.0f}ms, Cached: {event.was_cached}"
                    )
                typer.echo(f"{'+'*72}\n")

                # Show messages list
                if request_messages:
                    for msg in request_messages:
                        role = msg.get("role", "unknown")
                        content = readable(msg.get("content") or "")
                        typer.echo(f"\033[1m{role}:\033[0m")
                        typer.echo(content)
                        typer.echo()

            # -vvv: show response schema
            if verbose >= 3 and seg_result.response_schema:
                typer.echo("\033[1m\033[33mResponse Schema (Tool):\033[0m")
                schema_summary = seg_result.get_schema_summary()
                typer.echo(f"\033[33m{schema_summary}\033[0m")
                typer.echo()

            # Always show slot output
            if isinstance(seg_result.output, (dict, list)):
                formatted = json.dumps(seg_result.output, indent=2, default=str)
                typer.echo(f"\033[1m{event.slot_key}\033[0m: {formatted}")
            else:
                typer.echo(f"\033[1m{event.slot_key}\033[0m: {seg_result.output}")

        elif isinstance(event, ProcessingComplete):
            final_result = event.result

        elif isinstance(event, ProcessingError):
            # clean up streaming state if error occurs mid-stream
            if streaming_slot:
                sys.stderr.write("\n")
                streaming_slot = None
            raise LLMError(Exception(event.error_message), prompt_str, model.model_name)

    return final_result


def _shown(event, all_slots: bool) -> bool:
    """Whether to print a slot event: outputs always, the other slots with --all-slots."""
    return all_slots or not event.excluded


def _slot_outputs(result, all_slots: bool) -> dict:
    """The template's outputs, or with --all-slots every slot's output."""
    if all_slots:
        return {key: slot.output for key, slot in result.results.items()}
    return dict(result.outputs)


DEFAULT_HISTORY_FILE = Path(".struckdown-chat-history")


def _save_history(history_messages: List[dict], filepath: Path) -> None:
    """Save history messages to file (one line per message, alternating roles)."""
    lines = [msg["content"] for msg in history_messages]
    filepath.write_text("\n".join(lines))


def _load_history(filepath: Path) -> List[dict]:
    """Load history messages from file."""
    from .actions.history import messages_from_text

    if not filepath.exists():
        return []
    return messages_from_text(filepath.read_text())


async def _run_chat_interactive(
    prompt_str: str,
    model: "LLM",
    credentials: "LLMCredentials",
    context: dict,
    extra_kwargs: Optional[dict],
    prompt_file: Optional[Path],
    include_paths: Optional[List[Path]],
    verbose: int,
    show_context: bool,
    history_file: Optional[Path],
    image_options: Optional[dict] = None,
    all_slots: bool = False,
) -> None:
    """Run chat in interactive REPL mode with continuous conversation.

    Verbosity levels:

        0: just slot outputs
        1 (-v): messages list + slot outputs
        2 (-vv): detailed slot info (timing) + messages + outputs
        3+ (-vvv): all above + response schema

    History is saved to .struckdown-chat-history on exit and resumed
    automatically if no --history file is specified.
    """
    from . import complete_incremental_async
    from .incremental import ProcessingComplete, ProcessingError, SlotCompleted

    # Determine which history file to use
    using_default_history = history_file is None
    effective_history_file = history_file or DEFAULT_HISTORY_FILE

    # Initialize in-memory history from file
    history_messages = _load_history(effective_history_file)
    if history_messages and using_default_history:
        typer.echo(f"(resuming from {DEFAULT_HISTORY_FILE})", err=True)

    context["_history_messages"] = history_messages

    try:
        while True:
            # Run the prompt
            final_result = None

            async for event in complete_incremental_async(
                multipart_prompt=prompt_str,
                model=model,
                credentials=credentials,
                context=context,
                extra_kwargs=extra_kwargs,
                template_path=prompt_file,
                include_paths=include_paths,
                **(image_options or {}),
            ):
                if isinstance(event, SlotCompleted):
                    seg_result = event.result

                    # Skip history slot in output, and slots that aren't outputs
                    if event.slot_key == "history" or not _shown(event, all_slots):
                        continue

                    # Get messages from completion if available
                    request_messages = None
                    if seg_result.completion:
                        request_messages = seg_result.completion.get(
                            "_request_messages"
                        )

                    # -v and above: show segment header and messages
                    if verbose >= 1:
                        typer.echo(f"\n{'='*72}")
                        typer.echo(f"SLOT: {event.slot_key}")
                        if verbose >= 2:
                            typer.echo(f"  Elapsed: {event.elapsed_ms:.0f}ms")
                        typer.echo(f"{'+'*72}\n")

                        # Show messages list
                        if request_messages:
                            for msg in request_messages:
                                role = msg.get("role", "unknown")
                                content = msg.get("content", "")
                                typer.echo(f"\033[1m{role}:\033[0m")
                                typer.echo(content)
                                typer.echo()
                    else:
                        typer.echo(f"\n[{event.slot_key}]")

                    # -vvv: show response schema
                    if verbose >= 3 and seg_result.response_schema:
                        typer.echo("\033[1m\033[33mResponse Schema (Tool):\033[0m")
                        schema_summary = seg_result.get_schema_summary()
                        typer.echo(f"\033[33m{schema_summary}\033[0m")
                        typer.echo()

                    # Always show slot output
                    if isinstance(seg_result.output, (dict, list)):
                        formatted = json.dumps(seg_result.output, indent=2, default=str)
                        typer.echo(formatted)
                    else:
                        typer.echo(seg_result.output)

                elif isinstance(event, ProcessingComplete):
                    final_result = event.result

                elif isinstance(event, ProcessingError):
                    typer.echo(f"Error: {event.error_message}", err=True)
                    continue

            if final_result is None:
                typer.echo("Error: No result from prompt processing", err=True)
                break

            # Append last slot output to history as assistant response
            assistant_response = final_result.response
            if assistant_response:
                history_messages.append(
                    {"role": "assistant", "content": str(assistant_response)}
                )

            # Get user input
            try:
                user_input = input("\nyou: ")
            except EOFError:
                typer.echo("\n(exiting)")
                break

            if not user_input.strip():
                typer.echo("(exiting)")
                break

            # Append user message to history
            history_messages.append({"role": "user", "content": user_input.strip()})
            context["_history_messages"] = history_messages

    except KeyboardInterrupt:
        typer.echo("\n(interrupted)")

    finally:
        # Save history on exit
        if history_messages:
            _save_history(history_messages, DEFAULT_HISTORY_FILE)
            typer.echo(f"(saved history to {DEFAULT_HISTORY_FILE})", err=True)


@app.command()
def chat(
    prompt: Optional[List[str]] = typer.Argument(
        None, help="Prompt with slots, e.g. tell a joke [[joke]]"
    ),
    prompt_file: Optional[Path] = typer.Option(
        None, "-p", "--prompt-file", help="Path to file containing the prompt"
    ),
    source: Optional[str] = typer.Option(
        None,
        "-s",
        "--source",
        help="Source file or URL to include as {{source}} in the template",
    ),
    raw_source: bool = typer.Option(
        False,
        "--raw",
        help="When source is a URL, fetch raw HTML instead of extracted markdown",
    ),
    context_vars: Optional[List[str]] = typer.Option(
        None, "-c", "--context", help="Context variable as key=value (can be repeated)"
    ),
    model_name: Optional[str] = typer.Option(
        env_config("DEFAULT_LLM", default=None, cast=str),
        help="Model name as provider:model (e.g. openai:gpt-4o, anthropic:claude-sonnet-4-20250514). "
        "Bare names work with LLM_API_BASE proxy or default to OpenAI.",
    ),
    seed: Optional[int] = typer.Option(
        None,
        "--seed",
        help="Random seed for reproducible outputs (if supported by model)",
    ),
    show_context: bool = typer.Option(False, help="Print the resolved prompt context"),
    verbose: int = typer.Option(
        0,
        "-v",
        "--verbose",
        count=True,
        help="-v: show messages, -vv: detailed + info logs, -vvv: debug",
    ),
    include_paths: Optional[List[Path]] = typer.Option(
        None,
        "-I",
        "--include-path",
        help="Additional directories to search for includes (can be repeated)",
    ),
    type_files: Optional[List[Path]] = typer.Option(
        None,
        "--type",
        help="YAML type definition file or directory (can be repeated)",
    ),
    tools_files: Optional[List[Path]] = typer.Option(
        None,
        "--tools",
        help="Python tools file or directory (can be repeated)",
    ),
    history_file: Optional[Path] = typer.Option(
        None,
        "--history",
        help="Conversation history file for @history action (line per turn, alternating roles)",
    ),
    evidence_dirs: Optional[List[Path]] = typer.Option(
        None,
        "--evidence",
        help="Folder of .txt/.md files for @evidence to search (repeatable)",
    ),
    interactive: bool = typer.Option(
        False,
        "--interactive",
        "-i",
        help="Run in interactive mode with continuous conversation",
    ),
    all_slots: bool = typer.Option(
        False,
        "--all-slots",
        help="Print every slot, not only the template's outputs (its frontmatter's "
        "returns / excludes)",
    ),
    data_file: Optional[str] = typer.Option(
        None,
        "-d",
        "--data",
        help="JSON file to load as context data. Use 'file.json' for {{data.key}} or 'key=file.json' for {{data.key.subkey}}",
    ),
    output_file: Optional[Path] = typer.Option(
        None,
        "-o",
        "--output",
        help="Write results as JSON to file (dict with slot keys)",
    ),
    debug_api: bool = typer.Option(
        False,
        "--debug-api",
        help="Log full API requests (messages + tools schema) as JSON",
    ),
    dump_dir: Optional[Path] = typer.Option(
        None,
        "--dump",
        help="Directory to save API call JSON files (one per slot, named {slot_name}.json)",
    ),
    thinking: Optional[str] = typer.Option(
        None,
        "--thinking",
        help="Thinking/reasoning level: off, minimal, low, medium, high, xhigh",
    ),
    no_stream: bool = typer.Option(
        False,
        "--no-stream",
        help="Disable streaming output (useful for models that struggle with structured streaming)",
    ),
    strict_params: bool = typer.Option(
        False,
        "--strict-params",
        help="Raise error on unsupported LLM parameters instead of warning",
    ),
    attach_vars: Optional[List[str]] = typer.Option(
        None,
        "--attach",
        help="Attach an image as a context variable: name=path.jpg (repeatable). "
        "A glob (name='scans/*.jpg') gives a list of images.",
    ),
    image_max_side: Optional[int] = typer.Option(
        None, "--image-max-side", help="Resize images to at most this many px (default 2048)"
    ),
    max_images: Optional[int] = typer.Option(
        None, "--max-images", help="Most images in one request, counting earlier turns (default 50)"
    ),
    image_detail: Optional[str] = typer.Option(
        None, "--image-detail", help="Detail setting sent with images: auto, low, high or original"
    ),
):
    """
    Run a single complete prompt (interactive mode).

    Model names use the provider:model format (pydantic-ai convention):

        openai:gpt-4o, anthropic:claude-sonnet-4-20250514, google-gla:gemini-2.0-flash,
        mistral:mistral-large-latest, ollama:llama3, azure:gpt-4o

    When LLM_API_BASE is set, all requests go through that proxy and provider
    prefixes are stripped. Bare model names (no prefix) default to OpenAI.

    Examples:

        sd chat "tell a joke [[joke]]"
        sd chat "joke [[joke]]" --model-name anthropic:claude-sonnet-4-20250514
        sd chat "Describe {{ photo }} [[description]]" --attach photo=IMG_1.jpg
        cat prompt.sd | sd chat
        sd chat -p prompt.sd
        sd chat -p prompt.sd -s input.txt       # {{source}} available in template
        sd chat -p prompt.sd -c topic=sun       # {{topic}} = "sun"
        sd chat -p prompt.sd -c x=1 -c y=2      # multiple context vars
        sd chat -p prompt.sd -d data.json       # {{data.key}} from JSON file
        sd chat -p prompt.sd -d summary=data.json  # {{data.summary.key}} from JSON file
        sd chat -p prompt.sd -o result.json     # write slot outputs as JSON
        sd chat -p prompt.sd -I ./includes      # search ./includes for <include> files
        sd chat -p prompt.sd --history conv.txt # use @history action with this file
        sd chat -p prompt.sd --debug-api        # log full API requests
        sd chat -p prompt.sd --dump ./api_calls # save API call details to dir/
    """
    setup_logging(verbose)
    logger = logging.getLogger(__name__)

    # Enable API request logging if requested
    if debug_api:
        from struckdown.llm import enable_api_debug

        enable_api_debug()

    # load custom actions
    if tools_files:
        loaded_actions = load_actions(tools_files)
        if verbose and loaded_actions:
            typer.echo(f"Loaded actions: {', '.join(loaded_actions)}", err=True)

    # auto-discover types/ and actions/ directories
    discovered_types = discover_yaml_types(template_path=prompt_file)
    discovered_actions = discover_actions(template_path=prompt_file)
    if verbose:
        if discovered_types:
            typer.echo(f"Discovered types: {', '.join(discovered_types)}", err=True)
        if discovered_actions:
            typer.echo(f"Discovered actions: {', '.join(discovered_actions)}", err=True)

    # explicit type files last, so they win over discovered ones
    if type_files:
        loaded_types = load_yaml_types(type_files)
        if verbose and loaded_types:
            typer.echo(f"Loaded types: {', '.join(loaded_types)}", err=True)

    # Determine prompt source
    prompt_str = None

    if prompt_file:
        # Read from prompt file
        if not prompt_file.exists():
            typer.echo(f"Error: Prompt file not found: {prompt_file}", err=True)
            raise typer.Exit(1)
        prompt_str = prompt_file.read_text(encoding="utf-8")
    elif prompt:
        # Use positional arguments
        prompt_str = " ".join(prompt)
    elif not sys.stdin.isatty():
        # Read from stdin
        stdin_content = sys.stdin.read()
        if not stdin_content.strip():
            typer.echo("Error: stdin is empty", err=True)
            raise typer.Exit(1)
        prompt_str = stdin_content.strip()
    else:
        typer.echo(
            "Error: No prompt provided. Use a positional argument, -p/--prompt-file, or pipe to stdin.",
            err=True,
        )
        raise typer.Exit(1)
    credentials = LLMCredentials.from_env()
    model = LLM(model_name=model_name)

    # build extra_kwargs for API parameters
    extra_kwargs = {}
    if seed is not None:
        extra_kwargs["seed"] = seed
    if thinking is not None:
        extra_kwargs["thinking"] = _thinking_option(thinking)

    # build context from source file/URL and context variables
    context = {}
    if source:
        from urllib.parse import urlparse

        from struckdown.actions import fetch_and_parse, is_url

        source_path = Path(source)
        if source_path.exists():
            # Treat as local file (prioritise local files over URLs)
            source_content = _read_document_text(source_path)
            context["source"] = source_content
            context["input"] = source_content
            context["content"] = source_content
            context["filename"] = str(source_path)
            context["basename"] = source_path.stem
        elif is_url(source):
            # Fetch URL content
            from struckdown.errors import FetchError

            typer.echo(f"Fetching URL: {source}", err=True)
            try:
                source_content = fetch_and_parse(source, raw=raw_source)
            except FetchError as e:
                typer.echo(f"Error: {e}", err=True)
                raise typer.Exit(1)
            context["source"] = source_content
            context["input"] = source_content
            context["content"] = source_content
            context["url"] = source
            context["filename"] = source
            # Extract last path component as basename
            path = urlparse(source).path
            context["basename"] = path.split("/")[-1] if path else "index"
        else:
            typer.echo(f"Error: Source not found: {source}", err=True)
            raise typer.Exit(1)

    # parse context variables from -c key=value options
    if context_vars:
        for var in context_vars:
            if "=" not in var:
                typer.echo(
                    f"Error: Context variable must be key=value format: {var}", err=True
                )
                raise typer.Exit(1)
            key, value = var.split("=", 1)
            context[key.strip()] = value.strip()

    # images: --attach name=path (a glob gives a list)
    for var in attach_vars or []:
        if "=" not in var:
            typer.echo(f"Error: --attach must be name=path format: {var}", err=True)
            raise typer.Exit(1)
        key, pattern = (x.strip() for x in var.split("=", 1))
        if any(c in pattern for c in "*?["):
            paths = sorted(glob(os.path.expanduser(pattern)))
            if not paths:
                typer.echo(f"Error: --attach {key}: no files match {pattern}", err=True)
                raise typer.Exit(1)
            context[key] = attach(paths)
        else:
            context[key] = attach(pattern)
    image_options = {
        "image_max_side": image_max_side,
        "max_images": max_images,
        "image_detail": image_detail,
    }

    # load evidence here: @evidence only searches what is in the context
    if evidence_dirs:
        from .actions.evidence import load_evidence

        context["_evidence_store"] = load_evidence(evidence_dirs)

    # read the history file here: @history only takes messages from the context
    if history_file:
        if not history_file.exists():
            typer.echo(f"Error: History file not found: {history_file}", err=True)
            raise typer.Exit(1)
        context["_history_messages"] = _load_history(history_file)

    # load JSON data file as context["data"] or context["data"][key]
    if data_file:
        # parse optional key name: "key=file.json" or just "file.json"
        if "=" in data_file:
            data_key, data_path_str = data_file.split("=", 1)
            data_key = data_key.strip()
        else:
            data_key = None
            data_path_str = data_file
        data_path = Path(data_path_str.strip())
        if not data_path.exists():
            typer.echo(f"Error: Data file not found: {data_path}", err=True)
            raise typer.Exit(1)
        try:
            with open(data_path, "r", encoding="utf-8") as f:
                data_content = json.load(f)
            if data_key:
                # nest under data.key
                context["data"] = {data_key: data_content}
            else:
                # put directly under data
                context["data"] = data_content
        except json.JSONDecodeError as e:
            typer.echo(f"Error: Invalid JSON in {data_path}: {e}", err=True)
            raise typer.Exit(1)

    # Build include paths: cwd/templates as default, plus any user-provided -I paths
    all_include_paths = []
    if (Path.cwd() / "templates").is_dir():
        all_include_paths.append(Path.cwd() / "templates")
    if include_paths:
        all_include_paths.extend(include_paths)

    try:
        if interactive:
            # Interactive mode - continuous conversation
            anyio.run(
                _run_chat_interactive,
                prompt_str,
                model,
                credentials,
                context,
                extra_kwargs if extra_kwargs else None,
                prompt_file,
                all_include_paths if all_include_paths else None,
                verbose,
                show_context,
                history_file,
                image_options,
                all_slots,
            )
            return  # Exit after interactive session
        else:
            # Single-run mode (existing behaviour)
            result = anyio.run(
                partial(
                    _run_chat_incremental,
                    prompt_str,
                    model,
                    credentials,
                    context,
                    extra_kwargs if extra_kwargs else None,
                    prompt_file,
                    all_include_paths if all_include_paths else None,
                    verbose,
                    show_context,
                    stream=not no_stream,
                    strict_params=strict_params,
                    image_options=image_options,
                    all_slots=all_slots,
                )
            )
    except TemplateError as e:
        e.template_path = prompt_file
        typer.echo(str(e), err=True)
        if verbose:
            typer.echo("\n" + traceback.format_exc(), err=True)
        raise typer.Exit(1)
    except LLMError as e:
        typer.echo(str(e), err=True)
        if verbose:
            typer.echo("\n" + traceback.format_exc(), err=True)
        raise typer.Exit(1)
    except FileNotFoundError as e:
        typer.echo(f"Error: {e}", err=True)
        if verbose:
            typer.echo("\n" + traceback.format_exc(), err=True)
        raise typer.Exit(1)
    except (UnexpectedToken, UnexpectedCharacters) as e:
        typer.echo(format_parse_error(e), err=True)
        if verbose:
            typer.echo("\n" + traceback.format_exc(), err=True)
        raise typer.Exit(1)
    except Halted as halted:
        # a halt slot tripped: show what ran before the guard fired, then stop
        result = halted.results
        if verbose:
            typer.echo("=" * 80, err=True)
            typer.echo("\033[1m⚠ HALTED\033[0m", err=True)
            typer.echo(f"\033[1mSlot:\033[0m [[halt:{halted.slot}]]", err=True)
            if halted.reason:
                typer.echo(f"\033[1mReason:\033[0m {halted.reason}", err=True)
            typer.echo("=" * 80 + "\n", err=True)
        else:
            typer.echo(
                f"\n\033[1m⚠ Halted\033[0m at [[halt:{halted.slot}]]"
                + (f": {halted.reason}" if halted.reason else ""),
                err=True,
            )

    if show_context:
        typer.echo("\nFinal context:")
        typer.echo(result.outputs)

    # write JSON output if requested
    if output_file:
        output_data = _slot_outputs(result, all_slots)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, default=str)
        typer.echo(f"Wrote {output_file}", err=True)

    # dump API call details if requested
    if dump_dir:
        dump_dir.mkdir(parents=True, exist_ok=True)
        for slot_key, seg_result in result.results.items():
            # Build comprehensive API call record
            # Note: messages are in completion._request_messages
            api_call = {
                "slot_name": slot_key,
                "model": (
                    seg_result.completion.get("model")
                    if seg_result.completion
                    else None
                ),
                "response_schema": seg_result.response_schema,
                "completion": (
                    dict(seg_result.completion) if seg_result.completion else None
                ),
                "output": seg_result.output,
                "prompt": seg_result.prompt,
                "action": seg_result.action,
                "options": seg_result.options,
            }
            # Write to file
            output_path = dump_dir / f"{slot_key}.json"
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(api_call, f, indent=2, default=str)
        typer.echo(f"Dumped {len(result.results)} API calls to {dump_dir}/", err=True)

    # print cost summary to stderr (always visible)
    summary = CostSummary.from_results([result])
    typer.echo(summary.format_summary(), err=True)


def _format_batch_error(error: Exception, index: int, item: dict) -> str:
    """Format a batch processing error with context from the input item."""
    return f"Item {index+1}: {error}"


def _create_error_output(error: Exception, item: dict, keep_inputs: bool) -> dict:
    """Create an output row for a failed item with error columns."""
    error_str = str(error).replace("\n", " ")
    if len(error_str) > 500:
        error_str = error_str[:500] + "..."

    output = {
        "_error": True,
        "_error_class": type(error).__name__,
        "_error_text": error_str,
    }

    if keep_inputs:
        for key, value in item.items():
            if not key.startswith("_"):
                output[key] = value

    return output


def _plain(value):
    """An attached image as its file name, for output files."""
    if isinstance(value, (Attachment, AttachmentList)):
        images = value if isinstance(value, AttachmentList) else [value]
        return ", ".join(a.name or a.sha256[:12] for a in images)
    return value


def _merge_result_with_input(
    item: dict, result, keep_inputs: bool, all_slots: bool = False
) -> dict:
    """
    Merge input data with completion results, handling column name clashes.

    When keep_inputs is True and a completion key matches an input column:
    - Input column is renamed to {key}.data
    - Completion is stored as {key}.predicted

    Also stores _completion_slots metadata listing the actual column names
    where completions were stored (after any renaming).

    Only the template's outputs become columns, unless ``all_slots``.
    """
    outputs = _slot_outputs(result, all_slots)
    # Get completion keys
    completion_keys = set(outputs)

    # Get input keys (excluding internal metadata)
    input_keys = {k for k in item.keys() if not k.startswith("_")}

    # Find clashes
    clashing_keys = completion_keys & input_keys

    # Track actual completion slot names (after renaming)
    completion_slots = []

    if keep_inputs:
        output_item = {}
        for k, v in item.items():
            if k.startswith("_"):
                # Keep internal metadata as-is
                output_item[k] = v
            elif k in clashing_keys:
                output_item[f"{k}.data"] = _plain(v)
            else:
                output_item[k] = _plain(v)
    else:
        output_item = {}
        # Keep filename for traceability
        if "filename" in item:
            output_item["filename"] = item["filename"]

    # Add completion results
    for key, output in outputs.items():
        if key in clashing_keys:
            actual_key = f"{key}.predicted"
            output_item[actual_key] = output
            completion_slots.append(actual_key)
        else:
            output_item[key] = output
            completion_slots.append(key)

    # Store completion slots as metadata
    output_item["_completion_slots"] = completion_slots

    # Add empty error columns for consistent output structure
    output_item["_error"] = False
    output_item["_error_class"] = ""
    output_item["_error_text"] = ""
    output_item["_error_filters"] = ""

    return output_item


async def batch_async(
    prompt: str,
    input_data: List[dict],
    output: Optional[List[Path]],
    keep_inputs: bool,
    template: Optional[Path],
    model_name: Optional[str],
    extra_kwargs: Optional[dict],
    max_concurrent: int,
    verbose: bool,
    quiet: bool,
    template_path: Optional[Path] = None,
    include_paths: Optional[List[Path]] = None,
    compare: Optional[List[str]] = None,
    statsonly: bool = False,
    classification_errors: Optional[int] = None,
    min_n_compare: int = 1,
    estimation_info: Optional[dict] = None,
    all_slots: bool = False,
):
    """
    Async implementation of batch processing with concurrent execution.
    """
    # Process each input
    credentials = LLMCredentials.from_env()
    model = LLM(model_name=model_name)
    results = [None] * len(input_data)
    errors = []

    # cost tracking - collect all StruckdownResults for CostSummary
    complete_results = []
    cost_lock = anyio.Lock()

    # Count slots in prompt to estimate total completions
    slots = find_slots_with_positions(split_frontmatter(prompt).body)
    num_slots = max(1, len(slots))  # At least 1 to avoid division issues
    num_files = len(input_data)
    estimated_completions = num_files * num_slots

    # API call counter for progress display
    api_call_count = [0]  # Use list to allow mutation in nested function

    # Determine if we should show progress bar
    show_progress = not quiet and sys.stderr.isatty()

    # Create console for progress output (always to stderr)
    console = Console(stderr=True)

    # Create semaphore for concurrency control
    sem = anyio.Semaphore(max_concurrent)

    # Process with or without progress bar
    if show_progress:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TimeRemainingColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(
                f"0/{estimated_completions} completions ({num_files} files × {num_slots} slots)",
                total=estimated_completions,
            )

            async with anyio.create_task_group() as tg:
                for idx, input_item in enumerate(input_data):

                    async def run_and_store(
                        index=idx,
                        item=input_item,
                        progress_bar=progress,
                        progress_task=task,
                    ):
                        async with sem:
                            try:
                                # Progress callback for per-API-call updates
                                def on_api_call():
                                    api_call_count[0] += 1
                                    if progress_bar is not None:
                                        progress_bar.update(
                                            progress_task,
                                            advance=1,
                                            description=f"{api_call_count[0]}/{estimated_completions} completions",
                                        )

                                # Execute complete_async with progress tracking
                                # Use strict_undefined to catch column name mismatches
                                with progress_tracking(on_api_call=on_api_call):
                                    result = await complete_async(
                                        multipart_prompt=prompt,
                                        model=model,
                                        credentials=credentials,
                                        context=item,
                                        extra_kwargs=extra_kwargs,
                                        template_path=template_path,
                                        include_paths=include_paths,
                                        strict_undefined=True,
                                    )

                                # collect result for cost tracking
                                async with cost_lock:
                                    complete_results.append(result)

                                # Merge input data with extracted results
                                output_item = _merge_result_with_input(
                                    item, result, keep_inputs, all_slots
                                )
                                results[index] = output_item

                                if verbose:
                                    console.print(
                                        f"Processed item {index+1}/{len(input_data)}: {output_item.get('filename', f'item_{index}')}"
                                    )

                            except Exception as e:
                                error_msg = _format_batch_error(e, index, item)
                                if verbose:
                                    logger.error(f"Batch [{index}] error: {e}")
                                errors.append(error_msg)

                                # create error output row so errors appear in results
                                error_output = _create_error_output(
                                    e, item, keep_inputs
                                )
                                results[index] = error_output

                                if verbose:
                                    import traceback

                                    console.print(traceback.format_exc())

                    tg.start_soon(run_and_store)
    else:
        # No progress bar, just process concurrently
        async with anyio.create_task_group() as tg:
            for idx, input_item in enumerate(input_data):

                async def run_and_store(index=idx, item=input_item):
                    async with sem:
                        try:
                            # Progress callback for per-API-call updates (no progress bar)
                            def on_api_call():
                                api_call_count[0] += 1

                            # Execute complete_async with progress tracking
                            # Use strict_undefined to catch column name mismatches
                            with progress_tracking(on_api_call=on_api_call):
                                result = await complete_async(
                                    multipart_prompt=prompt,
                                    model=model,
                                    credentials=credentials,
                                    context=item,
                                    extra_kwargs=extra_kwargs,
                                    template_path=template_path,
                                    include_paths=include_paths,
                                    strict_undefined=True,
                                )

                            # collect result for cost tracking
                            async with cost_lock:
                                complete_results.append(result)

                            # Merge input data with extracted results
                            output_item = _merge_result_with_input(
                                item, result, keep_inputs, all_slots
                            )
                            results[index] = output_item

                            if verbose:
                                console.print(
                                    f"Processed item {index+1}/{len(input_data)} ({api_call_count[0]} API calls): {output_item.get('filename', f'item_{index}')}"
                                )

                        except Exception as e:
                            error_msg = _format_batch_error(e, index, item)
                            if verbose:
                                logger.error(f"Batch [{index}] error: {e}")
                            errors.append(error_msg)

                            # create error output row so errors appear in results
                            error_output = _create_error_output(e, item, keep_inputs)
                            results[index] = error_output

                            if verbose:
                                import traceback

                                console.print(traceback.format_exc())

                tg.start_soon(run_and_store)

    # print cost summary to stderr (always visible)
    summary = CostSummary.from_results(complete_results)
    typer.echo(summary.format_summary(), err=True)

    # Show cost estimate for full run if --head was used
    if estimation_info and summary.total_cost > 0:
        total_count = estimation_info["total_count"]
        processed_count = estimation_info["processed_count"]
        total_size = estimation_info["total_size"]
        processed_size = estimation_info["processed_size"]

        # Calculate estimate based on size ratio (for text files) or count ratio (for tabular)
        if processed_size > 0 and total_size > processed_size:
            # Use size-weighted estimate for text files
            size_ratio = total_size / processed_size
            estimated_cost = summary.total_cost * size_ratio
            estimated_tokens_in = int(summary.total_prompt_tokens * size_ratio)
            estimated_tokens_out = int(summary.total_completion_tokens * size_ratio)
        else:
            # Use simple count ratio for tabular data
            count_ratio = total_count / processed_count
            estimated_cost = summary.total_cost * count_ratio
            estimated_tokens_in = int(summary.total_prompt_tokens * count_ratio)
            estimated_tokens_out = int(summary.total_completion_tokens * count_ratio)

        typer.echo(
            f"\nEstimated full run ({total_count} items): "
            f"~${estimated_cost:.4f} "
            f"(~{estimated_tokens_in:,} in / ~{estimated_tokens_out:,} out)",
            err=True,
        )

    # Report errors if any
    if errors:
        typer.echo(f"\nCompleted with {len(errors)} error(s):", err=True)
        for error in errors:
            typer.echo(f"  - {error}", err=True)

    # Write output(s)
    if not results or all(r is None for r in results):
        typer.echo("Error: No results produced", err=True)
        raise typer.Exit(1)

    # Filter out None results from errors, keeping input_data aligned
    paired = [(inp, res) for inp, res in zip(input_data, results) if res is not None]
    if paired:
        input_data_filtered, results = zip(*paired)
        input_data_filtered = list(input_data_filtered)
        results = list(results)
    else:
        input_data_filtered = []
        results = []

    # Calculate comparison statistics if requested
    stats = None
    error_examples = None
    if compare:
        from .stats import (calculate_batch_stats, collect_error_examples,
                            format_error_examples, format_stats_table,
                            parse_compare_spec, stats_to_json)

        # Get available column names from data
        input_cols = set()
        result_cols = set()
        completion_slots = set()
        if input_data_filtered:
            input_cols = {
                k for k in input_data_filtered[0].keys() if not k.startswith("_")
            }
        if results:
            result_cols = {k for k in results[0].keys() if not k.startswith("_")}
            # Get completion slots from metadata
            completion_slots = set(results[0].get("_completion_slots", []))

        # Parse and resolve compare specs (handle renamed columns)
        compare_specs = []

        # Handle wildcard: --compare=all finds input columns matching completion slots
        if "all" in compare:
            # For each completion slot, find the matching input column
            for slot in sorted(completion_slots):
                # Get base name (strip .predicted suffix if present)
                if slot.endswith(".predicted"):
                    base_name = slot[:-10]
                else:
                    base_name = slot

                # Find matching input column (either base_name.data or base_name)
                if f"{base_name}.data" in input_cols:
                    compare_specs.append((f"{base_name}.data", slot))
                elif base_name in input_cols:
                    compare_specs.append((base_name, slot))

        # Process explicit specs (non-wildcard)
        for spec in compare:
            if spec == "all":
                continue  # Already handled above
            col, comp = parse_compare_spec(spec)

            # Auto-resolve renamed columns due to clashes
            actual_col = f"{col}.data" if f"{col}.data" in input_cols else col
            actual_comp = (
                f"{comp}.predicted" if f"{comp}.predicted" in result_cols else comp
            )

            compare_specs.append((actual_col, actual_comp))

        stats = calculate_batch_stats(
            input_data_filtered, results, compare_specs, min_n_compare
        )

        # Collect error examples if requested
        if classification_errors is not None:
            max_examples = (
                None if classification_errors == -1 else classification_errors
            )
            error_examples = collect_error_examples(
                input_data_filtered, results, compare_specs, max_per_type=max_examples
            )

        if statsonly:
            # Output only stats as JSON to stdout
            output_data = stats_to_json(stats)
            if error_examples:
                output_data["_error_examples"] = error_examples
            print(json.dumps(output_data, indent=2))
            return

    if output:
        # Write to multiple outputs
        for output_path in output:
            # Check if this is a JSON file
            is_json = str(output_path).lower().endswith(".json")

            if is_json or not template:
                # Use format auto-detection for JSON or when no template specified
                write_output(results, output_path)
            else:
                # Use template rendering for non-JSON outputs when template is specified
                render_template(results, output_path, template)
    elif not compare:
        # No outputs specified and no compare - write results to stdout
        write_output(results, None)

    # Print stats summary if calculated
    if stats:
        # Print to stdout if no output files, stderr otherwise
        err_target = bool(output)

        # Print error examples first (if collected)
        if error_examples:
            typer.echo(format_error_examples(error_examples), err=err_target)

        # Then print confusion matrices / stats table
        typer.echo(format_stats_table(stats), err=err_target)


@app.command()
def batch(
    prompt: Optional[str] = typer.Argument(
        None,
        help="Prompt with slots, e.g. 'extract name [[name]]'. Omit if using --prompt/-p flag.",
    ),
    input_files: Optional[List[str]] = typer.Option(
        None,
        "-i",
        "--input",
        help="Input files or glob patterns (e.g., -i '*.txt' -i 'data.xlsx'). Supports .txt, .json, .csv, .xlsx (each row processed separately). Can be specified multiple times.",
    ),
    prompt_file: Optional[Path] = typer.Option(
        None, "-p", "--prompt", help="Path to file containing the prompt"
    ),
    output: Optional[List[Path]] = typer.Option(
        None,
        "-o",
        "--output",
        help="Output file (format inferred from extension: .json, .csv, .xlsx, .md, .txt). Can be specified multiple times.",
    ),
    keep_inputs: bool = typer.Option(
        False,
        "-k",
        "--keep-inputs",
        help="Include input fields (input, content, source, filename, basename) in output",
    ),
    all_slots: bool = typer.Option(
        False,
        "--all-slots",
        help="Write every slot as a column, not only the template's outputs (its "
        "frontmatter's returns / excludes)",
    ),
    template: Optional[Path] = typer.Option(
        None,
        "--template",
        help="Jinja2 template file to apply to non-JSON outputs",
    ),
    model_name: Optional[str] = typer.Option(
        env_config("DEFAULT_LLM", default=None, cast=str),
        "-m",
        "--model",
        help="LLM model name (overrides DEFAULT_LLM env var)",
    ),
    seed: Optional[int] = typer.Option(
        None,
        "--seed",
        help="Random seed for reproducible outputs (if supported by model)",
    ),
    max_concurrent: int = typer.Option(
        20, "-j", "--concurrency", help="Maximum number of concurrent API requests"
    ),
    verbose: bool = typer.Option(False, "-v", "--verbose", help="Enable debug logging"),
    debug_api: bool = typer.Option(
        False,
        "--debug-api",
        help="Log full API requests and error details",
    ),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Suppress progress output"),
    include_paths: Optional[List[Path]] = typer.Option(
        None,
        "-I",
        "--include-path",
        help="Additional directories to search for includes (can be repeated)",
    ),
    compare: Optional[List[str]] = typer.Option(
        None,
        "-c",
        "--compare",
        help="Compare column to completion for stats. Use 'col' for same-name or 'col=completion' for mapping. Can be repeated.",
    ),
    statsonly: bool = typer.Option(
        False,
        "--statsonly",
        help="Output only comparison statistics as JSON (requires --compare)",
    ),
    head: Optional[int] = typer.Option(
        None,
        "-h",
        "--head",
        help="Limit to first N inputs",
    ),
    classification_errors: Optional[int] = typer.Option(
        None,
        "-e",
        "--classification-errors",
        help="Show examples of misclassifications. Use -e for all, -e N for N examples per error type.",
        is_flag=False,
        flag_value=-1,  # -1 means show all
    ),
    min_n_compare: int = typer.Option(
        1,
        "--min-n-compare",
        help="Minimum ground truth count for a category to be included in aggregate metrics (macro/weighted F1).",
    ),
    type_files: Optional[List[Path]] = typer.Option(
        None,
        "-t",
        "--type",
        help="YAML type definition file or directory (can be repeated)",
    ),
    tools_files: Optional[List[Path]] = typer.Option(
        None,
        "--tools",
        help="Python tools file or directory (can be repeated)",
    ),
    as_image: bool = typer.Option(
        False,
        "--as-image",
        help="Send image files as images: {{ input }} is the image itself, not text read from it",
    ),
    column_map: Optional[List[str]] = typer.Option(
        None,
        "-M",
        "--map",
        help="Map column names for template variables. Use 'target=source' (e.g., -M input=content) or 'name' for same-name copy. Can be repeated.",
    ),
):
    """
    Process multiple inputs in batch mode.

    Examples:

        sd batch -i '*.txt' -p prompt.sd -o results.json
        sd batch -i 'data.json' "welcome for {{name}} [[msg]]"
        cat file.txt | sd batch "extract [[name]]"
        sd batch -i '*.txt' -p prompt.sd -o results.json -o report.html -t template.j2
        sd batch -i '*.txt' -p prompt.sd -I ./includes -o results.json
        sd batch -i data.csv -p prompt.sd -M input=content -o results.json

    Column mapping: Use -M to map CSV/JSON columns to template variables.
    E.g., -M input=content makes {{input}} use the 'content' column.

    Multiple outputs: Use -t flag to apply a Jinja2 template to all non-JSON outputs.
    JSON outputs always use standard JSON format. Without -t, output format is inferred from extension.
    """
    if verbose:
        logging.basicConfig(level=logging.DEBUG)
        logging.getLogger("struckdown").setLevel(logging.DEBUG)

    if debug_api:
        from struckdown.llm import enable_api_debug

        enable_api_debug()

    # load custom tools
    if tools_files:
        loaded_actions = load_actions(tools_files)
        if verbose and loaded_actions:
            typer.echo(f"Loaded actions: {', '.join(loaded_actions)}", err=True)

    # auto-discover types/ and actions/ directories
    discovered_types = discover_yaml_types(template_path=prompt_file)
    discovered_actions = discover_actions(template_path=prompt_file)
    if verbose:
        if discovered_types:
            typer.echo(f"Discovered types: {', '.join(discovered_types)}", err=True)
        if discovered_actions:
            typer.echo(f"Discovered actions: {', '.join(discovered_actions)}", err=True)

    # explicit type files last, so they win over discovered ones
    if type_files:
        loaded_types = load_yaml_types(type_files)
        if verbose and loaded_types:
            typer.echo(f"Loaded types: {', '.join(loaded_types)}", err=True)

    # Validate --statsonly requires --compare
    if statsonly and not compare:
        typer.echo(
            "Error: --statsonly requires at least one --compare option", err=True
        )
        raise typer.Exit(1)

    # Validate template usage
    if template:
        if not output:
            typer.echo(
                "Error: -t/--template requires at least one -o/--output", err=True
            )
            raise typer.Exit(1)

        # Check if there's at least one non-JSON output
        has_non_json = any(
            not str(out_path).lower().endswith(".json") for out_path in output
        )
        if not has_non_json:
            typer.echo(
                "Error: -t/--template requires at least one non-JSON output file",
                err=True,
            )
            raise typer.Exit(1)

        # Validate template file exists
        if not template.exists():
            typer.echo(f"Error: Template file not found: {template}", err=True)
            raise typer.Exit(1)

    # Validate prompt arguments
    if prompt_file and prompt:
        typer.echo(
            "Error: Cannot specify both inline prompt and --prompt file", err=True
        )
        raise typer.Exit(1)

    if not prompt_file and not prompt:
        typer.echo("Error: Must specify either prompt or --prompt file", err=True)
        raise typer.Exit(1)

    # Load prompt from file if specified
    if prompt_file:
        if not prompt_file.exists():
            typer.echo(f"Error: Prompt file not found: {prompt_file}", err=True)
            raise typer.Exit(1)
        prompt = prompt_file.read_text(encoding="utf-8")

    # Auto-prepend {{input}} if not referenced in prompt
    prompt = auto_prepend_input(prompt)

    # Determine input source
    input_data = []

    if input_files:
        # Process file arguments (may include globs and URLs)
        file_paths = []
        url_inputs = []

        for pattern in input_files:
            if is_url(pattern):
                # Handle URLs separately
                url_inputs.append(pattern)
            else:
                # Check if it's a glob pattern or regular file
                matches = glob(pattern, recursive=True)
                if matches:
                    file_paths.extend(matches)
                elif Path(pattern).exists():
                    file_paths.append(pattern)
                else:
                    logger.warning(f"No files matched pattern: {pattern}")

        if not file_paths and not url_inputs:
            typer.echo("Error: No input files or URLs found", err=True)
            raise typer.Exit(1)

        # Process URLs
        for url in url_inputs:
            try:
                input_data.extend(read_input_url(url))
            except Exception as e:
                logger.error(f"Error fetching URL {url}: {e}")
                if verbose:
                    raise

        # Process local files
        for file_path in file_paths:
            path = Path(file_path)
            try:
                if as_image and path.suffix.lower() in IMAGE_EXTENSIONS:
                    input_data.extend(_read_image_file(path))
                else:
                    input_data.extend(_read_input_file(path))
            except Exception as e:
                logger.error(f"Error reading {file_path}: {e}")
                if verbose:
                    raise

    elif not sys.stdin.isatty():
        # Read from stdin
        stdin_content = sys.stdin.read()
        if not stdin_content.strip():
            typer.echo("Error: stdin is empty", err=True)
            raise typer.Exit(1)

        try:
            # Try to parse as JSON
            data = json.loads(stdin_content)
            if isinstance(data, list):
                input_data = data
            elif isinstance(data, dict):
                input_data = [data]
            else:
                typer.echo(
                    f"Error: stdin JSON must be dict or list, got {type(data)}",
                    err=True,
                )
                raise typer.Exit(1)
        except json.JSONDecodeError:
            # Treat as plain text
            input_data = [
                {
                    "input": stdin_content,
                    "content": stdin_content,
                    "filename": "<stdin>",
                }
            ]

    else:
        typer.echo(
            "Error: No input provided (specify files or pipe to stdin)", err=True
        )
        raise typer.Exit(1)

    # Calculate input sizes for cost estimation (before --head filtering)
    def _get_input_size(item: dict) -> int:
        """Get size of input item for cost estimation."""
        # For text files, use content length
        if "content" in item:
            return len(item["content"])
        # For tabular data, estimate from all string values
        return sum(len(str(v)) for v in item.values() if v is not None)

    all_input_sizes = [_get_input_size(item) for item in input_data]
    total_input_count = len(input_data)
    total_input_size = sum(all_input_sizes)

    # Limit to first N inputs if --head specified
    estimation_info = None
    if head is not None and head > 0:
        processed_sizes = all_input_sizes[:head]
        estimation_info = {
            "total_count": total_input_count,
            "processed_count": head,
            "total_size": total_input_size,
            "processed_size": sum(processed_sizes),
        }
        input_data = input_data[:head]

    # Apply column mappings if specified
    if column_map:
        mappings = {}
        for mapping in column_map:
            if "=" in mapping:
                target, source = mapping.split("=", 1)
                mappings[target.strip()] = source.strip()
            else:
                # same-name mapping (just ensures the column exists)
                mappings[mapping.strip()] = mapping.strip()

        for item in input_data:
            for target, source in mappings.items():
                if source in item:
                    item[target] = item[source]
                elif verbose:
                    logger.warning(f"Source column '{source}' not found in input item")

    # build extra_kwargs for API parameters
    extra_kwargs = {}
    if seed is not None:
        extra_kwargs["seed"] = seed

    # Build include paths: cwd/templates as default, plus any user-provided -I paths
    all_include_paths = []
    if (Path.cwd() / "templates").is_dir():
        all_include_paths.append(Path.cwd() / "templates")
    if include_paths:
        all_include_paths.extend(include_paths)

    # Call async batch processing
    anyio.run(
        batch_async,
        prompt,
        input_data,
        output,
        keep_inputs,
        template,
        model_name,
        extra_kwargs,
        max_concurrent,
        verbose,
        quiet,
        prompt_file,  # Pass prompt_file as template_path for includes
        all_include_paths if all_include_paths else None,
        compare,
        statsonly,
        classification_errors,
        min_n_compare,
        estimation_info,
        all_slots,
    )


def _is_spreadsheet(path: Path) -> bool:
    """Check if file is spreadsheet (CSV or XLSX) by extension."""
    return path.suffix.lower() in [".csv", ".xlsx"]


def _extract_spreadsheet_rows(path: Path) -> tuple[List[dict], List[str]]:
    """Extract rows from CSV or XLSX file as list of dictionaries.

    Each row becomes a dictionary with column names as keys.
    NaN values are converted to None.

    Returns:

        (rows, original_columns): rows as dicts and list of original column names
    """
    import pandas as pd

    suffix = path.suffix.lower()

    # Disable default NA parsing to preserve strings like "n/a", "NA" as literal text
    if suffix == ".csv":
        df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    elif suffix == ".xlsx":
        df = pd.read_excel(
            path, engine="openpyxl", keep_default_na=False, na_values=[""]
        )
    else:
        raise ValueError(f"Unsupported spreadsheet format: {suffix}")

    # capture original column names
    original_columns = list(df.columns)

    # convert NaN to None, convert to list of dicts
    rows = df.where(pd.notna(df), None).to_dict("records")

    logger.info(
        f"Loaded {len(rows)} rows from {path.name} with columns: {original_columns}"
    )
    return rows, original_columns


# formats that are not plain text and so need document extraction
BINARY_DOCUMENT_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".doc",
    ".rtf",
    ".odt",
    ".epub",
    ".pptx",
    ".png",
    ".jpg",
    ".jpeg",
    ".tiff",
    ".bmp",
}


def _read_document_text(path: Path) -> str:
    """Read a file as text, extracting markdown from binary document formats.

    PDF/DOCX/RTF/ODT/EPUB/images go through :mod:`struckdown.extract` (which
    needs the ``extract`` extra); everything else is read as plain text with an
    encoding fallback chain.
    """
    from .extract import extract_text, read_text_file

    if path.suffix.lower() in BINARY_DOCUMENT_EXTENSIONS:
        return extract_text(path)
    return read_text_file(path)


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}


def _read_image_file(path: Path) -> List[dict]:
    """An image as a batch item: ``{{ input }}`` (and ``{{ image }}``) is the image."""
    image = attach(path)
    return [{"input": image, "image": image, "filename": str(path), "basename": path.stem}]


def _read_input_file(path: Path) -> List[dict]:
    """
    Read an input file and return a list of input items.

    For spreadsheets (CSV/XLSX): returns list of dicts, one per row with columns as keys
    For text files: returns [{"input": "...", "content": "...", "filename": "..."}]
    For JSON files:

        - If dict: returns [dict]
        - If list: returns list
    """
    extension = path.suffix.lower()

    # handle spreadsheets (CSV/XLSX)
    if _is_spreadsheet(path):
        rows, original_columns = _extract_spreadsheet_rows(path)
        result = []
        for idx, row_data in enumerate(rows):
            result.append(
                {
                    "_original_columns": original_columns,  # track for output ordering
                    **row_data,  # unpack all column data (original columns only)
                }
            )
        return result

    elif extension == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            # Ensure each item has filename
            for item in data:
                if isinstance(item, dict) and "filename" not in item:
                    item["filename"] = str(path)
            return data
        elif isinstance(data, dict):
            if "filename" not in data:
                data["filename"] = str(path)
            return [data]
        else:
            raise ValueError(f"JSON file must contain dict or list, got {type(data)}")

    else:
        # text file or document (pdf/docx/rtf/...)
        content = _read_document_text(path)

        return [
            {
                "input": content,
                "content": content,
                "source": content,  # alias for compatibility
                "filename": str(path),
                "basename": path.stem,
            }
        ]


@app.command()
def graph(
    prompt_file: Path = typer.Argument(..., help="Path to .sd prompt file"),
    output: Optional[Path] = typer.Option(
        None,
        "-o",
        "--output",
        help="Output file for Mermaid diagram text. If not specified, prints to stdout.",
    ),
):
    """Generate section dependency graph as Mermaid diagram text.

    Creates Mermaid diagram code showing:
    - Section nodes with slot names
    - Dependencies between sections
    - External inputs

    For visual rendering, use 'sd explain -o output.html' instead.

    Examples:

        sd graph prompt.sd                  # Print to stdout
        sd graph prompt.sd -o diagram.mmd   # Write to file
    """
    from .parsing import parse_syntax
    from .visualize import analyze_sections, generate_section_dag

    console = Console()

    # Check input file exists
    if not prompt_file.exists():
        console.print(f"[red]Error: {prompt_file} not found[/red]")
        raise typer.Exit(1)

    # Parse prompt (resolve includes first)
    try:
        template = _resolve_template_includes(prompt_file)
        sections = parse_syntax(template)
    except Exception as e:
        console.print(f"[red]Error parsing prompt: {e}[/red]")
        raise typer.Exit(1)

    # Analyze structure
    structure = analyze_sections(sections)
    typer.echo(
        f"Analyzed: {len(structure['sections'])} sections, "
        f"{len(structure['all_completions'])} completions",
        err=True,
    )

    # Generate simplified section DAG
    mermaid = generate_section_dag(structure)

    if output:
        # Write to file
        output.write_text(mermaid)
        typer.echo(f"✓ Wrote Mermaid diagram to {output}", err=True)
    else:
        # Print to stdout
        print(mermaid)


@app.command()
def explain(
    prompt_file: Path = typer.Argument(..., help="Path to .sd prompt file"),
    output: Optional[Path] = typer.Option(
        None,
        "-o",
        "--output",
        help="Output file (.html for HTML format, otherwise plain text)",
    ),
):
    """Explain prompt structure and display execution plan.

    Parses the struckdown prompt and displays:
    - External inputs required
    - Sections with completion slots
    - Dependencies for each completion
    - Line numbers in source file
    - Any parsing errors

    Examples:

        sd explain prompt.sd
        sd explain prompt.sd -o plan.html
    """
    from .parsing import parse_syntax
    from .visualize import (analyze_sections, build_execution_plan_data,
                            render_execution_plan)

    console = Console()

    # Check input file exists
    if not prompt_file.exists():
        console.print(f"[red]Error: {prompt_file} not found[/red]")
        raise typer.Exit(1)

    # Parse prompt (resolve includes first)
    try:
        template = _resolve_template_includes(prompt_file)
        sections = parse_syntax(template)
        console.print(f"[green]✓[/green] Syntax OK")
    except Exception as e:
        console.print(f"[red]✗ Parsing error:[/red] {e}")
        raise typer.Exit(1)

    # Analyze and build execution plan data
    structure = analyze_sections(sections)
    console.print("Generating summaries of prompts...")
    plan_data = build_execution_plan_data(
        structure, prompt_name=prompt_file.stem, sections_data=sections, summarize=True
    )

    if output:
        # Write to file
        ext = output.suffix.lower()
        if ext in [".html", ".htm"]:
            # Render as HTML
            html_content = render_execution_plan(plan_data, format="html")
            output.write_text(html_content)
            console.print(f"[green]✓[/green] Wrote HTML to {output}")
        else:
            # Render as plain text
            text_content = render_execution_plan(plan_data, format="text")
            output.write_text(text_content)
            console.print(f"[green]✓[/green] Wrote plan to {output}")
    else:
        # Print to stdout
        text_content = render_execution_plan(plan_data, format="text")
        print(text_content)


@app.command()
def check(
    prompt_file: Path = typer.Argument(..., help="Path to .sd template file"),
):
    """Check a template without running it. Makes no model calls.

    Reports errors in the syntax and the frontmatter with their line in the file (the
    frontmatter is read strictly, as a host should on save). Then prints the frontmatter keys
    struckdown reads and those it passes through, each slot's options, the context defaults
    and where each came from, and the inputs the caller must pass.

    Examples:

        sd check prompt.sd
    """
    # check reports near misses itself, once, with their lines
    frontmatter_log = logging.getLogger("struckdown.frontmatter")
    level = frontmatter_log.level
    frontmatter_log.setLevel(logging.ERROR)
    try:
        _check(prompt_file)
    finally:
        frontmatter_log.setLevel(level)


def _check(prompt_file: Path) -> None:
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from lark.exceptions import UnexpectedInput

    from .frontmatter import (context_of, frontmatter_problems, key_lines,
                              near_misses, output_keys, passed_through,
                              read_keys, setting_defaults_for,
                              split_frontmatter, with_slot_defaults)
    from .jinja_utils import extract_jinja_variables
    from .llm import _merge_llm_config_defaults
    from .parsing import (INCLUDE_PATTERN, extract_slot_variable_refs,
                          find_slots_with_positions, get_completion_type,
                          mask_slot_jinja, parse_syntax,
                          resolve_includes_with_context)

    def fail(message) -> None:
        typer.echo(f"✗ {message}", err=True)
        raise typer.Exit(1)

    if not prompt_file.exists():
        fail(f"{prompt_file} not found")
    text = prompt_file.read_text(encoding="utf-8")

    try:
        frontmatter = split_frontmatter(text, strict=True)
        # errors in the file's own text, at lines of the file (an include tag is checked
        # below, with the included text)
        parse_syntax(INCLUDE_PATTERN.sub("", text))
        own = context_of(frontmatter.meta, str(prompt_file))
        resolved, from_includes = resolve_includes_with_context(
            frontmatter.body,
            prompt_file.parent,
            _template_search_paths(prompt_file),
            frozenset(own),
        )
        sections = parse_syntax(resolved)
    except (ValueError, UnexpectedInput, FileNotFoundError) as error:
        fail(error)

    meta = frontmatter.meta
    context_defaults = {**from_includes, **own}
    slot_names = list(dict.fromkeys(key for key, *_ in find_slots_with_positions(resolved)))
    lines = key_lines(text)

    def at(key: str) -> str:
        return f"line {lines[key]}: " if key in lines else ""

    problems = frontmatter_problems(meta, slot_names, context_defaults)
    for key, message in problems:
        typer.echo(f"✗ {at(key)}{message}", err=True)
    if problems:
        raise typer.Exit(1)

    typer.echo(f"✓ {prompt_file}: no errors")
    if meta:
        typer.echo(f"\nFrontmatter (lines 1-{frontmatter.body_line_offset})")
        typer.echo(f"  read by struckdown: {', '.join(read_keys(meta)) or '(none)'}")
        typer.echo(f"  passed through:     {', '.join(map(str, passed_through(meta))) or '(none)'}")
        for key, known in near_misses(meta).items():
            typer.echo(
                f"  ! {at(key)}`{key}` isn't a key struckdown reads: did you mean `{known}`?"
            )
    else:
        typer.echo("\nNo frontmatter")

    outputs = output_keys(meta, slot_names) if meta else None
    body = frontmatter.body
    top_lines = {
        key: frontmatter.body_line_offset + body.count("\n", 0, start) + 1
        for key, start, *_ in reversed(find_slots_with_positions(body))
    }

    def options(part) -> dict:
        if part.is_function:
            return {}
        filled = with_slot_defaults(meta, part) if meta else part
        settings = setting_defaults_for(meta, part) if meta else {}
        return _merge_llm_config_defaults({**settings, **filled.llm_kwargs}, part.return_type)

    typer.echo("\nSlots, with their options (a caller's extra_kwargs would go over the "
               "frontmatter's)")
    for seg in sections:
        for key, part in seg.items():
            where = f"line {top_lines[key]}" if key in top_lines else "included"
            shown = ", ".join(f"{k}={v}" for k, v in options(part).items()) or "-"
            role = "" if outputs is None or key in outputs else "  (not an output)"
            typer.echo(f"  {where:>9}  {key}  [{get_completion_type(part)}]  {shown}{role}")

    if context_defaults:
        typer.echo("\nContext defaults")
        for name, default in context_defaults.items():
            typer.echo(f"  {name} = {default.value!r}  (from {default.source})")

    masked, _ = mask_slot_jinja(resolved)
    used = (extract_jinja_variables(masked) | extract_slot_variable_refs(resolved)) - set(
        ImmutableSandboxedEnvironment().globals
    )
    required = sorted(used - set(context_defaults) - set(slot_names))
    typer.echo(f"\nRequired inputs: {', '.join(required) or '(none)'}")
    for name in context_defaults:
        if name not in used:
            typer.echo(f"  ! context default `{name}` isn't used by the template")


@app.command()
def preview(
    prompt_file: Optional[Path] = typer.Argument(
        None, help="Path to .sd file (reads from stdin if --fragment)"
    ),
    output: Optional[Path] = typer.Option(
        None, "-o", "--output", help="Output HTML file (default: open in browser)"
    ),
    raw: bool = typer.Option(
        False, "--raw", "-r", help="Show raw file without resolving includes"
    ),
    fragment: bool = typer.Option(
        False, "--fragment", "-f", help="Output HTML fragment to stdout (for embedding)"
    ),
):
    """Preview .sd file with syntax highlighting.

    By default resolves all includes and opens the preview in your default browser.
    Use -o to save to a file instead.
    Use --fragment to output just the highlighted HTML (no page wrapper) to stdout.

    Examples:

        sd preview prompt.sd              # Opens in browser (includes resolved)
        sd preview prompt.sd -o out.html  # Saves to file
        sd preview prompt.sd --raw        # Don't resolve includes
        sd preview prompt.sd --fragment   # Output HTML fragment to stdout
        sd preview --fragment < prompt.sd # Fragment from stdin
    """
    import tempfile
    import webbrowser

    from .highlight import (highlight_struckdown_with_system_blocks,
                            render_preview_html)

    console = Console()

    # handle stdin for fragment mode
    if prompt_file is None:
        if not fragment:
            console.print(
                "[red]Error: prompt_file required (or use --fragment with stdin)[/red]"
            )
            raise typer.Exit(1)
        content = sys.stdin.read()
    else:
        if not prompt_file.exists():
            console.print(f"[red]Error: {prompt_file} not found[/red]")
            raise typer.Exit(1)

        # read content (resolve <include> tags by default, but don't execute Jinja)
        if raw:
            content = prompt_file.read_text(encoding="utf-8")
        else:
            from struckdown.parsing import resolve_includes

            try:
                content = prompt_file.read_text(encoding="utf-8")
                # only resolve <include src="..."/> tags, not Jinja {% include %}
                search_paths = [
                    prompt_file.parent,
                    prompt_file.parent / "templates",
                    Path.cwd(),
                    Path.cwd() / "includes",
                    Path.cwd() / "templates",
                ]
                search_paths = [p for p in search_paths if p.exists() and p.is_dir()]
                content = resolve_includes(content, prompt_file.parent, search_paths)
            except Exception as e:
                console.print(f"[red]Error resolving includes:[/red] {e}")
                raise typer.Exit(1)

    # fragment mode: output just highlighted HTML to stdout
    if fragment:
        highlighted = highlight_struckdown_with_system_blocks(content)
        print(highlighted, end="")
        return

    # full preview mode
    html = render_preview_html(
        content, filename=prompt_file.name if prompt_file else "stdin"
    )

    if output:
        output.write_text(html, encoding="utf-8")
        console.print(f"[green]Wrote preview to[/green] {output}")
    else:
        # write to /tmp (more accessible to sandboxed apps) or system temp
        import platform

        if platform.system() == "Darwin":
            temp_dir = Path("/tmp")
        else:
            temp_dir = Path(tempfile.gettempdir())
        temp_path = temp_dir / f'{prompt_file.stem if prompt_file else "preview"}.html'
        temp_path.write_text(html, encoding="utf-8")

        file_url = f"file://{temp_path}"
        webbrowser.open(file_url)

        # copy file to clipboard on macOS
        import subprocess

        system = platform.system()
        if system == "Darwin":
            subprocess.run(
                ["osascript", "-e", f'set the clipboard to POSIX file "{temp_path}"'],
                check=False,
                capture_output=True,
            )

        console.print(f"[green]Opened preview in browser[/green]")
        console.print(f"[dim]{temp_path}[/dim]")


def _warn_lost_context_defaults(prompt_file: Path) -> None:
    """Warn when included files set context defaults that a flattened copy would lose."""
    from .frontmatter import context_of
    from .parsing import resolve_includes_with_context

    frontmatter = split_frontmatter(prompt_file.read_text(encoding="utf-8"))
    own = context_of(frontmatter.meta, str(prompt_file))
    _, from_includes = resolve_includes_with_context(
        frontmatter.body, prompt_file.parent, _template_search_paths(prompt_file), frozenset(own)
    )
    lost = {name: d for name, d in from_includes.items() if name not in own}
    if lost:
        listed = ", ".join(f"{name} (from {d.source})" for name, d in lost.items())
        typer.echo(
            f"Warning: included files set context defaults that the flattened template "
            f"doesn't carry: {listed}. Add them to its frontmatter's `context`.",
            err=True,
        )


@app.command()
def flat(
    prompt_file: Path = typer.Argument(..., help="Path to .sd prompt file"),
    output: Optional[Path] = typer.Option(
        None, "-o", "--output", help="Output file (defaults to stdout)"
    ),
):
    """Flatten template by resolving all {% include %} directives.

    Shows the fully resolved template with all includes expanded.
    Useful for debugging, inspection, and creating self-contained templates.

    Examples:

        sd flat prompt.sd                    # Output to stdout
        sd flat prompt.sd -o flattened.sd    # Save to file
    """
    console = Console()

    # Check input file exists
    if not prompt_file.exists():
        console.print(f"[red]Error: {prompt_file} not found[/red]")
        raise typer.Exit(1)

    # Resolve includes
    try:
        flattened = _resolve_template_includes(prompt_file)
        _warn_lost_context_defaults(prompt_file)

        if output:
            output.write_text(flattened)
            console.print(f"[green]✓[/green] Wrote flattened template to {output}")
        else:
            # Use print() instead of console.print() to avoid Rich markup interpretation
            # which would strip out [[...]] struckdown completion slots
            print(flattened)

    except Exception as e:
        console.print(f"[red]Error rendering template:[/red] {e}")
        raise typer.Exit(1)


@app.command()
def edit(
    path: Optional[Path] = typer.Argument(
        None, help="File or directory to edit (default: current directory as workspace)"
    ),
    port: Optional[int] = typer.Option(
        None,
        "-p",
        "--port",
        help="Port to run server on (default: auto-select from 9000+)",
    ),
    no_browser: bool = typer.Option(
        False, "--no-browser", help="Don't open browser automatically"
    ),
    include: List[Path] = typer.Option(
        [], "-I", "--include", help="Additional include paths for actions and types"
    ),
    reload: bool = typer.Option(
        False,
        "--reload",
        "-r",
        help="Auto-reload server on file changes (development mode)",
    ),
    models: Optional[str] = typer.Option(
        None,
        "--models",
        "-m",
        help="Comma-separated list of allowed models (e.g. 'gpt-4o,gpt-4o-mini')",
    ),
):
    """Open interactive playground for editing struckdown prompts.

    Starts a local web server with a browser-based editor for creating
    and testing struckdown prompts interactively.

    Examples:

        sd edit                     # Open workspace browser for current dir
        sd edit myfile.sd           # Edit specific file
        sd edit ./prompts/          # Open workspace browser for prompts/
        sd edit -p 8080             # Use specific port
        sd edit -I ./custom         # Include custom actions/types
        sd edit --reload            # Auto-reload on file changes
        sd edit --models=gpt-4o,gpt-4o-mini  # Restrict model selector
    """
    import threading
    import webbrowser

    from struckdown.playground import create_app, find_available_port

    console = Console()

    # Determine workspace_dir and prompt_file based on path
    if path is None:
        # No path: use current directory as workspace, no initial file
        workspace_dir = Path.cwd()
        prompt_file = None
    elif path.is_dir():
        # Directory: use as workspace, no initial file
        workspace_dir = path.resolve()
        prompt_file = None
    else:
        # File: use parent as workspace, file as initial
        workspace_dir = path.parent.resolve()
        prompt_file = path.resolve()

        # Create file if it doesn't exist
        if not prompt_file.exists():
            prompt_file.write_text("# Your struckdown prompt\n\n[[response]]\n")
            console.print(f"[green]Created[/green] {prompt_file}")

    # Resolve include paths
    include_paths = [p.resolve() for p in include if p.exists()]
    include_paths.append(Path.cwd())

    # Find available port
    if port is None:
        try:
            port = find_available_port()
        except RuntimeError as e:
            console.print(f"[red]Error:[/red] {e}")
            raise typer.Exit(1)

    # Parse allowed models
    allowed_models = None
    if models:
        allowed_models = [m.strip() for m in models.split(",") if m.strip()]

    # Create Flask app
    flask_app = create_app(
        prompt_file=prompt_file,
        workspace_dir=workspace_dir,
        include_paths=include_paths,
        remote_mode=False,
        allowed_models=allowed_models,
    )

    url = f"http://localhost:{port}"
    console.print(f"[green]Playground:[/green] {url}")
    console.print(f"[dim]Workspace: {workspace_dir}[/dim]")
    if prompt_file:
        console.print(f"[dim]Editing: {prompt_file.name}[/dim]")
    if reload:
        console.print("[dim]Auto-reload enabled - watching for file changes[/dim]")
    console.print("[dim]Press Ctrl+C to stop[/dim]")

    if not no_browser and not os.environ.get("WERKZEUG_RUN_MAIN"):
        # Delay browser open slightly to let server start
        # Only open in main process, not in reloader child process
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()

    # Run Flask app (blocks until Ctrl+C)
    try:
        flask_app.run(
            host="localhost",
            port=port,
            debug=reload,
            use_reloader=reload,
            threaded=True,
        )
    except KeyboardInterrupt:
        console.print("\n[dim]Stopped[/dim]")


@app.command()
def serve(
    port: int = typer.Option(
        int(os.environ.get("PORT", 8000)), "-p", "--port",
        help="Port to run server on (default: PORT env var or 8000)",
    ),
    host: str = typer.Option("0.0.0.0", "-h", "--host", help="Host to bind to"),
    api_key: Optional[str] = typer.Option(
        None,
        "--api-key",
        help="Server-side API key (if not set, users must provide their own)",
    ),
    models: Optional[str] = typer.Option(
        None,
        "--models",
        "-m",
        help="Comma-separated list of allowed models (e.g. 'gpt-4o,gpt-4o-mini'). Falls back to STRUCKDOWN_ALLOWED_MODELS env var.",
    ),
):
    """Run playground in remote/server mode for deployment.

    This starts the playground without local file access, suitable for
    hosting as a public web service.

    By default, users must provide their own API keys via the settings panel.
    Use --api-key to provide a server-side key (e.g. for internal deployments).

    Examples:

        sd serve                              # Users provide their own keys
        sd serve --api-key=$MY_API_KEY        # Use server-side key
        sd serve -p 9000                      # Use specific port
        sd serve -h 127.0.0.1                 # Bind to localhost only
        sd serve --models=gpt-4o,gpt-4o-mini  # Restrict to specific models

    Environment variables:

        STRUCKDOWN_ALLOWED_MODELS: Comma-separated list of allowed models
                                   (fallback if --models not provided)

    For production, use with gunicorn:

        gunicorn -w 4 -b 0.0.0.0:8000 \\
            "struckdown.playground:create_app(remote_mode=True)"
    """
    import os

    from struckdown.playground import create_app

    console = Console()

    # Parse allowed models (CLI option takes precedence over env var)
    allowed_models = None
    models_str = models or os.environ.get("STRUCKDOWN_ALLOWED_MODELS")
    if models_str:
        allowed_models = [m.strip() for m in models_str.split(",") if m.strip()]

    # Create Flask app in remote mode
    flask_app = create_app(
        prompt_file=None,
        include_paths=[],
        remote_mode=True,
        server_api_key=api_key,
        allowed_models=allowed_models,
    )

    url = f"http://{host}:{port}"
    console.print(f"[green]Playground (remote mode):[/green] {url}")
    if api_key:
        console.print("[dim]Using server-side API key[/dim]")
    else:
        console.print("[dim]Users must provide their own API keys[/dim]")
    console.print("[dim]Press Ctrl+C to stop[/dim]")

    # Run Flask app (blocks until Ctrl+C)
    try:
        flask_app.run(host=host, port=port, debug=False, threaded=True)
    except KeyboardInterrupt:
        console.print("\n[dim]Stopped[/dim]")


def load_env_file(env_path: Path) -> dict:
    """Load environment variables from .env file.

    Returns:

        Dict of key-value pairs. Empty dict if file missing.
    """
    env_vars = {}
    if env_path.exists():
        with open(env_path, "r") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    # Remove quotes if present
                    value = value.strip().strip('"').strip("'")
                    env_vars[key] = value
    return env_vars


def save_env_file(env_path: Path, env_vars: dict) -> None:
    """Save environment variables to .env file with quoted values."""
    with open(env_path, "w") as f:
        for key, value in env_vars.items():
            # Strip existing quotes to avoid double-quoting
            value = str(value).strip('"').strip("'")
            f.write(f'{key}="{value}"\n')


def check_and_prompt_credentials(cwd: Path) -> tuple:
    """Check for LLM credentials and prompt user if missing.

    Returns:

        Tuple of (api_key, base_url, model_name)
    """
    env_path = cwd / ".env"

    # First check environment variables
    api_key = os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_API_BASE")
    model_name = os.getenv("DEFAULT_LLM")

    # If not in env, check .env file
    if not api_key or not base_url:
        env_vars = load_env_file(env_path)
        api_key = api_key or env_vars.get("LLM_API_KEY")
        base_url = base_url or env_vars.get("LLM_API_BASE")
        model_name = model_name or env_vars.get("DEFAULT_LLM")

    # Prompt for missing credentials
    missing = []
    if not api_key:
        missing.append("LLM_API_KEY")
    if not base_url:
        missing.append("LLM_API_BASE")

    if missing:
        typer.echo("Missing required LLM credentials:", err=True)
        for var in missing:
            typer.echo(f"   - {var}", err=True)

        response = typer.confirm(
            "Would you like to provide them now?", default=True, err=True
        )
        if not response:
            typer.echo("Cannot proceed without LLM credentials", err=True)
            raise typer.Exit(1)

        # Load existing .env vars to preserve them
        env_vars = load_env_file(env_path)

        if not api_key:
            api_key = typer.prompt("Enter LLM_API_KEY", err=True)
            api_key = (
                api_key.strip().strip('"').strip("'")
            )  # strip quotes from user input
            env_vars["LLM_API_KEY"] = api_key

        if not base_url:
            default_url = "https://api.openai.com/v1"
            base_url = typer.prompt("Enter LLM_API_BASE", default=default_url, err=True)
            base_url = (
                base_url.strip().strip('"').strip("'")
            )  # strip quotes from user input
            env_vars["LLM_API_BASE"] = base_url

        if not model_name:
            default_model = "gpt-4.1-mini"
            model_name = typer.prompt(
                "Enter DEFAULT_LLM (model name)", default=default_model, err=True
            )
            model_name = (
                model_name.strip().strip('"').strip("'")
            )  # strip quotes from user input
            env_vars["DEFAULT_LLM"] = model_name

        # Save to .env file
        save_env_file(env_path, env_vars)
        typer.echo(f"✓ Credentials saved to {env_path}", err=True)

        # Set in current process environment
        os.environ["LLM_API_KEY"] = api_key
        os.environ["LLM_API_BASE"] = base_url
        if model_name:
            os.environ["DEFAULT_LLM"] = model_name

    return api_key, base_url, model_name


@app.command()
def test(
    verbose: bool = typer.Option(False, "-v", "--verbose", help="Show detailed output"),
):
    """Test LLM and embedding connections with current settings.

    Verifies that:
    - LLM_API_KEY and LLM_API_BASE are configured
    - LLM API calls work (simple completion test)
    - Embedding API calls work

    If credentials are missing, prompts interactively and saves to .env file.

    Examples:

        sd test                # Test with current settings
        sd test -v             # Verbose output
    """
    from pydantic import BaseModel, Field
    from rich.console import Console

    console = Console()

    # Check and prompt for credentials
    cwd = Path.cwd()
    api_key, base_url, model_name = check_and_prompt_credentials(cwd)

    # Use default model if not set
    if not model_name:
        model_name = "gpt-4.1-mini"

    console.print(f"\n[bold]Testing struckdown configuration[/bold]")
    console.print(f"  API Base: {base_url}")
    console.print(f"  Model: {model_name}")
    console.print()

    credentials = LLMCredentials(api_key=api_key, base_url=base_url)
    model = LLM(model_name=model_name)

    # Test 1: LLM completion
    console.print("Testing LLM completion...")
    try:

        class SimpleResponse(BaseModel):
            answer: str = Field(description="A simple answer")

        result, completion = structured_chat(
            prompt="What is 2+2? Reply with just the number.",
            return_type=SimpleResponse,
            llm=model,
            credentials=credentials,
            max_retries=1,
        )

        console.print(f"  [green]✓[/green] LLM call successful")
        if verbose:
            console.print(f"    Response: {result.answer}")
            if hasattr(completion, "usage"):
                console.print(
                    f"    Tokens: {completion.usage.prompt_tokens} in / {completion.usage.completion_tokens} out"
                )

    except Exception as e:
        console.print(f"  [red]✗[/red] LLM call failed: {e}")
        if verbose:
            import traceback

            console.print(f"    {traceback.format_exc()}")

        # Provide helpful error messages
        error_str = str(e).lower()
        if (
            "authentication" in error_str
            or "api key" in error_str
            or "401" in error_str
        ):
            console.print("\n[yellow]Hint:[/yellow] Check that LLM_API_KEY is correct")
        elif "not found" in error_str or "404" in error_str:
            console.print(
                "\n[yellow]Hint:[/yellow] Check that LLM_API_BASE URL is correct"
            )
        elif "model" in error_str:
            console.print(
                f"\n[yellow]Hint:[/yellow] Check that model '{model_name}' is available at your API endpoint"
            )
        elif "connection" in error_str or "timeout" in error_str:
            console.print(
                f"\n[yellow]Hint:[/yellow] Check network connectivity to {base_url}"
            )

        raise typer.Exit(1)

    # Test 2: Embedding (optional -- some endpoints don't support embeddings)
    console.print("Testing embeddings...")
    embedding_ok = False

    try:
        embeddings = get_embedding(
            [
                "hello",
                "world",
                "".join(random.choices(string.ascii_letters + " ", k=64)),
            ],
            credentials=credentials,
        )

        if embeddings and len(embeddings) > 0 and len(embeddings[0]) > 0:
            console.print(f"  [green]✓[/green] Embedding call successful")
            if verbose:
                console.print(f"    Embedding dimensions: {len(embeddings[0])}")
            embedding_ok = True
        else:
            console.print(
                f"  [yellow]⚠[/yellow] Embedding returned empty result (embeddings may not be supported)"
            )

    except Exception as e:
        console.print(f"  [yellow]⚠[/yellow] Embedding call failed: {e}")
        if verbose:
            import traceback

            console.print(f"    {traceback.format_exc()}")

        # Provide helpful error messages
        error_str = str(e).lower()
        if "connection" in error_str:
            console.print(
                "    [dim]Hint: Your API endpoint may not support the text-embedding-3-large model[/dim]"
            )
        elif "authentication" in error_str or "api key" in error_str:
            console.print(
                "    [dim]Hint: Check that your API key has embedding permissions[/dim]"
            )
        elif "model" in error_str:
            console.print(
                "    [dim]Hint: Check that your API endpoint supports the embedding model[/dim]"
            )

    if embedding_ok:
        console.print("\n[green bold]All tests passed![/green bold]")
    else:
        console.print(
            "\n[green]✓ LLM test passed![/green] (Embeddings not available -- some features may be limited)"
        )
    console.print(f"Configuration saved in: {cwd / '.env'}")


@app.command(name="install-skill")
def install_skill(
    force: bool = typer.Option(
        False, "-f", "--force", help="Overwrite existing skill file"
    ),
):
    """Install the Struckdown skills for Claude Code.

    Copies them to ~/.claude/commands/: /struckdown (writing prompts) and
    /struckdown-api-routes (prompts served as APIs by the Django contrib app).

    The skill helps write well-engineered Struckdown prompts by:
    - Gathering requirements through conversation
    - Using appropriate slot types and constraints
    - Testing prompts with sample data
    - Suggesting batch processing commands

    Examples:

        sd install-skill           # Install the skill
        sd install-skill --force   # Overwrite existing
    """
    from importlib.resources import files

    console = Console()
    claude_commands_dir = Path.home() / ".claude" / "commands"
    claude_commands_dir.mkdir(parents=True, exist_ok=True)

    # command name -> bundled file
    skills = {
        "struckdown.md": "struckdown-skill.md",
        "struckdown-api-routes.md": "struckdown-api-routes-skill.md",
    }
    for dest_name, source_name in skills.items():
        skill_dest = claude_commands_dir / dest_name
        if skill_dest.exists() and not force:
            console.print(f"[yellow]Already installed:[/yellow] {skill_dest} (--force to overwrite)")
            continue
        try:
            skill_dest.write_text(files("struckdown.claude").joinpath(source_name).read_text())
        except Exception as e:
            console.print(f"[red]Error:[/red] Could not install {dest_name}: {e}")
            raise typer.Exit(1)
        console.print(f"[green]✓[/green] Installed {skill_dest}")

    console.print()
    console.print("In Claude Code:")
    console.print("  /struckdown extract contact details from business cards")
    console.print("  /struckdown-api-routes a page where students check their essay plan")

@app.command(name="install-vscode")
def install_vscode(
    force: bool = typer.Option(
        False, "-f", "--force", help="Overwrite existing installation"
    ),
):
    """Install the Struckdown VS Code extension.

    Copies the extension to ~/.vscode/extensions/ for syntax highlighting
    and themes for .sd and .soak files.

    Examples:

        sd install-vscode           # Install the extension
        sd install-vscode --force   # Overwrite existing
    """
    import shutil
    from importlib.resources import files

    console = Console()

    # Source: bundled with package
    try:
        vscode_source = files("struckdown").joinpath("vscode-extension")
        if not vscode_source.is_dir():
            console.print("[red]Error:[/red] Could not find bundled VS Code extension")
            raise typer.Exit(1)
    except Exception as e:
        console.print(
            f"[red]Error:[/red] Could not find bundled VS Code extension: {e}"
        )
        raise typer.Exit(1)

    # Get version from package.json
    try:
        import json

        package_json = vscode_source.joinpath("package.json").read_text()
        version = json.loads(package_json).get("version", "0.0.0")
    except Exception:
        version = "0.0.0"

    # Destination: ~/.vscode/extensions/struckdown-{version}
    vscode_extensions_dir = Path.home() / ".vscode" / "extensions"
    extension_name = f"struckdown-{version}"
    extension_dest = vscode_extensions_dir / extension_name

    # Check if current version already installed
    if extension_dest.exists() and not force:
        console.print(
            f"[yellow]VS Code extension already installed:[/yellow] {extension_dest}"
        )
        console.print("Use --force to overwrite.")
        raise typer.Exit(0)

    # Remove ALL old versions (including current if force)
    if vscode_extensions_dir.exists():
        for old in vscode_extensions_dir.glob("struckdown-*"):
            if old.is_dir():
                console.print(f"Removing old version: {old.name}")
                shutil.rmtree(old)

    # Create extensions directory if needed
    vscode_extensions_dir.mkdir(parents=True, exist_ok=True)

    # Copy extension files
    try:
        # Use traversable API to copy files
        def copy_traversable(src, dest):
            dest.mkdir(parents=True, exist_ok=True)
            for item in src.iterdir():
                item_dest = dest / item.name
                if item.is_dir():
                    copy_traversable(item, item_dest)
                else:
                    # Skip install.sh and test files
                    if item.name in ("install.sh", "test-syntax.sd"):
                        continue
                    item_dest.write_bytes(item.read_bytes())

        copy_traversable(vscode_source, extension_dest)

        console.print(
            f"[green]✓[/green] Installed VS Code extension to: {extension_dest}"
        )
        console.print()
        console.print("Restart VS Code or run 'Developer: Reload Window' to activate.")
        console.print("Open any .sd file to see syntax highlighting.")
    except Exception as e:
        console.print(f"[red]Error:[/red] Could not install VS Code extension: {e}")
        raise typer.Exit(1)


@app.command(name="setup")
def setup(
    force: bool = typer.Option(
        False, "-f", "--force", help="Overwrite existing installations"
    ),
    skip_skill: bool = typer.Option(
        False, "--skip-skill", help="Skip Claude skill installation"
    ),
    skip_vscode: bool = typer.Option(
        False, "--skip-vscode", help="Skip VS Code extension installation"
    ),
):
    """Set up Struckdown development environment.

    Installs:
    - Claude Code skill (/struckdown command) to ~/.claude/commands/
    - VS Code extension for .sd/.soak syntax highlighting

    Examples:

        sd setup                  # Install everything
        sd setup --force          # Overwrite existing
        sd setup --skip-vscode    # Only install Claude skill
        sd setup --skip-skill     # Only install VS Code extension
    """
    console = Console()
    console.print("[bold]Struckdown Setup[/bold]")
    console.print()

    success = True

    if not skip_skill:
        console.print("[bold]Installing Claude Code skill...[/bold]")
        try:
            install_skill(force=force)
        except typer.Exit as e:
            if e.exit_code != 0:
                success = False
        console.print()

    if not skip_vscode:
        console.print("[bold]Installing VS Code extension...[/bold]")
        try:
            install_vscode(force=force)
        except typer.Exit as e:
            if e.exit_code != 0:
                success = False
        console.print()

    if success:
        console.print("[green]✓ Setup complete![/green]")
    else:
        console.print("[yellow]Setup completed with some issues.[/yellow]")


if __name__ == "__main__":
    app()
