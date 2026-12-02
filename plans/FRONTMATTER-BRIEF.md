# Brief: implement frontmatter for struckdown templates

You are implementing a settled plan. The design decisions are made; your job is to build it, test it and leave a branch ready for Ben to review and release. Work through to the end without stopping for approval, except where "Stop and report" below says otherwise.

## The task in one paragraph

Struckdown templates gain an optional YAML frontmatter block. Struckdown reads nine keys from it: `returns` / `excludes` (which slots are the template's outputs), six slot defaults (`thinking`, `model`, `temperature`, `max_tokens`, `seed`, `mode`) and `context` (default values for template variables). Every other key passes through for the host. Alongside it, `thinking` is validated from every source, including the caller's `extra_kwargs`.

## Where things are

- **The plan:** `~/dev/struckdown/plans/FRONTMATTER.md`. Read all of it before writing anything. Section 6 is the order of work, section 5 the tests, section 7 the decisions. Where this brief and the plan disagree, the plan wins.
- **This brief and the plan are untracked files** in `~/dev/struckdown`, which is on the old `images` branch. Don't work there.
- **Branch from `main`** (`c911a47`, version 0.21.0) in a new worktree:

  ```
  git -C ~/dev/struckdown worktree add ../struckdown-frontmatter -b frontmatter main
  ```

  Copy both files into `~/dev/struckdown-frontmatter/plans/` and commit them first (`plans/` is tracked on `main`). Do all work in that worktree.
- **Leave the other worktrees alone:** `struckdown-ledger` (also at `c911a47`, useful for reading only), `struckdown-modelref`, `struckdown-routes`.
- **Line references in the plan** are to `c911a47`. They were spot-checked on 2 December, but trust the function names over the numbers.

## Baseline

On `main`, `uv run python -m pytest struckdown/tests/ -q` gives **912 passed, 3 skipped, 10 deselected** in about 36 seconds, with no network. Confirm you get the same in the new worktree before changing anything. If you don't, fix the environment first.

## Read these before starting

| File | What to look at |
|---|---|
| `struckdown/__init__.py` | The two compile paths: `_complete_single_run` (line 183; includes and checkpoints at 219-224) and `complete_incremental_async` (line 740; 816-821). These become one `_compile`. |
| `struckdown/parsing.py` | `resolve_includes` (1660), `parse_syntax` (1881), `format_parse_error` (1900), `_parse_options` (about 1093, how slot options are split from LLM options), `PromptPart` (about 533), `get_completion_type` (556). |
| `struckdown/segment_processor.py` | `build_slot_info_map` (131), and the four places slot and caller settings are merged (309, 652, 868, 965). Note the `<together>` path and the decision batch at about 356. |
| `struckdown/routing.py` | `resolve_slot_model`, `wants_decision`, and how the registry travels (`_active_registry`). |
| `struckdown/llm.py` | `_translate_kwargs` (632) and `_merge_llm_config_defaults` (716). |
| `struckdown/reasoning.py` | `resolve_thinking` (82) and `_ALIASES` (38). |
| `struckdown/return_type_models.py` | `THINKING_LEVELS` (14), `LLMConfig` (17), the registered type names. |
| `struckdown/results.py`, `incremental.py` | `StruckdownResult` (238); `SlotCompleted` (20), `SlotStreamStart` (54). |
| `struckdown/cache.py` | What goes into the cache key. Read this before writing T7. |
| `struckdown/jinja_utils.py` | `SilentUndefined`, `struckdown_finalize` (escaping of context values). |
| `struckdown/sd_cli.py` | `_resolve_template_includes` (92), `--thinking` handling (716-723), `check`, `graph`, `chat`, `batch`. |
| `struckdown/tests/test_system_sent_once.py` | `RecordingModel`, the pattern for every new test. Extend it to record model settings as well as messages. |
| `docs/how-to/model-overrides.md` | The current priority order, which you'll update. |

## How to work

1. **Follow section 6 of the plan in order, one commit per step.** Commit locally on `frontmatter` as you go. Ben's rules: concise messages, no Claude attribution of any kind.
2. **Take the T0 baseline snapshot before any code change, and commit it on its own.** This is the test that matters most. It must record the compile output, the messages sent and the model settings, for every `.sd` file under `examples/` and the inline templates in the existing tests.
3. **After every step, T1 and T3 must pass against that snapshot,** and the existing suite must still pass. Templates without frontmatter must compile and send exactly what they did before, byte for byte. If a step breaks that, fix the step; never regenerate the snapshot to make it pass.
4. **Write each test group with its step** (T2 with the splitter, T5 with outputs, and so on), not at the end.
5. Run `uv run ruff check` and `uv run ruff format --check` on what you touch before each commit.
6. Use Context7 for library documentation (PyYAML, pydantic, pydantic-ai, Typer) instead of working from memory.

## Things that are easy to get wrong

- **The YAML loader.** `yaml.SafeLoader.yaml_implicit_resolvers` is a class-level dict shared with every other loader. Copy it onto your subclass before removing the timestamp resolver or narrowing the boolean one. `type_loader.py` must keep loading `types/*.yaml` exactly as it does now.
- **Identity when there is no frontmatter.** `split_frontmatter(t).body` must be `t` itself: same BOM, same line endings, nothing normalised.
- **Two layers for slot defaults.** `model` and `mode` are filled into the slot's `llm_kwargs`, because `resolve_slot_model` reads them there. The other four go *under* the caller's `extra_kwargs`: `{**defaults, **extra_kwargs, **slot.llm_kwargs}`. Folding all six into `llm_kwargs` would make frontmatter beat the caller, which is wrong.
- **Decision slots.** An all-slots `model` must skip `decide` slots and slots with `mode=decision`, including ones given that mode by the frontmatter's own `mode` key. So resolve `mode` before `model`.
- **All four merge sites.** Replace them with one helper. Test through `complete`, `complete_incremental` and a `<together>` group, or one site will be missed.
- **`thinking`.** After the change, `resolve_thinking` must still turn `"off"` into pydantic-ai's `False`. `False` from a caller means `off`; `True` is rejected. The `extra_kwargs` check runs at the public entry points, before compiling, and doesn't depend on `strict_params`.
- **`PromptPart` is a namedtuple** whose shape downstream code may rely on. Use `_replace`; don't add or reorder fields unless you have to.
- **Signatures.** Give anything new a keyword argument with a default. `wam/hub_assistant/tests/test_prompt.py` (and the same file in `wam-prototyping`) touches segment-processor internals: read it before changing those functions. The project `CLAUDE.md` section "Downstream projects" lists who uses what; check it before changing any public signature, export or return type, and note in your report anything that would break.
- **Line numbers.** Everything that reports a line (parse errors, `sd graph`, error locations) must add `body_line_offset`.
- **The cache key.** `returns`, `excludes` and host keys must not change it. If the template text or `meta` currently feeds the key, change that so only the body does.
- **Includes.** `resolve_includes` keeps its signature. Only `context` is taken from an included file; conflicts between sibling includes are an error, never settled by order.
- **Never import litellm.** No defensive `try`/`except`; validate, then trust. Functional style, 100 columns, British English in docs and messages. Both `CLAUDE.md` files apply.

## Boundaries

- **Don't push, tag, publish or open a pull request.** The last commit bumps the version to 0.22.0 and adds the `CHANGELOG` entry; releasing is Ben's.
- **Don't edit files in the downstream checkouts.** `wam-prototyping`, `soaking` and `mindframe` have uncommitted work. Run their tests against your worktree without touching their `pyproject.toml`:

  ```
  uv run --with-editable ~/dev/struckdown-frontmatter python -c "import struckdown; print(struckdown.__file__)"
  ```

  Run that first in each project. Only if it prints a path inside your worktree, run that project's tests the same way. If it doesn't, don't work around it by editing their files: report it.
- **The Hub's validator** (`wam-prototyping/hub_practice/models.py:28`, `validate_ai_feedback_instructions`) should move from `sd.parser().parse(value)` to `parse_syntax`, and call `split_frontmatter(value, strict=True)`. Make this change in a separate worktree of `wam-prototyping` on a new branch, commit it there and don't push. If the tests can't run in that worktree for want of an environment, say so and leave the commit for Ben.
- **No production databases and no paid model calls.** Two steps in T9 are Ben's. Prepare them and leave them:
  - the query for Hub practice tasks and mindframe templates that start with `---`: write it out in your report;
  - the provider run for `thinking` on all slots: add a small template under `examples/` and give the one-line command.

## Stop and report, rather than guessing, if

- the baseline doesn't reproduce and you can't see why;
- T1 can't be kept passing without changing what an existing template sends;
- a decision in section 7 of the plan turns out to be impossible as written. For anything smaller, choose the option that keeps existing templates identical and fails closed, record it, and carry on.

## Done means

- Every test group in section 5 (T0 to T8) exists and passes; the whole suite passes. The only existing tests changed are ones that passed `thinking=True` or `on`, each named in a commit message.
- T9: the downstream suites have been run against the worktree (mindframe, soaking, wam-prototyping `hub_practice` and `hub_assistant`, one template each for the smaller users), with results recorded.
- The two checks in section 8 of the plan are answered: whether Jinja's `{% include %}` can carry frontmatter into a run, and what you did about it.
- Docs are written (section 6, step 10), including `docs/reference/frontmatter.md`.
- Ruff is clean.

Finish with a report covering: the commits, in order; test counts before and after; every place you departed from the plan and why; downstream results, including anything that would break; and the list of what is left for Ben (the production query, the provider run, the Hub branch, push and release).
