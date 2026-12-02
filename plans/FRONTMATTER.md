# Frontmatter for struckdown templates

Drafted 2 December 2026, and reviewed against the code the same day. The design is settled (section 7 lists the decisions). Not started.

Line references are to `main` at `c911a47` (0.21.0), which is checked out in the `struckdown-ledger` worktree. The `struckdown` checkout itself is on the older `images` branch, so branch from `main`.

**Why:** the Hub tutor work (`~/dev/wam-prototyping/plans/ai/tutor/ARCHITECTURE.md` section 3) wants each template to carry metadata: which slots go back to the caller (`returns` / `excludes`), which model and thinking level it wants, defaults for its variables, plus host-specific keys such as `assesses`, `inputs` and `applies_when`. That belongs in the template file, so it works the same from `sd`, from a folder of marking prompts and from a database row.

**How hard:** about two days, most of it tests. The core (split the block off, `returns` / `excludes`) is one function and one call site, done twice because there are two compile paths. Slot defaults, `thinking` validation and context defaults are each a small merge or check with its own test group.


## 1. Syntax

```markdown
---
name: piaget-feedback
description: Structured feedback on a PSYC525 Piaget exam essay
excludes: [coverage, common_errors]
model: analysis
thinking:
  all: high
  pick: off
context:
  tone: formal
assesses: quality          # not a struckdown key: passed through for the host
---
<system>…</system>

[[think:coverage]]
…
```

Rules:

- **Position.** Frontmatter is recognised only when the template's first line is exactly `---`. An optional UTF-8 BOM before it is allowed; leading blank lines are not.
- **Closing line.** The block ends at the next line that is exactly `---` or `...`.
- **Line endings.** Both `\n` and `\r\n` are accepted. The Hub's `describe-slide` prompt uses `\r\n`.
- **Content.** It must parse to a mapping (an empty block gives `{}`).
- **The block is never rendered:** no Jinja, no `[[ ]]` parsing. `{{` inside a frontmatter value is just text.
- **A `---` anywhere else** (a Markdown rule in the body) is untouched.

### How the YAML is read

With a `FrontmatterLoader`, a subclass of `yaml.SafeLoader` with three changes:

- **Booleans are only `true` and `false`** (YAML 1.2). `off`, `on`, `yes` and `no` stay strings, so `thinking: off` and `tone: no` mean what they say.
- **No date type.** `2026-12-02` stays a string. A `date` object wouldn't survive the JSON round trip of `result.meta`.
- **Duplicate keys are an error,** at any level. PyYAML otherwise keeps the last one silently, so two `excludes:` lines would exclude only the second list.

Numbers are still numbers (`300`, `1.5`), and `null` / an empty value is still `None`. This differs from how `types/*.yaml` are loaded (`type_loader.py:103`, plain `safe_load`); document it.

PyYAML is already imported by `type_loader.py`, but only arrives transitively, through pydantic-evals and pymdown-extensions. Add `pyyaml>=6` to `dependencies` explicitly.

### When the block isn't valid

A leading `---` is ambiguous: it may be a Markdown rule. Three cases are doubtful:

- no closing line;
- YAML that doesn't parse;
- YAML that parses to something other than a mapping (a list or a scalar).

**At run time (lenient, the default):** the text is left exactly as it is, as today, and a warning is logged. This keeps every existing template working.

**`split_frontmatter(text, strict=True)`** raises `TemplateSyntaxError` in all three cases. `sd check` uses it, and hosts should call it when a template is saved. This matters because the lenient rule fails open: with a YAML typo the block is sent to the model and `excludes` isn't applied.

**Duplicate keys raise in both modes.** A block with duplicate keys is plainly a mapping, so it isn't one of the doubtful cases.

The opposite mistake can't be detected: a prose template that opens with a rule, then a line such as `Task: summarise the text`, then another rule, parses as a mapping, and that line leaves the prompt. Section 4 covers how this is checked before release.


## 2. Keys struckdown reads

Nine to start with: two for outputs, six slot defaults and `context`. All other keys pass through untouched for the host to use.

| Key | Type | Meaning |
|---|---|---|
| `returns` | list of slot names | Only these slots are the template's outputs. |
| `excludes` | list of slot names | Every slot except these is an output. |
| `thinking`, `model`, `temperature`, `max_tokens`, `seed`, `mode` | scalar, or mapping by slot type | Default LLM options for the template's slots. See "Slot defaults". |
| `context` | mapping of variable name to value | Default values for `{{variables}}` the caller doesn't pass. See "Context defaults". |

Reserved for later (documented, not read yet): `name`, `description`, `version`.

**Empty values.** For `returns` and `excludes`, a key with nothing after it (`None`) is an error, and `[]` means what it says: `returns: []` returns nothing, `excludes: []` excludes nothing. For the other seven keys, `None` means the key is absent.

**Misspelt keys.** A misspelt key (`exclude`, `thinkng`) can't be told from a host key, so it passes through and does nothing. Two things make it visible:
- a warning, at compile time and in `sd check`, when an unread key is close to a known one (`difflib.get_close_matches`): "unknown key `exclude`: did you mean `excludes`?";
- `sd check` lists the keys struckdown read and the keys it passed through, separately.

### Outputs (`returns` / `excludes`)

Validation happens at compile time and raises `TemplateSyntaxError` on any of these:
- both keys present;
- either key is `None`, or isn't a list of strings;
- a name isn't a slot in the template.

The template's slots are taken after includes are resolved, so a slot defined in an included file counts.

**`returns` and `excludes` don't change what runs.** Every slot is still filled, stored in `StruckdownResult.results`, and available to later segments as `{{var}}`. They only change what `result.outputs()` (section 3) and the `sd` command line hand back.

### Slot defaults

Unlike `returns` / `excludes`, these keys do change what runs: they set LLM options for slots that don't set them themselves. They sit at the top level of the frontmatter, so the Hub's `model: analysis` works as written.

```yaml
model: analysis
thinking:
  all: high
  pick: off
  poem: low
mode:
  pick: decision
```

A scalar applies to every slot. A mapping is keyed by slot type, with `all` as the catch-all. (`default` can't be the catch-all: it's a registered slot type, an alias of `respond`, `return_type_models.py:429`.) `all` is therefore reserved: registering a slot type called `all` is an error.

The keys are the six options a slot accepts today, validated by the same `LLMConfig`:

| Option | For all slots | By type | Note |
|---|---|---|---|
| `thinking` | yes | yes | The main use: `think` high, `pick` off. |
| `model` | yes | yes | An alias matched against the registry, as `model=` on a slot is now. |
| `max_tokens` | yes | yes | |
| `temperature` | yes | yes | A value for all slots flattens the per-type defaults (`pick` 0.0, `poem` 1.5), so by type is the useful form. |
| `seed` | yes | allowed, pointless | |
| `mode` | no | yes | `mode: {pick: decision}`. For all slots it's an error: other types can't run on a decision model. |

**Precedence**, highest first:

1. the slot's own option (`[[pick:x|thinking=off]]`);
2. the caller's `extra_kwargs`, which includes `sd chat --thinking` and `--seed`;
3. the frontmatter default for the slot's type;
4. the frontmatter default for all slots;
5. the type's built-in default (`ResponseModel.llm_config`).

So frontmatter replaces the built-in type defaults for one template, and whoever runs the template can still override it. A caller's `temperature` beats a by-type frontmatter temperature, as it already beats the built-in per-type ones.

**`model` and `mode` are the exception,** because the caller has no competing setting: `complete(model=...)` and `sd chat --model` set the run's base model, and a frontmatter `model` overrides that base, exactly as `model=` on a slot does. A frontmatter `model` the caller could override would never apply, since a base model is always passed.

**`model` and decision slots.** An all-slots `model` skips decision slots: `decide` slots, and slots with `mode=decision` from the slot itself or from a frontmatter `mode`. `resolve_slot_model` raises when a decision slot is given a chat model (`routing.py:72`), so filling it in would break every `decide` slot. A by-type `model` (`model: {decide: jev}`) does apply to them. The reverse is an error: an all-slots `model` that resolves to a decision model.

**`model` and portability.** `model: analysis` only resolves where that alias exists. This is true of `model=` on a slot today, but an all-slots default makes it common, so:
- when a registry is passed, an unmatched frontmatter `model` raises at the start of the run, and the message says the name came from the frontmatter;
- with no registry (`sd chat`, the playground), the name goes to the provider as given, as for slots, and overrides the playground's model picker. Document this. A switch to ignore the template's `model` is not built unless it's needed.

**`thinking` and providers.** Typed slots use forced tool calls, and some providers may refuse thinking with a forced tool choice or with a temperature other than 1 (`pick` and `bool` default to 0.0). Not verified. It exists per slot today, but `thinking: high` for all slots puts it on every one. The docs recommend the by-type form, and section 5 (T9) has a manual run against the Hub's models.

Type keys:
- they are registered type names, as written on the slot (custom YAML types included);
- an untyped `[[x]]` counts as `respond`, and aliases (`default` / `respond`, `bool` / `boolean`) are the same type;
- a name that isn't a registered type is an error;
- a registered type the template doesn't use is fine;
- actions (`[[@name:…]]`) make no model call and are skipped. Decision models take no settings (`call_decision_batch`), so `thinking`, `temperature`, `max_tokens` and `seed` never reach them.

Raises `TemplateSyntaxError` at compile time when:
- a `thinking` value, for all slots or for any type, isn't one of `THINKING_LEVELS` (`off`, `minimal`, `low`, `medium`, `high`, `xhigh`; `return_type_models.py:14`) or `false`, which means `off`. This is the check `[[x|thinking=…]]` already gets. Values are matched exactly: no trimming, no case folding, no numbers. The error names the key, the bad value and the six allowed ones;
- any other value fails `LLMConfig` validation (`temperature` outside 0 to 2, `max_tokens` not a positive integer, and so on);
- a type key isn't a registered type;
- `mode` is given for all slots.

Other points:
- **Includes.** An included file's slot defaults are discarded with the rest of its frontmatter. The top-level template's defaults apply to the slots an include brings in.
- **Host keys.** These six names are now struckdown's. A host can't use `model` or `mode` in frontmatter to mean something else.
- **Not accepted:** `top_p`, `timeout` and the penalties (they aren't per-slot options; if `timeout` is wanted, add it to slots and frontmatter together), and anything to do with credentials.

### Context defaults (`context`)

Default values for template variables, used when the caller's context doesn't have them.

```yaml
context:
  tone: formal
  word_limit: 300
  criteria: [argument, evidence, structure]
```

These are nested, unlike the slot defaults, because variable names are arbitrary: at the top level a variable called `model` or `name` would collide with struckdown's keys, and any other would collide with the host's. The key matches the `context` argument of `complete()`.

**The rule:** the run's context is `{**context_defaults, **caller_context}`. From there on a default is an ordinary context value: it's available in every segment, to `{% if %}` and `{% for %}`, and to actions.

- **The caller wins**, and "not passed" means the key is absent. A caller's explicit `None` or `""` is kept, not replaced.
- **Any YAML value** is allowed: strings, numbers, lists and mappings.
- **Values aren't rendered.** `{{other}}` inside a default is literal text, as everywhere in the block. A default can't refer to another variable.
- **Values are escaped** like any caller value (`struckdown_finalize`, `jinja_utils.py:184`), so `[[x]]` or `<system>` in a default is text, not syntax.
- **They aren't slots.** They don't appear in `results` or `outputs()`. The top-level ones are visible in `result.meta["context"]`.

What it adds over `{{ tone|default("formal") }}`, which already works: the default is stated once however often the variable is used, it can be a list or mapping, and the template's inputs are declared in one place. It also gives `strict_undefined` a meaning for optional inputs. Today a missing variable renders as an empty string unless `strict_undefined=True` (which `sd batch` sets). With `context`, a variable with a default is optional, and one without is required.

Raises `TemplateSyntaxError` at compile time when:
- `context` isn't a mapping, or a key isn't a valid variable name;
- a key is also a slot name in the template.

`sd check` lists the template's required inputs: the variables it uses, less the `context` keys and the slot names. It warns about a `context` key the template never uses.

**Defaults from included files.** `context` is the one key an included file contributes. A partial carries its own defaults, and whatever includes it can override them. Discarding them would mean a partial behaves differently when included than when run on its own, silently, since a missing variable renders as an empty string.

- **Nearer the top wins:** the caller, then the top-level template, then the files it includes, then the files those include. Stated per file: a file's effective defaults are its own `context` laid over the defaults of the files it includes.
- **Two includes that disagree are an error.** If a file includes two files that default the same variable to different values, and doesn't set that variable itself, compilation fails with a `TemplateSyntaxError` naming both files and the variable. The fix is to set it in the including file. The same value in both is fine, as is the same file included twice. Order of inclusion never decides.
- **The namespace is flat,** as context already is. A partial's default is visible to the whole template, not only to the partial's own text. The error above covers the case where that would matter.
- **An include inside `{% if %}`** still contributes its defaults when the branch isn't rendered, because `<include>` is resolved as text at compile time. Document it.
- **Only `context` merges.** An included file's `returns`, `excludes`, slot defaults and host keys are still discarded: they describe the run as a whole, and a partial's `thinking: {pick: off}` would otherwise change the including template's own slots.
- **`result.meta` is still the top-level block as written.** `sd check` prints the effective defaults, each with the file it came from.
- This applies to `<include src="…"/>`, which `resolve_includes` inlines at compile time. Jinja's `{% include %}` is an open check (section 8).


## 3. API

New module `struckdown/frontmatter.py`:

```python
@dataclass(frozen=True)
class Frontmatter:
    meta: dict[str, Any]          # {} when absent
    body: str                     # the template without the block
    body_line_offset: int         # lines removed, for error messages

def split_frontmatter(text: str, strict: bool = False) -> Frontmatter: ...
def validate_outputs_meta(meta: dict, slot_names: set[str]) -> None: ...
def validate_defaults_meta(meta: dict) -> None: ...
def defaults_for(meta: dict, slot_info: PromptPart) -> dict: ...
def validate_context_meta(meta: dict, slot_names: set[str]) -> None: ...
```

Exported from `struckdown`: `split_frontmatter` and `Frontmatter`.

Changes to existing code:

1. **One compile helper.** `_complete_single_run` (`__init__.py:216-224`) and `complete_incremental_async` (`__init__.py:810-821`) each repeat the same two steps: resolve includes, then split by checkpoint. Factor these into `_compile(template, template_path, include_paths) -> Compiled`, a frozen dataclass holding `frontmatter`, `segments`, `output_keys` and `context_defaults`. It:
   - splits the frontmatter first (lenient);
   - resolves includes on the body, collecting their `context` defaults;
   - validates `returns` / `excludes`, the slot defaults and `context`;
   - splits by checkpoint.

   Both paths call it. This is a refactor with a behaviour test either side (section 5, T3).
2. **`resolve_includes`** (`parsing.py:1660`): strip frontmatter from each *included* file before inlining it. The included file's metadata is discarded, except its `context` defaults, so otherwise only the top-level template's frontmatter counts.
   - `resolve_includes` keeps its signature and still returns text. A new `resolve_includes_with_context(...) -> tuple[str, dict[str, ContextDefault]]` does the work and also returns the merged defaults, each with its source file; `resolve_includes` returns its first element. No downstream project calls either (checked 2 Dec); inside struckdown the callers are the two compile paths and `sd_cli.py:131`, `2134`.
3. **`parse_syntax`** (`parsing.py:1881`): split the frontmatter off before validating and parsing. This covers `get_slot_names`, `extract_placeholders`, the playground (`playground/core.py:77`) and `sd graph` (`sd_cli.py:1957`, `2020`).
   - `parser().parse(text)`, called directly, is unchanged and still sees the block as text. So `[[` or `<system>` inside a frontmatter value (a nested list in `context`, say) is read as syntax. The Hub's `validate_ai_feedback_instructions` calls it this way: move it to `parse_syntax` as part of this work (section 5, T9).
4. **`StruckdownResult`** (`results.py:238`) gets:
   - `meta: dict = {}`, the top-level frontmatter;
   - `output_keys: list[str] | None`, the resolved `returns` / `excludes` (None when neither is set);
   - `outputs() -> dict[str, Any]`, the outputs of the slots in `output_keys`, or of all slots when it's None.

   `results`, `__getitem__` and serialisation are otherwise unchanged. The new fields have defaults, so older pickles and JSON still load. `meta` travels with every stored result, host keys and `context` defaults included: document that hosts send `outputs()` to a browser, never the whole result.
5. **Incremental events.** `SlotCompleted` and `SlotStreamStart` (`incremental.py:20`, `54`) get `excluded: bool = False`, set from `output_keys`. Hosts that stream slots to a browser (the Hub's practice page) can then filter without rebuilding the rule. The field is additive with a default.
6. **The `sd` command line:**
   - `sd chat` and `sd batch` print, or write as columns, only `outputs()`. `--all-slots` restores everything.
   - `sd check` uses `strict=True` and reports errors with the file's real line numbers. It prints:
     - the keys struckdown read, and the keys passed through, as two lists, with near-miss warnings;
     - each slot's effective options;
     - the effective `context` defaults, each with its source file;
     - the required inputs, and any unused `context` key.
   - `_resolve_template_includes` (`sd_cli.py:92`) and `check_alias` (`sd_cli.py:2119-2134`) go through `split_frontmatter`.
   - `--thinking` drops `on` and takes the six levels (`sd_cli.py:716-723`).
7. **Line numbers.** Everything that reports a line adds `body_line_offset`, so it matches the file:
   - `format_parse_error` (`parsing.py:1900`), through a new optional `line_offset`;
   - `PromptPart.line_number` where it surfaces: `sd graph` (`visualize.py:76`) and error locations (`errors.py:52`).
8. **Slot defaults.** `defaults_for(meta, slot_info)` gives one slot's defaults, by-type over all-slots, with the decision-slot rule applied. The `meta` is passed down to the two segment processors as an argument. Two places use it:
   - `model` and `mode` are filled into a slot's `llm_kwargs` when it doesn't set them, in `build_slot_info_map` (`segment_processor.py:131`). Every execution path builds its slots there, and `resolve_slot_model` (`routing.py:50`) reads them from there, so routing needs no change.
   - The other four go in underneath the caller's settings. The merge `{**extra_kwargs, **slot_info.llm_kwargs}` is written out four times (`segment_processor.py:309`, `652`, `868`, `965`). Fold it into one helper that gives `{**defaults, **extra_kwargs, **slot_info.llm_kwargs}`.

   The built-in layer, `_merge_llm_config_defaults` (`llm.py:716`), is unchanged and still fills in last.
9. **One `thinking` validator** (section 4). `reasoning.validate_thinking(value) -> Optional[str]` returns a level or `None`, turns `False` into `"off"`, and raises `ValueError` on anything else. Three callers:
   - `LLMConfig.validate_thinking` (`return_type_models.py:37`), which covers slot options;
   - the frontmatter validation, which re-raises as `TemplateSyntaxError`;
   - the public entry points (`complete`, `complete_incremental_async`, `complete_batch` and their sync / async twins), on `extra_kwargs`, before compiling.

   `resolve_thinking` then only has to turn `"off"` into pydantic-ai's `False`, and `_ALIASES` goes.
10. **Context defaults.** The two callers of `_compile` merge `{**compiled.context_defaults, **context}` before the first render. Nothing downstream of that changes.
11. **`ResponseTypes.register`** refuses the name `all`.

Not changed: the grammar (`grammar.lark`). Frontmatter is removed before Lark sees the text, so the grammar and the VS Code highlighter stay as they are. Highlighting the block as YAML is a follow-up.


## 4. Behaviour changes to note

Templates without frontmatter, run by callers that pass a valid `thinking` or none, behave exactly as before. Three things change.

### `thinking` from the caller is validated

Today a slot's `thinking=` is checked against `THINKING_LEVELS`, but a caller's `extra_kwargs["thinking"]` isn't: `reasoning.resolve_thinking` (`reasoning.py:82`) passes an unknown string straight to the provider. After this change there is one rule for all three sources (slot option, frontmatter, `extra_kwargs`):

- the six levels are accepted: `off`, `minimal`, `low`, `medium`, `high`, `xhigh`;
- `False` is accepted and means `off`; `None` still means "say nothing";
- anything else raises `ValueError` before the first model call, whatever `strict_params` is set to. That includes `True` and the strings `on`, `true`, `yes`, `false` and `no`, which the `_ALIASES` table (`reasoning.py:38`) accepts today.

What this breaks:
- **`sd chat --thinking on`** and `sd batch --thinking on`. `on` goes, and the flag takes the six levels.
- **soaking:** a node's `thinking` is any string, passed through as given (`soak/models/nodes/base.py:370`, `417`). A pipeline that says `on` or misspells a level now fails in struckdown, with a clearer message, instead of at the provider. It already turns `False` into `off`.
- **wam and wam-prototyping** pass `"off"`; **gistfood** passes nothing. Neither is affected. mindframe, lifelog, quiz28 and simsoak don't pass `thinking` (checked 2 Dec).

### A leading YAML block is no longer sent

The Hub's `describe-slide` practice prompt starts with:

```
---
title: "Describe a lecture in a voice note"
description: Summarize a lecture slide …
---
```

Today struckdown sends those lines to the model as part of the prompt. After this change they become `meta` and are no longer sent. That's almost certainly what was intended, since the block is psybot-era metadata. But it does change the prompt, so:
- it misses the cache once;
- it's written up in the CHANGELOG;
- the Hub's prompt checks (T9) cover it.

No other template in the examples, the tests or the downstream projects starts with `---` (checked 2 Dec across the struckdown, mindframe, soaking, wam and wam-prototyping `.sd` files and the Hub's practice fixtures). **That check didn't cover database rows.** Before release, query the production Hub practice tasks and mindframe templates for any that start with `---` (T9). This is also the only guard against the undetectable case in section 1, a prose template whose opening lines happen to parse as a mapping.

### A slot type can't be called `all`

Registering one raises. No downstream project registers a type by that name (to confirm in T9).


## 5. Tests

The aim is to prove two things: templates without frontmatter compile and send *exactly* what they did before, and templates with it behave as specified. Use `pydantic_ai.models.test.TestModel` with a recording subclass, as `test_system_sent_once.py` does. No network.

**T0. Baseline snapshot, taken before any code changes.** Write `tests/frontmatter_corpus.py` with a helper that, for each template, records:
- `split_by_checkpoint(resolve_includes(text))`;
- the `parse_syntax` structure (segment slot keys, types and options);
- the messages and the model settings sent to a `RecordingModel` on a dry run.

Store the result as `tests/snapshots/compile_baseline.json`. The corpus is every `.sd` file under `examples/` plus the inline templates gathered from the existing tests. An env var `STRUCKDOWN_CORPUS=path:path` adds downstream folders when run locally, for example the Hub's practice prompts exported from fixtures, mindframe's templates and soaking's `.sd` files. Those aren't committed.

**T1. No-frontmatter identity.** For every template in the corpus, check that after the change:
- `split_frontmatter(t)` gives `meta == {}` and `body == t`, byte for byte;
- the compile output, the recorded messages and the recorded settings equal the baseline snapshot.

This is the main "doesn't break things" test.

**T2. `split_frontmatter` unit cases.**
- basic;
- `\r\n`;
- BOM;
- empty block;
- `...` closer;
- no closer, invalid YAML, and a list or scalar: each unchanged plus a warning when lenient, each a `TemplateSyntaxError` with `strict=True`;
- leading blank line → not frontmatter;
- `---` as a rule later in the body → untouched;
- `{{ x }}` and `[[y]]` inside a YAML value → not rendered and not parsed as slots;
- `body_line_offset` correct in each case;
- the loader: `off`, `on`, `yes` and `no` load as strings; `true` and `false` as booleans; `2026-12-02` as a string; `300` and `1.5` as numbers;
- a duplicate key, at the top level and nested, raises in both modes;
- a near-miss key (`exclude`, `thinkng`) logs the "did you mean" warning, and a plain host key (`assesses`) doesn't.

**T3. Same messages, with and without.** For a set of templates covering:
- plain;
- `<system>` straight after the block;
- `<header>`;
- `<checkpoint>`;
- `<include>`;
- `[[@action]]`;
- `[[halt:…]]`;
- `stop_at`;
- tools;

run each through `complete`, `complete_async`, `complete_incremental` and `complete_batch`, once as-is and once with a frontmatter block added (host keys only), and check that the recorded messages and settings are identical. Run this before and after the `_compile` refactor.

**T4. Includes.** An included file with its own frontmatter:
- is inlined without the block;
- its metadata doesn't appear in `result.meta`;
- an include nested two levels deep behaves the same.

**T5. `returns` / `excludes`.** Errors are raised when:
- both keys are set;
- either key isn't a list, or is empty (`returns:` with no value);
- a name isn't a slot;
- a name is a slot that exists only in an include (this one is allowed).

And:
- `outputs()` filters correctly;
- `returns: []` gives no outputs, and `excludes: []` gives them all;
- `results` still holds every slot;
- later segments still read excluded slots through `{{var}}`;
- with `stop_at`, `outputs()` holds only the declared slots that actually ran;
- with `[[halt]]`, a halted run's `outputs()` holds what was filled before the halt;
- `excluded` is set on `SlotCompleted` and `SlotStreamStart` for excluded slots, in both the incremental and the parallel paths.

**T5b. Slot defaults.** Recording the settings each call is made with:
- a template with slot defaults and no caller settings records the same settings as the same template with the options written on every slot;
- precedence: slot option > `extra_kwargs` > by-type default > all-slots default > built-in type default, checked for `thinking` and `temperature`;
- `model` for all slots and by type routes to the registry model, and a slot's own `model=` still wins;
- `mode: {pick: decision}` sends `pick` slots to the decision model;
- an all-slots `model` leaves `decide` slots, and slots sent to a decision model by `mode`, on the decision model; `model: {decide: …}` moves them;
- an all-slots `model` that resolves to a decision model raises;
- with a registry, an unmatched frontmatter `model` raises before any call, and the message mentions the frontmatter;
- an untyped slot takes the `respond` default; an action slot is untouched;
- `thinking: off` arrives as `"off"`, and so does `thinking: false`;
- `thinking: hgih`, `thinking: on`, `thinking: 3` and `thinking: {pick: max}` each raise `TemplateSyntaxError` at compile time, before any model call, and `sd check` reports them with the file's line number;
- each error case in section 2 raises `TemplateSyntaxError`, and a key with no value is treated as absent;
- an included file's slot defaults are ignored, and the top-level ones apply to its slots;
- registering a slot type called `all` raises;
- all of the above through `complete`, `complete_incremental` and a `<together>` group, since the merge has four call sites.

**T5c. `thinking` validation, one rule for three sources.** For each of a slot option, a frontmatter key and `extra_kwargs`:
- each of the six levels is accepted and reaches the model settings unchanged;
- `hgih`, `on`, `true`, `High`, `3` and `True` are rejected, with a message listing the six levels;
- for `extra_kwargs`, the error is a `ValueError` raised before any model call or action runs (the recording model sees no request), with `strict_params` on and off, through `complete`, `complete_incremental_async` and `complete_batch`;
- `extra_kwargs={"thinking": False}` behaves as `"off"`, and `None` sends no thinking setting;
- `sd chat --thinking on` exits with an error, and `--thinking high` works.

**T5d. Context defaults.** Checking the recorded messages:
- a default is used when the caller passes no such key, and the caller's value is used when it does;
- a caller's explicit `None` and `""` are kept;
- a template with a `context` default sends the same messages as the same template without it when the caller passes that value;
- a list default works in `{% for %}`, and a default works in `{% if %}`;
- a default is still available after a `<checkpoint>` and inside an include;
- `{{x}}`, `[[y]]` and `<system>` inside a default reach the model as literal text;
- `tone: no` reaches the model as `no`;
- with `strict_undefined=True`, a variable with a default passes and one without still raises;
- a key that is also a slot name, and a `context` that isn't a mapping, each raise `TemplateSyntaxError`;
- defaults aren't in `results` or `outputs()`, and are in `result.meta["context"]`;
- an included file's default is used when nothing above it sets the variable, including by the top-level template's own text;
- the top-level template's value beats an include's, and the caller's beats both;
- three levels deep, the middle file's value beats the innermost;
- two sibling includes with different values raise `TemplateSyntaxError` naming both files; the same case passes once the including file sets the variable, when both values are equal, and when one file is included twice;
- an include inside an unrendered `{% if %}` still contributes its default;
- an included file's `returns`, `excludes`, `thinking` and host keys are still ignored, and `result.meta` holds only the top-level block;
- `resolve_includes` returns the same text as `resolve_includes_with_context`'s first element;
- `sd check` lists required inputs and warns about an unused key; `sd batch` fills a column missing from the input from the default.

**T6. Results serialisation.**
- A `StruckdownResult` with `meta` and `output_keys` round-trips through JSON, including a `meta` holding a date-like string and nested `context` values.
- JSON written by 0.21.0 (store a fixture) still loads, with defaults.

**T7. Cache.** Two templates with the same body and different `returns`, `excludes` or host keys give the same cache key (`cache.py`) and share a cached response. Changing only those must not cost a new LLM call. The slot defaults are different: they change the settings a call is made with, so they change the key exactly as the same option written on the slot would. A `context` default changes the key only through the text it renders to.

**T8. Command line** (Typer `CliRunner`):
- `sd check` passes valid frontmatter; reports bad YAML, an unclosed block, duplicate keys and unknown slot names with correct file line numbers; and prints the two key lists, the effective options and the effective `context` defaults;
- `sd chat` prints only returned slots, and everything with `--all-slots`;
- `sd batch` writes only the returned columns;
- `sd graph` and `sd flat` behave the same with and without frontmatter, and `sd graph` shows each slot at its line in the file.

**T9. Downstream.** Not in struckdown's suite; run by hand against the working copy of struckdown. The downstream checkouts have uncommitted work, so don't edit their `pyproject.toml`: use `uv run --with-editable <struckdown worktree> pytest …`, and first confirm `struckdown.__file__` points at the worktree. Per `CLAUDE.md` "Downstream projects":
- **wam-prototyping:**
  - `uv run pytest hub_practice hub_assistant`;
  - a one-off check that every `PracticeTask.ai_feedback_instructions` in the fixtures gives the same messages before and after, except `describe-slide`, which loses exactly its frontmatter lines;
  - move `validate_ai_feedback_instructions` to `parse_syntax`, have it call `split_frontmatter(text, strict=True)` on save, and check it still accepts every fixture.
- **Production data:** query the Hub practice tasks and the mindframe templates in the production databases for any starting with `---`. Read each one found before release.
- **mindframe:** its test suite (`sd.complete`, `parse_syntax`, results).
- **soaking:** its test suite (heavy `complete_incremental_async` and cost tracking), plus a grep of its pipeline files for `thinking:` values outside the six levels.
- The smaller users (gistfood, lifelog, quiz28, simsoak): import and run one template each.
- **All of them:** grep for a registered slot type called `all`.
- **Providers:** one real run of a template with `thinking: high` for all slots, covering `pick`, `bool`, `think` and `respond`, against each model the Hub uses. Record which combinations a provider refuses, and put them in the docs.

**T10. Existing suite.** `uv run python -m pytest struckdown/tests/ -v` passes, including the playground end-to-end tests. The only tests that may change are ones passing `thinking=True` or `on`; list each one changed in the commit message.


## 6. Order of work

1. T0 baseline snapshot, committed on its own, before any code changes.
2. `frontmatter.py`: the loader and `split_frontmatter`, lenient and strict; T2.
3. The `_compile` refactor, without frontmatter yet; T1 and T3 pass against the baseline.
4. Wire `split_frontmatter` into `_compile`, `resolve_includes` and `parse_syntax`, with the line-number offset; T1, T3 and T4.
5. `returns` / `excludes`, `outputs()`, the event flag; T5 and T6.
6. Slot defaults: the one merge helper first, with no frontmatter input (T1 and T3 still pass), then the six keys; T5b.
7. The `thinking` validator, as its own commit; T5c.
8. `context`, including the merge from includes; T5d.
9. Cache check (T7) and the command line (T8).
10. Docs:
    - `docs/reference/frontmatter.md`, including the YAML rules, strict mode, `model` portability, the `thinking` advice, includes inside `{% if %}`, and "send `outputs()`, not the result";
    - the priority order in `docs/how-to/model-overrides.md`;
    - a line in `claude/skills/struckdown.md` (the skill shipped with the package);
    - the README syntax table;
    - the `CHANGELOG` file, with the three behaviour changes in section 4.
11. T9 downstream runs, then release as **0.22.0**.


## 7. Decisions (2 December)

- **Slot defaults in frontmatter:** yes, as top-level keys, not in a `defaults:` block. The cost is that struckdown can't reject a misspelt key; the near-miss warning and `sd check` cover that.
- **The caller's `extra_kwargs` beat frontmatter.** `model` and `mode` are the exception.
- **`thinking` is validated from every source,** `extra_kwargs` included, accepting the behaviour change.
- **Context defaults:** yes, nested under `context`.
- **An included file's `context` defaults are merged,** with the including file winning and a conflict between siblings an error. The rest of an included file's frontmatter is discarded.
- **An all-slots `model` skips decision slots.**
- **A doubtful block is left alone at run time, and raises in strict mode.** Hosts validate on save.
- **Duplicate keys are rejected.**
- **An empty `returns` / `excludes` is an error;** `[]` means what it says.
- **YAML 1.2 booleans and no date type.**
- **`model` portability is accepted,** with a clearer error and no ignore switch for now.
- **`thinking` on all slots gets a manual provider run** before release.
- Also: line numbers offset everywhere; near-miss key warnings; `all` reserved; the Hub's validator moves to `parse_syntax` in this work.


## 8. Still open

- **Should host keys be namespaced** (`hub: {assesses: …}`) or left at the top level? Recommendation: top level. It's simpler to write, and struckdown only claims the keys in section 2 plus the reserved ones.
- **Jinja's `{% include %}`.** To check during the work: whether a file pulled in this way can reach a run with its frontmatter intact. If it can, strip it there too and merge its `context` defaults.
