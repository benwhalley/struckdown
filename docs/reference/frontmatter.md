---
layout: default
title: Frontmatter
parent: Reference
nav_order: 5
---
{% raw %}
# Frontmatter

A template can start with a YAML block. It is never sent to the model.

```
---
name: essay-feedback
returns: [feedback, grade]
thinking:
  pick: "off"
  think: high
temperature: 0.4
context:
  tone: formal
  criteria: [argument, evidence, structure]
---
<system>You give feedback in a {{tone}} tone.</system>

The essay:
{{essay}}

[[think:notes]]

Feedback on {% for c in criteria %}{{c}}, {% endfor %}please: [[feedback]]

[[pick:grade|pass,merit,distinction]]
```

Struckdown reads nine keys: `returns` and `excludes` (which slots are the template's outputs),
six slot defaults (`thinking`, `model`, `temperature`, `max_tokens`, `seed`, `mode`) and
`context` (default values for variables). Every other key is passed through untouched, for
the program running the template: the block is in `result.meta`.

A template without a block behaves exactly as before.

## Recognising a block

- The first line must be exactly `---` (a UTF-8 byte-order mark before it is ignored). The
  block ends at the next line that is exactly `---` or `...`. Windows line endings are fine.
- Anything else at the top is template text. A `---` later in the template is a Markdown
  rule, as before.
- **Doubtful blocks** (no closing line, invalid YAML, or YAML that isn't a mapping, such as a
  list or a sentence) are left in the template and sent as text, with a warning in the log.
  That keeps a template that happens to start with a Markdown rule working.
- **Strict mode** raises instead: `split_frontmatter(text, strict=True)` and `sd check`. A host
  that stores templates should check them this way when they are saved.
- **Duplicate keys** are an error in both modes.

## YAML rules

The block is YAML 1.2, read safely:

- Only `true` and `false` (in any of `true`, `True`, `TRUE`) are booleans. `yes`, `no`, `on`
  and `off` are strings, so `tone: no` means the word "no", and `thinking: off` means `off`.
- There is no date type: `due: 2026-12-02` is the string `"2026-12-02"`.
- Numbers and `null` are as usual. A key with no value is `null`, which for the slot defaults
  means "not set".
- Values are not templates. `{{name}}`, `[[slot]]` and `<system>` inside a value are literal
  text, and stay so when a `context` default is rendered into the prompt.

Misspelt keys can't be rejected, since any key may be the host's, but a key that looks like
one struckdown reads (`retruns`, `thinkng`) is logged as a warning, and `sd check` shows it.
`name`, `description` and `version` are reserved for hosts and never warn.

## Outputs: `returns` and `excludes`

```yaml
returns: [feedback, grade]   # these slots, and no others
excludes: [notes]            # every slot but these
```

Give one or neither. Each is a list of slot names in the template (after includes are
resolved); a name that isn't a slot is an error. `[]` means what it says: `returns: []` has no
outputs, `excludes: []` has all of them. A key with no value is an error.

Every slot still runs and stays available to later slots: an excluded slot can feed a later
one. What changes is what the result calls its outputs:

- `result.outputs` holds only the outputs. Without either key it holds every slot, as before.
- `result.results` still holds every slot that ran, with its prompt and completion.
- `result.output_keys` is the list (or `None`), and `result.meta` is the whole block.
- Incremental events `SlotCompleted` and `SlotStreamStart` have `excluded=True` for a slot that
  isn't an output, so a host streaming to a browser can drop it.
- `sd chat` prints only the outputs, and `sd batch` writes only them as columns. `--all-slots`
  shows everything.

**Send `result.outputs` to a browser or another user, never the whole result.** The result
carries the excluded slots, their prompts, and `meta` (host keys and `context` defaults
included).

## Slot defaults

Six keys set defaults for the slots' options, with the same values as the options on a slot
([Model Overrides](../how-to/model-overrides)).

A plain value applies to every slot. A mapping is keyed by slot type, with `all` for the rest:

```yaml
temperature: 0.4         # every slot
thinking:
  all: low               # every slot ...
  think: high            # ... but think slots
  pick: "off"            # ... and pick slots
```

- Type keys are registered type names (`pick`, `bool`, `think`, `respond`, a custom type).
  Aliases work (`boolean` for `bool`), but two keys for the same type are an error. An untyped
  slot (`[[answer]]`) is a `respond` slot; `default` also names it. `all` is reserved: no slot
  type can be called `all`.
- Actions (`[[@search:x]]`) make no model call and take no defaults.
- Values are validated when the template is compiled, before any model call or action:
  `temperature: 3`, `max_tokens: 0` or `thinking: on` stop the run with a `TemplateSyntaxError`.
- Defaults in an included file are ignored; only the top-level template's apply, to every slot
  including those in included files.

### Priority

Highest first:

1. the slot's own option: `[[x|temperature=0.2]]`;
2. the caller's `extra_kwargs`;
3. the frontmatter's default for the slot's type;
4. the frontmatter's default for all slots;
5. the type's built-in default (`pick` 0.0, `poem` 1.5 and so on).

So a frontmatter default replaces the built-in per-type temperatures: `temperature: 0.4` sets
`pick` slots to 0.4 too. Use a mapping to keep them apart.

### `model` and `mode`

These choose where a slot goes, and work as `model=` and `mode=` on a slot do: they override
the run's model, and a caller's `extra_kwargs` can't override them.

- `model` is matched against the models passed to `complete()` (`registry=`), as a slot's
  `model=` is. A name that matches nothing raises a `ValueError` naming the frontmatter, before
  any call. With no models passed, the name goes to the provider as written.
- **Portability:** a template that names a model only runs where a model of that name (or
  alias) is passed. Prefer aliases (`model: careful`) that each host maps to its own models.
- An all-slots `model` leaves decision slots (`[[decide:x]]`, `mode=decision`) on their
  decision model. To move them, name the type: `model: {decide: other-decision-model}`. An
  all-slots `model` that is itself a decision model is an error.
- `mode` can only be set by type (`mode: {pick: decision}`), since sending every slot to a
  decision model makes no sense.

### `thinking`

The six levels are `off`, `minimal`, `low`, `medium`, `high` and `xhigh`; `false` also means
`off`. Leaving it out means struckdown says nothing and the provider's default applies. Quote
`"off"` or write it bare; both are the string.

The same rule applies wherever `thinking` comes from: a slot option, the frontmatter, or the
caller's `extra_kwargs`. Anything else (`True`, `"on"`, `"High"`, a number) raises
`ValueError` before the first call, whatever `strict_params` says.

**Advice.** Set `thinking` by type rather than for all slots. Reasoning pays on `think` and
free-text slots; on `pick`, `bool` and other structured slots it costs time and money for
little gain, and some providers refuse it: Anthropic's API, for one, doesn't allow thinking
together with forced tool use, which is one of the ways a structured answer can be asked for.
Check a template that sets `thinking` for all slots against each model it will run on.

## Context defaults: `context`

Default values for template variables, used when the caller doesn't pass them:

```yaml
context:
  tone: formal
  word_limit: 300
  criteria: [argument, evidence, structure]
```

- The run starts from `{**defaults, **caller_context}`: the caller wins, and "not passed" means
  the key is absent. A caller's `None` or `""` is kept.
- Any YAML value works: strings, numbers, lists, mappings. A default is an ordinary context
  value from then on: available in every segment, after `<checkpoint>`, to `{% if %}` and
  `{% for %}`, and to actions.
- Defaults are escaped like any caller value, so `[[x]]` or `<system>` in one is text.
- They aren't slots and aren't in `results` or `outputs`; the top-level ones are in
  `result.meta["context"]`.
- With `strict_undefined=True` (as `sd batch` uses), a variable with a default may be left out;
  one without still raises. `sd batch` fills a missing column from the default.
- Errors: `context` that isn't a mapping, a key that isn't a variable name, or a key that is
  also a slot name in the template.

### Defaults from included files

`context` is the one key an included file contributes, so a partial behaves the same included
as run on its own.

- **Nearer the top wins:** the caller, then the top-level template, then the files it includes,
  then the files those include. A file's defaults are its own `context` laid over those of the
  files it includes.
- **Two included files that disagree are an error,** naming both files, unless the file
  including them sets the variable itself. The same value in both is fine, as is one file
  included twice. Order of inclusion never decides. (The caller's value doesn't settle it: the
  template is wrong whatever is passed.)
- The namespace is flat: a partial's default is visible to the whole template.
- An `<include>` inside a `{% if %}` branch that isn't rendered still
  contributes its defaults, because `<include>` is resolved as text before rendering.
- `sd check` lists the effective defaults and the file each came from.

## Includes

`<include src="partial.sd"/>` inlines a file with its frontmatter removed. Apart from
`context`, an included file's frontmatter (`returns`, `excludes`, slot defaults, host keys) is
ignored: it describes a whole run, and only the top-level template's does. `result.meta` is
the top-level block as written.

Jinja's `{% include %}` isn't available when a template runs (the run-time Jinja environment
has no loader). The command-line tools that expand it (`sd flat`, `sd graph`, `sd explain`)
strip an included file's frontmatter too. `sd flat` writes the top-level block as it is and
warns if included files set `context` defaults, since the flattened copy no longer carries
them.

## Line numbers

Line numbers count lines of the file, the block included: parse errors, Jinja syntax errors,
unknown slot types, `PromptPart.line_number` and the lines `sd check` and `sd explain` show.

## `sd check`

```bash
sd check template.sd
```

Checks a template without running it or calling a model. It reads the block strictly and
reports every problem with its line in the file, then prints:

- the keys struckdown reads and the keys passed through, with near-miss warnings;
- each slot with its type and options (slot option over frontmatter over the type's built-in
  default; a caller's `extra_kwargs` would come between), and whether it is an output;
- the `context` defaults and their source files;
- the inputs the caller must pass, and any `context` default the template never uses.

It exits with status 1 on any error.

## Python

```python
from struckdown import split_frontmatter

fm = split_frontmatter(text)                 # lenient, as a run reads it
fm = split_frontmatter(text, strict=True)    # raises TemplateSyntaxError on a doubtful block
fm.meta                # {} without a block
fm.body                # the template without the block
fm.body_line_offset    # lines removed
```

`complete()` and the other entry points split the block themselves; pass the whole template.
`result.meta`, `result.output_keys` and `result.outputs` are described above. Results saved
before 0.22 load with `meta={}` and `output_keys=None`.
{% endraw %}
