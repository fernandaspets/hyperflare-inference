# Model development

Official model recipes live in
[`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes)
under `hyperflare_recipes/recipes/` and own model composition, checkpoint
mapping, state layouts, and graph preparation; reusable b12x model components
live in `hyperflare_recipes/components/`, while Helios-ABI modules stay in
`ignition/components/`. Each recipe's `recipe.py` defines a `Recipe` from
[`ignition/declaration.py`](../ignition/declaration.py) (checkpoints, serving
range, memory costs, speculation, sampling defaults) and passes its recipe
tuple to `ignition.cli.main(...)`. Follow [repository guidance](../AGENTS.md),
[preparation development](preparation-development.md),
[model preparation and serving](model-preparation.md), and
[GPU performance work](performance-work.md).

## Canonical model structure and semantics

Treat Transformers as the canonical model reference, inspecting installed call
sites before choosing an extension point. Reuse canonical modules or
instance-local hooks where their layouts and GPU work fit the serving contract;
replace the smallest coherent module (such as attention or MoE) when control
over latent KV, masks, or branch overlap requires it, avoiding global monkey
patches or Transformers forks. Judge reuse by recorded GPU work and preserved
semantics rather than preparation-time Python dispatch.

## Sampling and frontend metadata

- Verify recommended default sampling parameters against each model's model
  card, declare complete defaults via `SamplingDefaults` on
  `Recipe.sampling_defaults`, and cite the recommendation there. Never infer
  sampling policy from `generation_config.json`, `config.json`, Transformers
  defaults, or another model; model-card recommendations win over conflicting
  configs, unspecified filters stay disabled, and penalties stay neutral.
  Declare inclusive `SamplingRange` entries in `SamplingDefaults.ranges` only
  from author recommendations: requests clamp to declared ranges, absent ranges
  fix the parameter at its default, and seed remains request-controlled.
- Validate checkpoint configuration for structural data (EOS and template
  tokens, image preprocessing, vision position geometry) and export only
  first-class Protobuf fields plus tokenizer and chat-template assets. Never
  export raw generation, tokenizer, processor, or model config files; Helios
  consumes prepared settings without per-model sampling policy.

Ignition reads upstream chat templates from the downloaded Hugging Face
checkpoint (or a pinned HF source via `downloaded_template_asset` in
`ignition/preparation/frontend.py`). Bundled `assets/*.patch.json` files hold
only message-mark insertion offsets, pinned source metadata, and exact
source/result SHA-256 digests—never upstream template text.
`annotated_template_asset` verifies both digests, rejects changed source bytes,
and passes annotated text to native export without modifying the checkpoint.
Project-code templates mirror test fixtures under
`helios/tests/fixtures/templates/`; programmatic Rust encoders have no template
asset.

Frontend tests fetch pinned templates externally (no weights downloaded):

```sh
python tests/frontend/prepare_templates.py --output /tmp/flare-test-templates
export FLARE_TEST_TEMPLATE_DIR=/tmp/flare-test-templates
cargo test --manifest-path helios/Cargo.toml --features server --lib frontend::
cargo test --manifest-path helios/Cargo.toml --features server --test message_boundaries
```

Use `--hub-cache PATH` for another HF cache and `--recipe NAME` for selected
recipes. `FLARE_TEST_TEMPLATE_DIR` is test-only; checkpoint-tokenizer parity
requires the checkpoint's tokenizer assets.

## Prompt renderers and checkpoint boundaries

Every model integration supplies prompt rendering, tokenization, image
ordering, and reusable-prefix endpoints through the shared native frontend
(text Jinja, segmented Jinja, or programmatic Rust encoders). Plausible output
does not establish frontend correctness. Follow
[frontend metadata](../helios/model-contract.md#frontend-implementations) and
[native frontend interfaces](../helios/README.md#native-frontend).

### Canonical prompt semantics

- Pin the exact checkpoint tokenizer and authoritative template or encoder
  revision, preserving prompt bytes, token IDs, special-token handling,
  whitespace, tool serialization, reasoning history, generation headers, and
  continuation behavior. Deliberate inference transformations need an explicit
  semantic specification and independent reference tests.
- Render the normalized conversation from the shared request path (protocol
  decoding, instruction lowering, and tool-result normalization belong in
  shared code). Renderer selection describes prompt syntax only and never
  selects scheduling, cache policy, or execution behavior.
- Emit image sources in rendered placeholder order (moving images with
  reordered tool results) and preserve literal special-token spellings in user
  and tool content. Explicit request options override defaults, unsupported or
  malformed inputs fail explicitly, and existing cores retain their renderer
  selection and absent-field defaults.

### Complete-message endpoints

- Render the conversation once and record endpoints during output production.
  Tokenize each text or ordinary/special-token segment once, except that a
  Jinja prompt region whose request text spells a control token is encoded a
  second time. Never recover boundaries by re-rendering or re-tokenizing
  prefixes, searching rendered text, or injecting marker strings.
- Record the completed preamble and every completed normalized message in
  rendered order (including merged user runs, reordered tool results, and
  closing wrappers/separators; excluding the open assistant generation header
  and any leading BOS-only preamble boundary that maps solely to token 0, so a
  1-token BOS prefix never forms a checkpoint boundary or produces false
  `cached_tokens == 1` cache hits across unrelated prompts).
- Text renderers report UTF-8 byte offsets (not character counts or token IDs);
  segmented Jinja reports segment counts. Shared boundary mapping uses full
  encoding untrimmed offsets and accepts an exact cut only when every preceding
  token ends at or before it and every following token starts at or after it;
  omit cuts crossed by a BPE token or overlapping Unicode spans—never round to
  a nearby token or cache page.
- Final token endpoints must be sorted, unique, and strictly inside the prompt.
  Continuation truncation drops later endpoints; image expansion shifts
  endpoints without splitting an atomic image span. The scheduler owns
  checkpoint capture; renderers report positions only.

### Jinja integration

- Export an annotated template whose bytes, with mark annotations removed,
  reproduce the authoritative template (including any supported inference
  transformation). Preserve whitespace control and test rendered output.
- Text templates use `{% mark %}` for zero-output byte positions; segmented
  templates use `{% mark expression %}` (e.g., `{% mark ns.segments | length %}`)
  counting completed segments rather than serialized JSON bytes and preserving
  each segment's `allow_special` flag.
- Normalized image blocks carry `image_index`; segmented templates reordering
  images must emit `image_index` on every image segment, covering each source
  once so Helios reorders image sources and checkpoint hints identically.
- Place marks only at root output sites after a completed preamble or message
  (forbidden inside macros, captured assignments, or filter blocks—mark the
  root call site after return), covering tool-only messages and empty content
  with nonempty framing.
- Name every control token written by the template in template text, recipe
  defaults, or the prepared frontend contract's markers (reasoning delimiters
  and terminal markers, tool-call parser markers, image tokens). Added
  non-special tokens not named there are lexical: request text spelling them
  tokenizes to that token, and a control built from request fields (such as
  `'<|' + role + '|>'`) counts as request text.
- Load templates through the shared compiler without bypassing
  missing-annotation errors; compatibility substitutions apply only to exact
  template bytes of an existing supported core.

### Programmatic encoder integration

- Expose normalized-message byte endpoints directly from the authoritative
  encoder's append loop into the shared tokenizer/boundary path without a
  parallel formatter, carrying image sources, text, and endpoint ownership
  together through system insertion, adjacent-message merging, tool-result
  sorting, and wrapper emission.
- Maintain required upstream edits as focused commits in a pinned fork with
  coherent crate revisions and preserved licenses, validating against the
  independent upstream renderer.

### Content-block checkpoint hints

- Decode protocol hint fields into neutral message/block positions before
  rendering without altering prompt bytes, token IDs, image order, reasoning
  state, or request options, and without leaking hints into model output.
- Preserve block identity across byte-preserving concatenation, captures,
  macros, segment construction, and trimming so repeated equal text never
  shifts a hint; never guess a position after an unmappable transformation.
- Cover text blocks, image blocks (surviving atomic expansion), and whole tool
  results (including closing wrappers), reporting unsupported cases explicitly.
  Keep advisory cuts distinct from exact message marks: hints may use the last
  safe complete-token prefix before their byte endpoint without weakening exact
  validation or altering cache policy.
- Keep unhinted rendering free of hint-specific string copies and per-value
  hint allocations; measure unhinted latency and allocations when changing
  shared rendering machinery.

### Required validation

1. Compare the production renderer with the pinned authoritative reference
   using the real template/encoder and checkpoint tokenizer (rendered bytes,
   token IDs, image order, system/developer lowering, reasoning modes, tool
   choices, reordered tool results, continuations, expected errors).
2. Test boundaries with empty/repeated content, UTF-8, whitespace/BPE joins,
   merged users, wrappers, generation headers, image expansion, real template
   captures/macros, and block hints (stable history plus changing suffix inside
   one user message asserting identical prompts and the extra cut). Synthetic
   tokenizers do not establish checkpoint-tokenizer parity.
3. Exercise native request preparation for every HTTP protocol and load
   exported core frontend metadata, verifying backward compatibility with
   existing cores when changing defaults or loading.
4. Verify repeated-prompt and changed-suffix cache reuse end to end through the
   serving path (ordinary and speculative), checking consumed-prefix accounting
   and continuations. Report missing checkpoints, unrun hardware, and skipped
   tests explicitly.

Start from [frontend fixtures](../tests/frontend),
[native boundary tests](../helios/tests/message_boundaries.rs),
[native encoder/request tests](../helios/tests/deepseek_requests.rs), and
[HTTP protocol tests](../tests/server/test_protocols.py).

## Recipe components and speculative boundary

Reusable b12x model components (projection fusion, quantization loaders, branch
overlap, vocabulary-parallel heads) live in
[`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes).
Read quantization formats from checkpoint metadata without rescaling or
requantizing weights to force fusion, keep serving temporaries in compiled
forwards per
[serving temporary lifetimes](preparation-development.md#serving-temporaries-and-concurrent-lifetimes),
and follow [speculative execution](mtp-design.md) for width-one speculative
rounds and width transitions.
