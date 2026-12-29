# DeepSeek-V4.1-Flash(-1214): prompt encoding, special tokens, thinking, tools

Scope: how prompts are built and parsed for DeepSeek-V4.1-Flash-1214. Model internals are out of
scope; see `arch_layer_by_layer.md` and related files. All sources are read-only fetches made on 2026-12-16.

## Source abbreviations (pinned revisions)

| Tag | Base URL (pinned) |
|---|---|
| H1214 | https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522 |
| HFLASH | https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6 |
| VLLM | https://github.com/vllm-project/vllm/blob/b66b8efad5f0020a9df0249ab1fff420c6dfc2a9 |
| SGL | https://github.com/sgl-project/sglang/blob/c1afbba7d9a2711c2327c6a013842196f9ed14dd |
| DSR | https://github.com/deepseek-ai/deepseek-recipe/blob/935817c66f5d6e64838f419692545f06787e485f |
| PDF | DeepSeek_V41_Tech_Report.pdf from HFLASH (sha256 ba68e2e4...); "p.N L…" = PDF page and line of its `pdftotext -layout` extraction (`papers_and_reports.md`) |

`[H1214]/encoding/encoding.py#L1-L2` means `<H1214 base>/encoding/encoding.py#L1-L2`.

## 1. Authority order

1. `encoding/encoding.py` is the reference encoder. The model card says: "a Jinja-format chat
   template ... for reference only; in case of any discrepancy, the `encoding` implementation is
   authoritative" ([H1214]/README.md#L67). It also points to deepseek-recipe as the maintained
   production toolkit (#L69). The vLLM recipe repeats this at
   [VLLM]/recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml#L192-L209.
2. The golden fixtures `encoding/tests/test_output_{1..5}.txt` are byte-identical blobs in Flash,
   1017 and 1214 (same git oid in the HF tree API). The rendered prompt text therefore has not
   changed since launch.
3. `chat_template.jinja` (17077 B) is a port. It differs from encoding.py in the effort map and in
   argument handling (section 4).
4. The engines reimplement the encoder:
   - vLLM: Python [VLLM]/vllm/tokenizers/deepseek_v41_encoding.py and Rust
     [VLLM]/rust/src/chat/src/renderer/deepseek_v41/mod.rs
   - SGLang: through the `sgl-deepseek-recipe==0.2.3` bindings ([SGL]/python/pyproject.toml#L86)
   - deepseek-recipe: Rust ([DSR]/deepseek-recipe-encoding/src/v4/dsv41.rs)

## 2. Tokenizer and special tokens (verified from tokenizer.json @1589eba)

- BPE with a base vocab of 128,000 (ids 0..127999) and 1,283 added tokens, 3 of which (ids 0–2)
  re-declare base ids; ids run 0..129279. tokenizer.json is
  6,367,257 B, oid 6a15814d.
- tokenizer_config.json ([H1214]/tokenizer_config.json):
  - `add_bos_token: false`
  - bos `<｜begin▁of▁sentence｜>`, eos `<｜end▁of▁sentence｜>`, pad = the eos string
  - `model_max_length: 1048576`
- config.json: `bos_token_id 0`, `eos_token_id 1`, `pad_token_id 2`, `image_token_id 129264`.
- The encoder adds BOS itself (`add_default_bos_token=True`,
  [H1214]/encoding/encoding.py#L946-L980). Do not let a tokenizer add a second BOS.

| Token string | id | Role |
|---|---|---|
| `<｜begin▁of▁sentence｜>` | 0 | BOS |
| `<｜end▁of▁sentence｜>` | 1 | EOS; ends every assistant turn |
| `<｜▁pad▁｜>` | 2 | pad id in config.json |
| `<｜System｜>` | 128799 | system message start; also starts a mid-conversation system message |
| `<｜fim▁hole｜>`, `<｜fim▁begin｜>`, `<｜fim▁end｜>` | 128800-128802 | FIM (legacy) |
| `<｜User｜>` | 128803 | user turn |
| `<｜Assistant｜>` | 128804 | assistant turn |
| `<\|EOT\|>` | 128805 | legacy |
| `<｜tool▁calls▁begin｜>` ... `<｜tool▁sep｜>` | 128806-128814 | legacy V3-style tool tokens; the V4.1 encoder does not use them |
| repo/file markers | 128815-128820 | legacy |
| `<think>` / `</think>` | 128821 / 128822 | thinking delimiters |
| `｜DSML｜` | 128825 | DSML marker inside tool-call tags |
| `<｜begin▁sys｜>` / `<｜end▁sys｜>` | 128826 / 128827 | present; no use found in encoding.py |
| `<｜latest_reminder｜>` | 128828 | `latest_reminder` role (date/location/app metadata) |
| `<｜action｜>`, `<｜query｜>`, `<｜authority｜>`, `<｜domain｜>`, `<｜task｜>`, `<｜political｜>`, `<｜entity｜>`, `<｜title｜>`, `<｜safety｜>`, `<｜answer｜>`, `<｜search｜>` | 128829-128839 | "quick instruction" task tokens |
| `<dsml:` / `</dsml:` | 128840 / 128841 | present; the V4.1 encoder does not emit them (INFERRED from encoding.py, which uses `<｜DSML｜ ...>`) |
| search begin/end, `<｜extracted_url｜>`, `<｜read_url｜>` | 128842-128845 | search and browse tasks |
| `<｜end_of_query｜>` | 128846 | special=True |
| `<｜rl_image_pad｜>`, `<｜rl_image_start｜>` | 129262, 129263 | vision |
| `<｜deepseek_image｜>` | 129264 | image placeholder (= `image_token_id`) |
| grounding tokens (`<｜/polygon｜>` ... `<｜ref｜>`) | 129271-129278 | kept as control tokens only inside assistant content ([H1214]/encoding/encoding.py#L110-L127) |

Notes:
- `<tool_result>` is **not** an added token. It is plain text tokenized by BPE.
- config.json sets `dspark_noise_token_id: 128799`, the same id as `<｜System｜>`. Why DSpark uses it as
  its draft placeholder is unknown; see `open_questions.md` A.18.
- Injection safety. In 1214, `tokenize_prompt` and the `_Prompt` span tracker
  ([H1214]/encoding/encoding.py#L56-L187) encode special-token spellings found in user text and
  tool results as ordinary text. Only encoder-emitted spans become control tokens. This is the
  only behavioural change from Flash to 1214 in the encoder. vLLM ports it in
  [VLLM]/vllm/tokenizers/deepseek_v41.py#L26-L47, and the vLLM recipe comment says the same
  ([VLLM]/recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml#L192-L204). Implication
  (INFERRED): tokenizing the rendered string with a stock HF tokenizer would turn user-typed
  `<｜User｜>` into a control token. That differs from the reference.

## 3. Prompt grammar (encoding.py @1589eba)

Templates: [H1214]/encoding/encoding.py#L193-L206 and #L562-L573. The rendering logic is in
`render_message`, [H1214]/encoding/encoding.py#L721-L878.

```
<｜begin▁of▁sentence｜>
[<｜System｜>]                      # present if msg[0] is a system message, OR thinking mode adds an effort line (L754)
[Reasoning Effort: N (range 1-100, the higher the value, the more thorough the reasoning)\n\n]   # thinking mode, index 0 only
[system text][\n\n## Tools ... ]    # tools block appended to the system message
<｜User｜>{user text}
<｜Assistant｜><think>{reasoning}</think>{content}[\n\n<｜DSML｜ calls>...</｜DSML｜ calls>]<｜end▁of▁sentence｜>
<｜User｜><tool_result>{tool output}</tool_result>[\n\n<tool_result>...</tool_result>]
<｜Assistant｜>                     # generation prompt, followed by
   <think>                         #   thinking mode
   </think>                        #   chat (non-thinking) mode
```

- Chat mode prefixes each assistant turn with `</think>` and has no reasoning body. See
  test_output_2: `<｜Assistant｜></think>Hi there!...`.
- Tool messages. `merge_tool_messages` ([H1214]/encoding/encoding.py#L320-L366) folds `role:
  "tool"` messages into a user message as `<tool_result>{content}</tool_result>` blocks.
  `sort_tool_results_by_call_order` (#L369-L402) sorts them by tool-call order. Several blocks
  in one user message, and any text beside them, are joined with a blank line (`\n\n`, #L791).
- Mid-conversation system message. A later `role: "system"` renders as a new `<｜System｜>` block
  and counts as a "last user" boundary (`find_last_user_index`, #L698-L718). A user message that
  holds only tool results does not count. When tools change mid-conversation, deepseek-recipe
  renders `### Updated Tool Schemas` ([DSR]/deepseek-recipe-encoding/src/v4/dsv41.rs#L120-L200).
- `latest_reminder` role renders as `<｜latest_reminder｜>{text}` (test_output_3, test_output_4).
- Quick-instruction tasks ([H1214]/encoding/README.md#L279-L302):
  - The `action` task appends `<｜Assistant｜>` + `<think>`/`</think>` + `<｜action｜>`.
  - Other task tokens are appended directly.
  - Example from test_output_4: `...<｜User｜>世界著名温泉有哪些<｜Assistant｜></think><｜action｜>Search<｜end▁of▁sentence｜>`.
- Images render as `\n\n<｜deepseek_image｜>\n\n` inside user text (test_output_5).
- drop_thinking (default True, #L885-L943):
  - Reasoning from assistant turns before the last user boundary is removed.
  - It is disabled whenever tools are present, so agentic traces keep all reasoning.
  - test_output_1 shows the first turn's `<think>...</think>` kept after a tool-result message.
- README discrepancy. The "Basic chat" example in [H1214]/encoding/README.md#L142-L155 shows
  `<｜begin▁of▁sentence｜>{system_prompt}` without `<｜System｜>`. The code (#L754) and
  test_output_2 both emit `<｜System｜>`. Follow the code.

## 4. Thinking modes and reasoning effort

| Source | low | medium | high | xhigh | max | default | int 1-100 |
|---|---|---|---|---|---|---|---|
| HF encoding.py [H1214]/encoding/encoding.py#L579-L610 | 50 | rejected | 75 | rejected | 100 | "high" (75) | yes |
| HF chat_template.jinja (1214) [H1214]/chat_template.jinja#L25-L30 | 50 (minimal 50) | 75 | 75 | 75 | 100 | "high" | yes; "none" turns thinking off |
| HF chat_template.jinja (Flash) [HFLASH]/chat_template.jinja#L18-L23 | 50 | 62 | 75 | n/a | 100 | "high" (75) | yes |
| vLLM Python [VLLM]/vllm/tokenizers/deepseek_v41_encoding.py#L193-L224 | 50 | rejected | 75 | 75 | 100 | "high" | yes |
| vLLM tokenizer kwargs [VLLM]/vllm/tokenizers/deepseek_v41.py#L284-L306 | thinking defaults ON; `reasoning_effort="none"` turns it off; error lists low/high/xhigh/max/int | | | | | | |
| vLLM Rust [VLLM]/rust/src/chat/src/renderer/deepseek.rs#L347-L405 | 50 | | 75 | 75 | 100 | enabled("high") | yes |
| deepseek-recipe [DSR]/deepseek-recipe-encoding/src/v4/dsv41.rs#L21-L30; [DSR]/deepseek-recipe/src/protocol/reasoning.rs#L16-L70 | 50 (minimal and low go to Low) | to High (75) | 75 | 75 | 100 (ultra and max go to Max) | High | n/a |
| Tech report (API tiers) [PDF] p.29 L1548 (prompt), p.34 L1829-L1830 (tiers) | 50 | | 75 | | 100 | | yes |
| **vLLM recipe guide (prose)** [VLLM]/recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml#L2345-L2365 | **25** | rejected | **50** | 75 | 100 | **50** | yes |

- **Conflict.** The vLLM recipe guide says the open-source encoder maps low/high/xhigh/max to
  25/50/75/100 with a default of 50 (L2351, L2359, L2362). Every code path at the same vLLM SHA,
  and the HF encoder, maps them to 50/75/75/100 with default "high" = 75. The guide prose is wrong
  for code at b66b8efa. The vllm-project/recipes copy repeats the error
  (https://github.com/vllm-project/recipes/blob/00effd86a8e9a10d88d21e03d2d00550dbd136aa/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml#L557-L565).
- Prompt wording.
  - Encoder: `Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the
    reasoning)\n\n`.
  - Tech report §5.1.4: "Reasoning Effort: {effort} (range 1–100; higher values request more
    thorough reasoning)".
  - The wordings differ. Use the encoder string; it matches the golden fixtures.
- The effort line is rendered only at message index 0 and only in thinking mode. Chat mode never
  carries an effort line (test_encoding.py L239-L245).
- In thinking mode the generation suffix is `<｜Assistant｜><think>`. In chat mode it is
  `<｜Assistant｜></think>`.
- SGLang reads its server default effort from env `SGLANG_DSV41_REASONING_EFFORT`
  ([SGL]/python/sglang/srt/entrypoints/openai/serving_deepseek_recipe.py#L51-L54).

## 5. Tool-call format (DSML, V4.1 spacing)

Tool schema block: TOOLS_TEMPLATE at [H1214]/encoding/encoding.py#L617-L657. Each schema is one
JSON line under `### Available Tool Schemas`.

Call format. Tag names carry a leading space after `｜DSML｜`: `" calls"`, `" invoke"`, `" parameter"`
(#L562-L573). The V4 unspaced form is rejected (test_encoding.py L369-L375).

```
\n\n<｜DSML｜ calls>
<｜DSML｜ invoke name="get_weather">
<｜DSML｜ parameter name="location" string="true">Beijing</｜DSML｜ parameter>
<｜DSML｜ parameter name="days" string="false">3</｜DSML｜ parameter>
</｜DSML｜ invoke>
<｜DSML｜ invoke name="...">...</｜DSML｜ invoke>     # parallel calls = several invokes in one block
</｜DSML｜ calls><｜end▁of▁sentence｜>
```

Argument encoding:
- `encode_arguments_to_dsml` (#L660-L691) writes `string="true"` with the raw text for `str`
  values. Every other type is JSON with `string="false"`.
- Parsing: `parse_tool_calls` (#L1026-L1079) and `parse_message_from_completion_text`
  (#L1082-L1126).
- encoding.py accepts `function.arguments` as a JSON string (test_input_1 does this). The Jinja
  template raises on a string and needs a dict ([H1214]/chat_template.jinja#L250).

Engine parsers:

vLLM. Server flags `--tokenizer-mode deepseek_v41 --tool-call-parser deepseek_v41
--enable-auto-tool-choice --reasoning-parser deepseek_v41`
([VLLM]/recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml#L54-L73).
- Terminals: `<｜DSML｜ calls>`, plus a tolerated variant `<｜DSML｜ tool_calls>`
  ([VLLM]/vllm/parser/deepseek_v41.py#L17-L75).
- Shared V4 state machine ([VLLM]/vllm/parser/deepseek_v4.py):
  - Parameter regex with optional `string` (#L61-L79).
  - `string="true"` stays raw. Otherwise the value goes through `json.loads`, falling back to the
    literal (#L101-L140).
  - Thinking requests start in the REASONING state. A tool-call start inside `<think>` ends
    reasoning. Several invokes per block are supported, and text after a tool block is dropped
    (#L226-L326).
  - Thinking defaults to True (#L329-L347).
- Registrations:
  - [VLLM]/vllm/reasoning/__init__.py#L35-L36
  - [VLLM]/vllm/tool_parsers/__init__.py#L45-L46
  - [VLLM]/vllm/tokenizers/registry.py#L54
  - [VLLM]/vllm/renderers/registry.py#L27
  - docs at [VLLM]/docs/features/tool_calling.md#L442-L448
- Rust parser: [VLLM]/rust/src/parser/src/tool/deepseek_dsml/deepseek_v41.rs.

SGLang:
- `DeepSeekV41Detector` subclasses `DeepSeekV32Detector` with the spaced tag names. Its structural
  tag is `deepseek_v4_1` ([SGL]/python/sglang/srt/function_call/deepseekv41_detector.py#L1-L17).
  It is registered as `deepseekv41` ([SGL]/python/sglang/srt/function_call/function_call_parser.py#L94).
- The reasoning parser is `deepseek-v41`, which maps to `DeepSeekV4Detector`
  ([SGL]/python/sglang/srt/parser/reasoning_parser.py#L2779).
- `--reasoning-parser auto --tool-call-parser auto` resolves to these by architecture
  ([SGL]/python/sglang/srt/parser/template_detection.py#L1049-L1050).

## 6. Recommended sampling

| Source | temperature | top_p | other |
|---|---|---|---|
| 1214 model card [H1214]/README.md#L79-L82 | 1.0 | 1.0 | context_window 1M tokens; max_tokens >= 256K |
| Flash model card [HFLASH]/README.md#L168-L175 | 1.0 | 0.95 or 1.0 | |
| Flash eval setting [HFLASH]/README.md#L109-L111 | 1.0 | 0.95 | effort 100 |
| 1214 inference/README.md#L57 (example CLI) | 0.6 | n/a | example only |
| 1214 inference/generate.py defaults | 1.0 | n/a | thinking-mode "chat", max-new-tokens 200; uses `tokenize_prompt` (L158) |
| vLLM guide [VLLM]/recipes/.../DeepSeek-V4.1-Flash.yaml#L2378-L2380 | 1.0 | 0.95 | effort 100, max_tokens >= 256K |

## 7. Worked example (golden fixture, verbatim)

Input [H1214]/encoding/tests/test_input_1.json:
- thinking_mode "thinking"
- tools get_weather and search
- messages: system "You are a helpful assistant."; user; assistant with reasoning_content and a
  get_weather call whose arguments are a JSON string; tool result; final assistant turn

Output [H1214]/encoding/tests/test_output_1.txt. The two tool schemas and part of the tools
preamble are elided here as `...`:

```
<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)

You are a helpful assistant.

## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜ calls>" block like the following:
...
String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.

Otherwise, output directly after </think> with tool calls or final response.

### Available Tool Schemas

{"name": "get_weather", ...}
{"name": "search", ...}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
<｜User｜>What's the weather like in Beijing?<｜Assistant｜><think>The user wants the weather in Beijing. I should call get_weather.</think>

<｜DSML｜ calls>
<｜DSML｜ invoke name="get_weather">
<｜DSML｜ parameter name="location" string="true">Beijing</｜DSML｜ parameter>
<｜DSML｜ parameter name="unit" string="true">celsius</｜DSML｜ parameter>
</｜DSML｜ invoke>
</｜DSML｜ calls><｜end▁of▁sentence｜><｜User｜><tool_result>{"temperature": 22, "condition": "sunny", "humidity": 45}</tool_result><｜Assistant｜><think>Got the weather data. Let me format a nice response.</think>The weather in Beijing is currently sunny with a temperature of 22°C and 45% humidity.<｜end▁of▁sentence｜>
```

Chat-mode counterpart ([H1214]/encoding/tests/test_output_2.txt):
`<｜begin▁of▁sentence｜><｜System｜>You are a helpful assistant.<｜User｜>Hello<｜Assistant｜></think>Hi there! How can I help you?<｜end▁of▁sentence｜><｜User｜>What is the capital of France?<｜Assistant｜></think>The capital of France is Paris.<｜end▁of▁sentence｜>`

## 8. Practical notes for a local harness (INFERRED from the above)

- Render with encoding.py (or vLLM's port). Do not use the Jinja template if you need parity with
  the reference: its effort map differs, and its argument handling is stricter.
- To tokenize, use `tokenize_prompt`, not `tokenizer.encode(rendered_string)`. That keeps
  injection-safe behaviour.
- Stop on EOS id 1. In thinking mode, budget max_tokens for the trace.
- A generation that ends in `</｜DSML｜ calls>` followed by EOS is a tool turn. Feed results back as
  a user message of `<tool_result>` blocks in call order, joined with a blank line.

## Open questions
- The meaning of `dspark_noise_token_id = 128799` (shared with `<｜System｜>`). Not found in the
  serving code reviewed here.
- `<dsml:` / `</dsml:` and `<｜begin▁sys｜>` are added tokens with no emitter in encoding.py. Their
  use is not found.
