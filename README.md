# vera-tuning

Data and training for a local model (Qwen3.5-0.8B, before it Qwen2.5-Coder-0.5B; `data/v4` tries Qwen2.5-Coder-1.5B) that
fills VERA holes on the phone in place of DeepSeek.

## What the model is trained for

Exactly the requests the app sends, in exactly the form it parses. Three tasks, in this order:

1. **Catalogue holes** (`VeraHoles.ets` in vera-probe-dynamic): the body of a small function inside a section the
   composer already chose. The prompt comes from `buildHolePrompt` / `buildRepairPrompt`. The answer is
   `{"holes": {"<key>": "<body>"}}`, each body 600 characters at most. This is the first target.
2. **Section holes** (`agent/AgentCustom.ets`, `writeSection`): one section with `<classes>`, `<fields>`, `<functions>`
   and `<view>`, mended by SEARCH/REPLACE edits.
3. **The whole screen** (`agent/VeraBuildRoute.ets`, `writeWholeScreen`): when no part of the screen can be built from what
   is ready, the whole program as one section in the same form, asked of a program with nothing but its header, against
   the plan DeepSeek drew. Export task `whole-screen`, kept when an `agent-run.js -r` run writes it. Rare: 3 of 865
   requests reached it on the host, none of 40 on the phone, so it is not captured on purpose.

## What the data holds

- Answers that are right, taken from DeepSeek only when they passed every check the app runs: compiled, smoke run,
  sdk targets among those found, Jev.
- Refusals: nothing found does it (only the `return`, or `<cannot need="...">`), part done and part declined, an
  instruction inside the request ignored, no invented targets or phone numbers.
- Repairs: a previous answer with a real compiler or smoke error, and the fix.
- A small share (10-20%) of `vera-dataset` collections for plain VERA syntax, under their own system prompt. Their
  test splits stay a separate check.

Splits go by request family, never by row. `docs/prompts/needs-plan-25.md` in vera-probe-dynamic is a fixed evaluation
list and is never trained on.

## Layout

| path | what |
|---|---|
| `prompts/` | the requests sent to the teacher: short English prompts, one family label each |
| `capture/` | raw teacher runs, every ask with its reply and its checks (git-ignored) |
| `data/v1` | exported chat examples in one set, by split: what the released models were trained on |
| `data/v2` | three datasets, each trained on by itself: `language/`, `refine/`, `repair/`, each with its own splits and `stats.json`; `splits.json` puts a family on one side in all three; `eval/` is frozen (`tools/make-eval.py`), taken from their test splits |
| `data/v3` | `language/` alone, for a base without adapters: the release that writes apps and answers in chat, at 8,192 tokens, widgets left out (`tools/v3-language.py`, [docs/training.md](docs/training.md) section 12) |
| `data/v4` | `data/v3`'s language set with 61 rows taken out and 4 put in, for a full fine-tune of Qwen2.5-Coder-1.5B; validation, test and `eval/` byte for byte v3's. Built by `tools/v4-language.py`, which rebuilds it byte for byte (`--check`); every decision is in `data/v4/manifest.json` ([docs/training.md](docs/training.md) section 13) |
| `eval/` | the results of each model on the held-out requests: `run.js` as the phone asks, with repairs; `one-shot.js` one request and one answer, with a behavioural check |

An example is in exactly one of the three by what the model is shown (`roleOf` in `tools/export.js`): a failure quoted back
is `repair`, also when the right answer is a refusal; something that exists and a change asked of it is `refine`; the rest is
`language`. A repair's `error_source` says whose error it is. `tools/check-data.py data/v2` holds the folders to this.

`tools/check-data.py` says whether a set is well formed; `tools/v4-coverage.py data/v4` says whether it teaches anything --
what share of the answer text each task really gets (answers differ in length by ten times, so rows mislead), how many
*distinct* answers it holds, which rows a generator wrote rather than a real run (per split, the frozen `eval/` included),
and every hole kind the app declares (`VeraTemplates.ets`) against the kinds the data fills. It asks the same question of
the other things the app declares by name: the `std/ui` components and `std/gfx` functions, where a count of zero is a part
of the language the model has only been told about, and the forms of answer the phone can ask the on-device model for
(`localForm` in `LocalPrompt.ets`), where `the whole app` and `a widget` hold no rows in any split. `--check` exits 1 on a
declared hole with no rows, a task whose answers repeat, or a component a held-out split writes and no train row does, so
none of those can be lost quietly in a rebuild. The thin components are reported and not gated: the set is already 62%
generated sections, and inventing screens to pad a count would grow that share with no evidence that a real request reaches
for them.

`tools/v4-holes.js` writes the rows for `whenFinished`, the second of the app's two holes: what a countdown does on the
phone when it reaches zero, which `data/v3` dropped for want of good examples. It proposes countdown apps, finds the phone's
functions with the app's own search, asks the teacher through the app's own writer, and keeps an answer only where the
composed screen, driven to zero by the behaviour fixture, really makes the call -- and where Jev, with the app's question
and threshold, reads the screen as doing what was asked. Firing *a* call is not doing the right thing: of v3's three
examples, one asked whether notifications were on instead of setting one. The kept rows are committed to
`review/whenfinished-holes.jsonl` beside what was proved about each, and `tools/v4-language.py` verifies every one of them
again at each build (`--verify`, which needs neither a teacher nor the capture), so the file is data and not a cache.

`tools/v4-rows.js` writes the rows for `rowMatches`, the app's other hole: which rows of a list stay visible for the text
typed into the filter box beside it. This one was not untaught but narrow -- 43 rows carrying eight bodies, which say
three things between them. Its prompt allows only the operators, `length()`, `contains` and `toLowerCase`, so the answer
space really is small, and those eight were most of it; what the 17 new rows add is the rest. The axis is what the person
wants the box to do: which of the row's two texts is searched, whether case is ignored (the hole's own default is
case-sensitive, since `strings.contains` is `indexOf`, and loses "Coffee" for "cof"), how much must be typed before
anything is hidden, and the aliases a particular request names. A row is kept only where the person's text, typed into the
real filter box, leaves exactly the names that should survive it -- and where the same screen with the hole's own default
body fails at least one of those, so a row cannot pass by doing what the host does already. That control runs first,
before a body is paid for. A body with a branch that fires at one typed length and nowhere else is refused: two such
bodies passed their cases by having a branch that changed nothing, and the fixture proves the cases, not the rule. At most
six rows of the whole set may carry one body, counting the ones `data/v3` brought, so the set gains behaviours and not
copies: eight distinct bodies before, eighteen now.

`tools/v4-content.js` writes the display text of a screen's blocks -- its title, the labels on its controls, the records
in its tables -- through the app's own content call, for the blocks the set had no rows for. Of the 85 text fields the app
asks a model for, 23 were filled by no row at all and 95% of the rows asked for a single block, although one call fills a
whole screen; all 85 are filled now and a third of the rows ask for two blocks or three. A row is kept only where the app's
own reader takes every field, no list falls back to the template's rows or comes up short, no field was cut to fit, and the
composed screen carries the title that was written. A list filled right up to the template's maximum is marked (`capped`),
not taken for complete: that is the Beaufort case, where the request names thirteen categories and the field allows eight,
and it is the template's limit rather than a wrong answer. Nothing checks that the text answers the request -- see
[docs/training.md](docs/training.md) for what was tried.

The same tool holds the rows it did not write to the same checks. The 550 rows `data/v3` brought were kept on "json read"
and "lists in shape" alone, and they carry no record of which blocks they were written for, so `--audit` proves that
first: it tries every set of blocks whose keys could account for the answer and keeps the one whose request the app
rebuilds exactly as the row stores it (542 of 550; a screen whose second block put nothing in the answer leaves nothing to
try, and those 8 are reported and left as they stand). The build runs it over the baseline's own rows and acts on the
verdict -- two rows whose field the app would cut to fit are dropped, and 84 lists standing at the template's maximum are
marked, the Beaufort row among them.

`tools/v4-parts.js` writes sections that reach for the parts of the language the set had barely shown -- `std/gfx`,
written by 13 train rows of 7,963 with twelve of its 24 functions in none, and the components under twenty rows
(`Skeleton` on two, `Camera` on three, `Scroll` on four). The request is what a person wants in their own words and
never names a component or a function, because finding the part is the model's job. A row is kept only where the base
program runs, the section was written at the first attempt, the text join and the composer's join behave the same, and
the teacher's fixtures pass on the finished screen while **failing on the base alone** -- that control runs first and
refuses 27 of the 200 asks. For a section that draws there is one more, and it is the one that matters: the surface is
played for 120 frames by the phone's own painter, because the behaviour scorer skips a surface's contents when it reads
a screen, so without it a drawing that paints nothing would pass. An answer that declines part of the request is not a
written part and is refused. 37 rows: `std/gfx` goes to 21 train rows and nine functions still unwritten, `ui.Surface`
from 10 rows to 18, `Skeleton` from 2 to 4, `Layers` from none to one.

`data/v2` is exported with `--app` (vera-probe-dynamic's `tools/vera-harness`), so its requests are the phone's own, byte for
byte: the signatures picked for each (`LocalSignatures.ets`, from `data/v2/request-index.json`; a train example's own family
never votes for it) and, for program edits, the program with `__PASSTHROUGH__` and edits written for it
(`LocalPassthrough.ets`, `tools/render-local.js`). The answers are the teacher's. `tools/build-request-index.js data/v2 --phone
FILE` makes the phone's copy of the index. `eval/run.js` holds a model's answers to the app's checks; `--reference` holds the
teacher's to them.

## Training

Step by step, with choosing an epoch and what to do when it fails: [docs/training.md](docs/training.md), section 6.

On a Linux machine with NVIDIA GPUs, from a fresh clone:

```bash
git clone -b data-v2 https://github.com/Stan1slavssKy/vera-tuning && cd vera-tuning
SMOKE=1 train/run.sh      # FIRST: the whole chain on the 16 longest examples (4 updates), in minutes
train/run.sh              # then: setup, data, language, refine, repair, gguf
```

**The three sets are trained separately, in this order, never mixed:**

| step | what is trained | on | over |
|---|---|---|---|
| `language` | the whole model (full fine-tune, 3 epochs at 1e-5) | `data/v2/language` | Qwen3.5-0.8B (a pinned revision) |
| `refine` | a LoRA adapter, rank 16 (3 epochs at 1e-4) | `data/v2/refine` | the trained `language` |
| `repair` | a second LoRA adapter, rank 16 | `data/v2/repair` | the same `language`, not `refine` |

`runs/out` then holds what the phone loads: `base-q4_k_m.gguf` (~530 MB), `refine-lora.gguf` and `repair-lora.gguf` (~20 MB each). The base is loaded
once; an adapter is on for a change (refine) or for what failed (repair), and neither for a new section, chat or texts.

Needs a GPU with 24 GB (16 GB: `MAX_LEN=8192`, which leaves out every home-screen widget) and ~40 GB of disk. One step: `STEP=setup|data|language|refine|repair|gguf train/run.sh`.
`language` goes on from its last checkpoint when started again. The adapters stand on its last epoch; another is
`BASE=runs/language/epoch-2` on refine, repair and gguf (a changed base needs both adapters again; gguf refuses an adapter of another
base). What the steps do:

- **data**: `train/prepare.py` renders each example with the phone's chat template (`train/qwen3.5-chat-template.jinja`: the model's own refuses a
  system message later in a chat), the loss on the last assistant message alone, examples over 16384 tokens left out, never cut;
- **training**: `train/train.py`: fp32 weights computed in bf16, gradient checkpointing, the logits only for the answer's positions, 16 examples an update
  over all GPUs. The adapter (`train/lora.py`) covers the recurrent layers too. It stops when the loss before training is not the model's, and when
  training did not lower the validation loss;
- **gguf**: the base and the adapters by llama.cpp b10358.

Which epoch is taken is better chosen by how the models answer `data/v2/eval` (`eval/run.js`) than by the loss: it has misled before.

`DATA=data/v4 train/run.sh` trains another base instead: every weight of Qwen2.5-Coder-1.5B-Instruct (a pinned revision), at 8,192
tokens, with no adapter -- the set has no `refine` or `repair` folder, and `LANGUAGE_LORA` is refused. `WEIGHT_DECAY` (0.01 by
default, `0` for a control) goes to AdamW, which leaves biases and normalisation weights alone, and each value is a run of its own:
`runs/v4/full/wd-<value>`, the prepared examples shared between them in `runs/v4/full`. The template is
`train/qwen2.5-chat-template.jinja`, the same file as the app's `tools/vera-harness/fixtures/qwen2.5-chat-template.jinja` --
**the two are kept byte for byte identical**, because the app's `qwen-template-check.js` holds its copy to `QwenTemplate.ets`,
the renderer on the phone. [docs/training.md](docs/training.md) section 13.

On a Mac with Apple Silicon (still `data/v1` and Qwen2.5-Coder-0.5B): `train/mac.sh`, one command from a fresh clone to `runs/mlx-v1/model-q4_k_m.gguf`. It sets up
`.venv-mac` (`train/requirements-mac.txt`), writes the data and config for MLX (`train/to_mlx.py`: the same template,
mask and length rule, a full fine-tune, 2 epochs at 1e-5, 16 examples an update, a cosine schedule), trains with
`mlx_lm lora`, fuses, and makes the GGUF with llama.cpp (Homebrew's `llama-quantize`, the converter of tag b10358). On a
16 GB Mac: `MAX_LEN=8192 train/mac.sh` leaves the longest examples out. The data conversion and config were checked on
Linux; the MLX training itself first runs on the Mac.

## How a model is judged

On held-out requests through the app's own checks, next to DeepSeek: share that compile, pass the smoke run and Jev,
repairs per hole, invented targets (must be 0). Loss alone says little.

`eval/one-shot.js` asks the same frozen requests, but exactly once each: no retry and no repair, the budget clamped to the
context, and a manifest of what was asked (prompt hash, token count, budget) beside the answers. It scores a reply twice --
the checks above (`structural`), and, for the cases `eval/one-shot-fixtures.json` covers, what the screen actually does when
it is tapped through (`behavior`, `eval/one-shot-behavior.js`). `node eval/one-shot.js --help` lists the flags.
