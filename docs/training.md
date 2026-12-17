# Training the local VERA model

How training works: the model, the data, what the scripts do, how the result is judged. Written for someone new to the project and for
whoever continues the work. `README.md` has the short version of how to run it; this is the whole of it.

The scripts and data described here are on the branch `data-v2`.

Numbers are as of 1 December 2026.

**Status:** the original checks below describe the pre-training baseline. A subsequent VERA v2 run completed with the optional
8K memory settings documented in section 6; this change records those operational settings, not a quality evaluation of the new model.
The original validation scope is in section 9.

## 1. The task

A HarmonyOS app turns a person's phrase ("workout tracker") into a small program in the VERA language and shows it as an ordinary screen. The screen is
assembled from ready blocks, and a model writes what is missing. Today that is DeepSeek, in the cloud. We train **Qwen3.5-0.8B** to do it on the phone:
new sections of a screen, changes to a finished program, repairs of errors, chat, texts, widgets. The plan of a screen stays with the cloud.

DeepSeek is the teacher: the small model learns from its checked answers (distillation). It gets the same requests the app sends and answers in
the form the app already parses.

The previous model (`vera-qwen3.5-0.8b-epoch2`, a LoRA on `data/v1`) on a run of 31 apps: small program edits 16 of 45, rewriting a whole program 0 of 26,
refusing the impossible 24 of 24. Supposed causes: it did not see function signatures, a third of the answer's text was copies of unchanged fields, it
learned repair on another model's errors, and nearly all requests were "show" and "add". These are hypotheses; training will test them.

## 2. What is trained

One base and two switchable adapters. Each is trained separately; the sets are never mixed.

```mermaid
flowchart LR
  Q[Qwen3.5-0.8B] -->|full fine-tune, language| B[base]
  B -->|LoRA, refine| R[refine adapter]
  B -->|LoRA, repair| P[repair adapter]
```

| part | training | data | when it is on, on the phone |
|---|---|---|---|
| base | every weight | `language` | always: new section, chat, texts, widgets |
| `refine` | LoRA over the base | `refine` | a request to change something that exists |
| `repair` | LoRA over **the same base**, not over `refine` | `repair` | the code did not pass a check |

Why: the base is loaded once, an adapter is ~20 MB, and it can be retrained by itself (for example `repair` on the new model's errors). If the base changes,
both adapters have to be trained again.

The model: 752M parameters, 24 layers: 18 recurrent (linear attention) and 6 with ordinary attention (every fourth), hidden size 1,024, vocabulary 248,320.
The revision is pinned in `train/run.sh`. On the phone: llama.cpp on the CPU, Q4_K_M, context of 16,384 tokens.

## 3. Data

### Which example goes in which set

By what the model is shown (`roleOf` in `tools/export.js`): an error in the request is `repair`; something that exists and a change asked of it is `refine`; the rest is
`language`. An example is in exactly one set. Train, validation and test are split by **topic** (family, `data/v2/splits.json`): a topic is on one side in all three sets.

| set | train | validation | test |
|---|---|---|---|
| `language` | 5,417 | 272 | 409 |
| `refine` | 7,071 | 586 | 988 |
| `repair` | 3,689 | 127 | 179 |

What train is made of:

| set | contents |
|---|---|
| `language` | sections 3,531: added to a finished app 1,966, real first ones 1,053, from templates 512; chat 950; widgets 215; catalogue content 402; other 319 |
| `refine` | program edits 4,850 (of them 880 small and 560 from templates); section edits 1,525 (of them 254 small); refusals 515; whole rewrites 181 |
| `repair` | code broken on purpose 1,903; teacher's errors 1,571 (544 of them made while writing sections added to a finished app); previous model's errors 113; programs assembled wrong 102 |

A "real first section" went the app's whole way, from the request and the plan to the section that was missing. "Added to a finished app": DeepSeek made up
the request looking at a finished screen.

### Where the examples come from

```mermaid
flowchart LR
  A[request] --> B[the app's own path, on a computer] --> C[DeepSeek writes code] --> D{checks} -->|passed| E[dataset]
```

Checks: it compiles; it runs, with every handler tapped; it calls only phone functions that were found; a judge model (Jev) confirmed the request was met.
**Section edits** are checked once more for behaviour (`tools/behaviour.js`): a model writes a test from the request and the screen, the test is run before and after
the change, and a judge reads what is disputed. 1,877 were checked, 265 (14%) were rejected and removed. Unchecked section edits are not taken.

Made without the teacher: small edits (`tools/small-edits.js`, screens before and after compared), templates (`tools/templates.js`, computations verified against JavaScript), and
breakages for `repair` (`tools/mutate.js`: working code is broken, so the right answer is known).

Answers read and found wrong are in `review/wrong-answers.jsonl`; the export (`faulty` in `tools/export.js`) drops those, buttons that "copy" (the phone gives
the app no call that writes the clipboard, so every such answer invented or misused one), a second clock beside the program's own, a chat change of something
that is no widget, and a held-out answer that train has whole. A live answer is reduced to the one line the app reads for each label.

Known inaccuracies: by samples, about 8% of program edits (149 sampled) and 11% of new sections (120 sampled) do not do quite what was asked. The teacher's
`repair` answers for sections were not checked for behaviour.

A targeted follow-up on the exported v2 train split reviewed 11 program edits and 12 new sections with Inkling 2 Mini.
The app harness verified three revised answers: room selection filters the intended group, step distance displays two
decimal places, and frame margin appears as a single figure. The checks use the same program and inputs for the original
and revised answers. [Reviewed answer manifest](../review/answer-fixes.jsonl)

The phone-format exporter applies these replacements to exact training rows after rendering. Each entry records the SHA-256
of the original messages, the revised assistant content and the observed behavior.

### What is in a request

- **Signatures by request (RAG).** The full reference of components does not fit in the context. Similar past requests are found and the calls of their checked
  answers taken: 20 signatures, about 630 tokens. On held-out requests this finds 88% of the calls that are not already in the request; embeddings over
  component descriptions gave 44%. The index is built from train only (`language` and `refine`), and an example's own topic is left out of its search. Signatures get into the
  request only this way.
- **`__PASSTHROUGH__`.** A handler returns the new state. Unchanged fields are replaced by this word and the app expands it:
  `return {count: state.count + 1__PASSTHROUGH__};`. Program-edit answers became 44% shorter.
- **Call arguments.** A search for phone functions always shows `sdk.call("target", [], ...)`, also when the description says which parameters are required. On the way to the
  local model (not to DeepSeek) the required ones are written into it: `["switchFlag", "<switchFlag>"]` (`LocalCallHints.ets`).
- Requests match the phone's: they are assembled by the app's own code (`tools/render-local.js`, `LocalPrompt.ets`, `LocalSignatures.ets`, `LocalPassthrough.ets`). With
  `--phone-files` the phone functions block is rebuilt by the app's search (`lookupText`); without it the recorded block is kept, with intents' call lines as the
  phone's search writes them (`tools/call-hints.js`).

### Examples (shortened)

`language`, a new section. The request is `count words in text`, the section shows the number of words; the answer is a counting function and
`ui.NumberStat("accent", "Words", ...)`.

`refine`: the answer is find-and-replace blocks. The request is `Begin instead of Start on the button`:

```
<<<<<<< SEARCH
   ... ui.Button("primary", "Start", "onStart", 0, !state.running) ...
=======
   ... ui.Button("primary", "Begin", "onStart", 0, !state.running) ...
>>>>>>> REPLACE
```

`repair`: the request has a broken program and `33:28 E2019 expected number, found string`:

```
<<<<<<< SEARCH
   let number: number = state.numberText;
=======
   let number: number = strings.toNumber(state.numberText, 0);
>>>>>>> REPLACE
```

## 4. Preparing an example (`train/prepare.py`)

1. The messages are rendered with **the phone's chat template** (`train/qwen3.5-chat-template.jinja`). The model's own does not do: it fails when a system
   message is not the first.
2. The text becomes tokens.
3. The loss is computed **on the answer only** (the last assistant message); everything before it is masked.
4. The answer ends with `<|im_end|>`, which the phone waits for.
5. Examples over 16,384 tokens are **left out, never cut**: a cut answer teaches the model to stop in the middle.

| set | kept | left out | tokens in all | trained on (answers) |
|---|---|---|---|---|
| `language` | 5,385 | 32 | 31.3M | 2.4M |
| `refine` | 7,071 | 0 | 30.7M | 4.6M |
| `repair` | 3,652 | 37 | 23.1M | 1.0M |

## 5. Training (`train/train.py`, `train/lora.py`)

| | base | adapters |
|---|---|---|
| what changes | all 752M parameters | 10.2M (1.4%) |
| epochs | 3 | 3 |
| learning rate | 1e-5 | 1e-4 |
| examples per update | 16 (over all GPUs) | 16 |
| updates | about 1,010 | about 1,330 (`refine`), 690 (`repair`) |
| schedule | 3% warmup, cosine | same |
| gradient clipping, weight decay | 1.0 and 0 | same |
| precision | fp32 weights, computed in bf16 | base bf16, adapter fp32 |

- **fp32 for the base:** at so small a step, updates of bf16 weights would be lost to rounding.
- **Memory:** gradient checkpointing, one example at a time with gradient accumulation, and logits only at the answer's positions (over a whole long request they
  would take some 16 GB).
- **LoRA:** rank 16, alpha 32, `layer(x) + (alpha/rank) · B(A(x))`. B starts at zero, so an adapter changes nothing at first. 150 layers are covered: 18 recurrent
  x 3 (`in_proj_qkv`, `in_proj_z`, `out_proj`), 6 attention x 4, 24 MLPs x 3. It is our own implementation, saved in the PEFT format.
- **Saving:** weights after each epoch in `runs/<set>/epoch-N`. An interrupted base run goes on from its last checkpoint; an adapter starts again unless resumable training state is enabled (below). Adapters take the
  base's last epoch; another can be given (`BASE=`).
- **Stops:** loss before training above 2.5 (the model is built wrong); validation loss did not fall after training.

## 6. Running it (`train/run.sh`)

```bash
SMOKE=1 train/run.sh        # first: the whole chain on the 16 longest examples, 4 updates
train/run.sh                # everything: setup, data, language, refine, repair, gguf (DATA=data/v3, the default: language and gguf alone,
                            # at its stats.json's max_len, 8,192; DATA=data/v2 for the base with its two adapters, at 16,384)
STEP=refine train/run.sh    # one step
```

Needs Linux, an NVIDIA GPU and about 40 GB of disk (more for resumable adapter checkpoints). The original 24 GB estimate for 16K was calculated; the tested 16 GB fallback is described below.

### Optional lower-memory loss and adapter restart

The default remains the native answer-only loss. `LOSS_CHUNK_SIZE=128` (or `train/train.py --loss-chunk-size 128`)
projects at most 128 answer tokens at a time through the vocabulary head and recomputes each chunk during backward.
This reduces peak logits memory at the cost of recomputation; it does not reduce the transformer's activation memory.
Set it to `0` to keep the original path. The option supports Qwen3.5 text causal LM only. Trainer still supplies the
token count for gradient accumulation and DDP; no custom Trainer or loss scaling is introduced.
The labeled forward returns loss without logits and requires dictionary output, no cache and aligned `shift_labels`
when selecting positions. The supplied collator provides these labels; `--all-logits` also works. Calls without labels
use the original forward, including generation. Other loss options are rejected rather than silently ignored.

```bash
# Smoke first with the same memory settings that the full run will use.
MAX_LEN=8192 LOSS_CHUNK_SIZE=128 SMOKE=1 train/run.sh
MAX_LEN=8192 LOSS_CHUNK_SIZE=128 train/run.sh
# Keep resumable state for an adapter, every 100 updates; repeat the same command to resume.
MAX_LEN=8192 LOSS_CHUNK_SIZE=128 SAVE_ADAPTER_TRAINING_STATE=1 STEP=repair train/run.sh --eval-steps 100
# Equivalent direct training flag: --save-adapter-training-state
```

Resumable LoRA checkpoints in `runs/<set>/checkpoints/checkpoint-*` contain the **whole frozen base**, LoRA tensors,
optimizer, scheduler, RNG and Trainer state. They are much larger than the exported adapters; the latest two are kept
(the base run still keeps one). The flag must be enabled again when restarting, with the same local base, rank, data and
training settings. A SHA-256 of the local base config and weights, its resolved path, and the training settings are recorded
in `adapter-training-state.json`, atomically written only after Trainer finishes saving all ranks. Restart explicitly chooses
the newest complete checkpoint and rejects a different identity; it does not silently switch to an older incompatible run.
Missing or truncated saved files make a checkpoint incomplete, so a partial newer save falls back to the previous complete one.
Only completed saves are rotated. Interrupted directories may occupy extra disk and can be removed after a successful restart.
Checkpoints from before this marker existed cannot be resumed with this option; use a new output directory instead.
The marker detects interrupted writes and file-size changes, not arbitrary same-size corruption. The existing data-fingerprint check
still applies. Epoch and `final` directories remain adapter-only
exports for conversion; they are not resumable Trainer checkpoints. Without the option, adapters still restart from the beginning.

The completed VERA v2 run used an RTX 5080 16 GB, `MAX_LEN=8192`, `LOSS_CHUNK_SIZE=128`, torch 2.14.1+cu130,
transformers 5.20.2 and an isolated compatible FLA 0.6.0 wheel. The optional `FAST=1` setup mechanism remains available,
with wheels that match the installed torch/CUDA build.
The 16K native, fast-kernel and chunked attempts stopped making useful progress after startup on that card.
The 8K fallback excludes longer rows, including all home-screen widgets.
That run also set `PYTORCH_ALLOC_CONF=garbage_collection_threshold:0.78` externally. Allocator settings are host-specific:
`expandable_segments` failed with its allocator, and the scripts enable neither setting automatically.
The restarted repair run saved full checkpoints with all 300 LoRA tensors. The settings above were measured on
that configuration.
`BASE=`, `REFINE=` and `REPAIR=` choose an epoch. Without a trained base the adapters do not start, and the GGUF step refuses an adapter trained over another base.

The result is in `runs/out`: `base-q4_k_m.gguf` (~530 MB), `refine-lora.gguf` and `repair-lora.gguf` (~20 MB each, fp16). The llama.cpp converter is pinned to b10358.

### Step by step

On the GPU machine, from a fresh clone:

```bash
git clone -b data-v2 https://github.com/Stan1slavssKy/vera-tuning && cd vera-tuning
SMOKE=1 train/run.sh          # 1. memory, speed and every conversion, on the 16 longest examples; ends with "Done: runs/smoke-out"
STEP=setup train/run.sh       # 2. the environment, the base model, llama.cpp (the smoke run did most of it)
STEP=language train/run.sh    # 3. the base; prepares its data itself
```

4. **Choose the base's epoch.** `train/run.sh` by itself takes the last one. The previous model's lowest validation loss was at its second epoch and the third was
   worse, but the loss has misled before, so ask each what it answers. Each epoch as a file for llama.cpp:

   ```bash
   for n in 1 2 3; do
     PYTHONPATH=runs/llama.cpp/gguf-py .venv/bin/python runs/llama.cpp/convert_hf_to_gguf.py runs/language/epoch-$n --no-mtp --outtype f16 --outfile e$n-f16.gguf
     runs/llama.cpp/build/bin/llama-quantize e$n-f16.gguf language-epoch-$n-q4_k_m.gguf q4_k_m && rm e$n-f16.gguf
   done
   ```

   Serve one with `llama-server -m language-epoch-1-q4_k_m.gguf -c 32768 -np 2 --port 8091` (llama.cpp b10358; to build it add `-DLLAMA_BUILD_SERVER=ON
   -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF` to cmake) and, where the app's working copy and `capture/` are (section 10), run

   ```bash
   node eval/run.js --local http://127.0.0.1:8091 -o eval/results/language-epoch-1 --role language
   ```

   Only `--role language`: the base is trained on nothing else, so changes and repairs say nothing about it yet. Use the code tasks (`--task section,widget,catalogue-hole`) if
   time is short. On a computer's CPU a request took over a minute with the previous model; the server may run on the GPU machine, reached through `ssh -L 8091:localhost:8091`
   (not tried). Run nothing else beside it on a CPU: it starves.

5. **Train the adapters over that epoch, and put the files together:**

   ```bash
   BASE=runs/language/epoch-2 STEP=refine train/run.sh
   BASE=runs/language/epoch-2 STEP=repair train/run.sh
   BASE=runs/language/epoch-2 STEP=gguf train/run.sh     # runs/out: three files; REFINE= and REPAIR= for another epoch of an adapter
   ```

   The same `BASE` in all three: the last refuses an adapter of another base.

6. **Judge the whole:** `llama-server -m runs/out/base-q4_k_m.gguf --lora runs/out/refine-lora.gguf,runs/out/repair-lora.gguf --lora-init-without-apply -c 32768 -np 2 --port 8091`, then
   `node eval/run.js --local ... -o eval/results/NAME` and `node eval/scenarios.js --local ... -o eval/results/NAME` (section 8).

To skip the choice, `train/run.sh` alone does steps 2, 3, 5 with the last epoch.

### When something fails

| what is seen | what it means |
|---|---|
| `sees no GPU` or `does not compute in bf16` | the wrong PyTorch build or a GPU too old; nothing was trained |
| out of memory | `MAX_LEN=8192` (loses every widget), or a GPU with more memory; a smoke run shows it in minutes |
| `the loss before training is ...` above 2.5 | the model is not what it should be: remove flash-linear-attention and causal_conv1d from `.venv`, run again |
| `the validation loss did not fall: do not use this model` | the run is kept, but the model is no better than it began: check the data, then the learning rate |
| `has a checkpoint of other data` | the data changed since: move `runs/<set>` away and start again |
| `was trained over ..., not over ...` | the adapter belongs to another base: give the same `BASE`, or train the adapter again |
| interrupted | `STEP=language` goes on from its last checkpoint; an adapter resumes only with `SAVE_ADAPTER_TRAINING_STATE=1` and an existing full checkpoint |

Send the last 30 lines of `runs/<set>/train.log` and the command.

## 7. On the phone

The base is loaded once with both adapters beside it (`LocalModelRelease.adapters` in `LocalModel.ets`, filled in when a release has them), and each request says which is on:
`refine` when it asks for a change, `repair` when it quotes a failure, none otherwise (`adapterFor`). That rule and the one that sorts the dataset's examples agree on all
18,738 of them. `llama_chat.h` drops what it holds of the prompt when the adapter changes, so **the first repair after a section reads its whole prompt again** (a prompt of 7,000
tokens took 79 s on the phone with the previous model, where a repair without a switch took 12-14 s). That is the price of a separate adapter for repair; measure it on the phone. With an adapter on, reading and writing were up to about 25% slower on a computer (4 and 6 threads, adapters of random weights, a busy machine: single runs).

This is in the branch `cortex/local-signatures` of the app (working copy `vera-probe-rag`), built for the phone and tested on a computer with adapters of random weights; nothing has
run on the phone. The app's index (`rawfile/local-requests.json`) must match `data/v2/request-index.json`.

## 8. Judging the result (`eval/run.js`)

- `data/v2/eval/`: examples from test, with the list fixed in `keys.json` before any model was measured. The model has not seen their topics.
- An answer goes through the app's checks: form, whether the edits applied, compilation, a run, invented functions, false refusals.
- `data/v2/eval/stats.json` has the number of keys and a hash of what is in the set: compare scores only between the same hashes. `--reference` runs the teacher's answers: 456 of 456 measurable ones pass, so the checks do not lower a score.
- `eval/scenarios.js` plays the app's own loop (a change, its check, the repairs, the second attempt) over 174 frozen scenarios on held-out topics
  (`data/v2/eval/scenarios.jsonl`, `tools/make-scenarios.js`): 60 small changes, 7 chains of two, 12 figures to work out, 37 programs broken on purpose, 58 section changes. It looks at
  the screens, so it says whether what was asked was done. Its judge passes every reference program and refuses every unchanged one. `--reference`, `--unchanged` or
  `--local URL`. It needs no cloud, so it does not cover the plan or the first section's content.
- With adapters start `llama-server -m base-q4_k_m.gguf --lora refine-lora.gguf,repair-lora.gguf --lora-init-without-apply`: both scripts then switch as the phone does (`eval/local.js`).
- Choose the epoch by `eval`, not by the loss: the loss has misled before. For the previous model there is only a partial measurement: 109 of 474, on an earlier version of the set.
- `eval` has almost nothing for `program-repair`, `catalogue-hole`, `live-read`, `source-find` and whole screens: draw no conclusions there. The new small edits are not in it. It measures form, compilation and runs; whether the change asked for was made, it does not measure (`eval/run.js` says so). For chat and texts it checks little more than the form. Choosing an epoch by it and then calling it the final test would be wrong: that needs a separate set nobody has looked at.

## 9. What was checked

| checked without training | not checked |
|---|---|
| the data is prepared from a fresh clone | training on a GPU, its memory and its speed |
| the loss over the answer's positions alone is the loss over all of them; gradients reach every parameter, and with an adapter only the adapter | the optimizer's steps, resuming from a checkpoint |
| `train.py` from start to the saved weights with the training step itself left out, both ways | several GPUs at once |
| a saved base converts to a GGUF with the phone model's 320 tensors and the same size, and an adapter over it loads and runs (the base is the untrained one) | a trained base in GGUF |
| LoRA: 150 layers, starts identical to the base | adapters on the phone |
| dataset checks, no train → test leaks; exporting again gives the same data | comparison with the previous model |

## 10. Changing the dataset

Paths are relative to the repository. The app's working copy `../vera-probe-rag` sits next to it. `VERA_TYPESCRIPT_PATH` is needed (see the app's `CLAUDE.md`).
Keys are in `.env`; never print them. Paid requests only with permission.

1. **Collect teacher answers:** `tools/gen-prompts.js` (requests), then `agent-run.js -r --host-lookup capture/phone-files` in the app. Function lookup needs
   `llama-embedding`, built in `vera-probe-dynamic`, not in `vera-probe-rag`. One process is limited by one core: run several, each with its own
   embedding-cache folder.
2. **Rebuilding:** `train/prepare.py` makes the prepared examples again when the data, template, tokenizer or length changed, and training refuses to go on from a checkpoint of other data.
   **Extra examples:** `capture/mutations/extra.jsonl` is the concatenation of `m2`, `l01-fixes`, `t2`, `ns1`, `se1`.
3. **Raw export** (without `--app`) into `capture/v2-raw`: read by `templates.js`, `mutate.js`, `small-edits.js` and `behaviour.js`.
4. **Behaviour check:** `tools/behaviour.js`; verdicts in `review/behaviour/`, which the export reads.
5. **Export:** `tools/export.js -o OUT --app ../vera-probe-rag/tools/vera-harness --phone-files capture/phone-files --extra capture/mutations/extra.jsonl capture/<run> ...`
   (the list of runs is in `data/v2/stats.json`). Export into a separate folder, with `eval/` copied into it first. `--phone-files` looks the phone functions of
   each section up again with the app's search as it is now (its threshold, one line per function) and drops an example whose answer calls one no longer
   found; it needs `llama-embedding` like step 1. The system of each example is the app's form-only one (`localForm` in `LocalPrompt.ets`): the model it
   trains is released with `formOnly: true` in `local-model.json`.
6. **Update eval:** `tools/make-eval.py OUT --rerender` (the keys do not change; examples that disappeared are named).
7. **Check:** `tools/check-data.py OUT`; exporting again gives the same files.
8. **Move** into `data/v2` and compress with `gzip -9 -n -k` (only `.gz` is in git).
9. **Update the app's index:** `tools/build-request-index.js data/v2 --phone .../rawfile/local-requests.json`, then `local-signatures-check.js` and
   `local-passthrough-check.js`.
10. **Check with the reference:** `node eval/run.js --reference`.

Rules that are easy to break:

- a topic stays on its side (`splits.json`); no new example goes into `eval`, and its keys do not change;
- the RAG index is built from train only;
- do not change DeepSeek's path in the app;
- do not change `data/v1`: the previous model was trained on it;
- `eval/run.js` needs a copy of the app with `LocalPassthrough.ets` and stops with any other (before, it silently counted every program edit as a failure).

## 11. Next

1. A `SMOKE=1` run, then full training.
2. Measure on `eval`, compare with the previous model on the same examples.
3. Fill in the app's release with its adapters, measure the cost of switching on the phone.
4. Collect 500–1,000 errors of **the new** model on train topics and retrain only `repair`: today 52% of it is code broken on purpose and only 3% is a model's own errors.
5. If sections are weak, check the behaviour of new sections (about 11% inaccurate); if program edits are weak, check those (about 8%).

## 12. `data/v3`: language only, for apps

The next release on the phone writes apps and answers in chat; it neither changes nor mends a program there. So `data/v3` is one set,
`language`, for a base without adapters, trained at 8,192 tokens. Home-screen widgets are left out.

Requests are what the app sends since its PR #75 (app commit `46424b7`): phone functions one line each, a similarity of at least 0.64, 8 SDK
functions and 8 intents a search for the model on the phone, the form-only system (`formOnly: true`). No search for a figure the plan works out
by its own formula (one that reads no live figure); `tools/render-local.js` reads that off the run's plan, `capture/<run>/<label>/sketch.json`,
the way the app does (`workedByPlan`). A chat's searches (the discovery line and the tool results, JSON) are answered by the same search.

How it is made:

1. Export as in section 10, step 5, with the app's tools/vera-harness at that commit, `--repaired-first` and `--extra
   capture/mutations/extra-v3c.jsonl` (`extra.jsonl`, the language rows of `ns-phone-*.jsonl`, `ns3-*.jsonl`, `ns4-topics-*-phone.jsonl`, and
   every row of `ns4-topics-{train,validation,test}.jsonl`, whose mended sections the export makes first answers of), runs `b15`-`b18`; then `make-eval.py OUT --rerender`
   and `check-data.py OUT` (its one FAIL there, the catalogue's `whenFinished` holes, step 2 leaves out). A new chat query takes ~3 s alone:
   embed them first in batches (`llamaEmbedBatch`, 64 at a time) into the lookup's cache.
   `--repaired-first`: there is no repair set, so a section that passed only after a repair is a first answer too: the request without the
   failure, answered with the section the repair made (its SEARCH/REPLACE edits applied as the phone applies them, its `<cannot>` kept; a
   captured one must still be the section the run kept). It is in `repair` as before. An accepted partial decline reached by a repair
   becomes a first decline the same way.
2. `.venv/bin/python tools/v3-language.py OUT data/v3`. It leaves out widgets; a section answer of `tools/templates.js` that train has, from
   validation and test, and beyond 3 copies in train; sections whose phone call nobody asked for (`DECORATIVE`, read one by one); sections
   `tools/behaviour.js` found not to do their need (`review/behaviour-sections*.jsonl`); declines of `new-sections.js --decline` the
   judge did not accept (`review/auto-verdicts.tsv`, keys `ns|...`); in train, sections whose first phone call is one function beyond 60
   (`--per-function`, generated ones first, by hash); in train, more than 2 generated sections on one app (`--generated-per-app`; those that
   call the phone or decline kept first) and more than 2 copies of one template answer (`--copies`); examples over 8,192 tokens; the catalogue's
   `whenFinished` holes (three, with a system of their own, two wrong). It takes `**` and `*` out of chat answers (the phone shows them as
   asterisks). It puts in the answers `review/answer-fixes.jsonl` corrects for `language` (two sections), found by run, app, task, turn and
   needs: the request is written again for this set, so the exact v2 request `applyReviewedAnswers` matches is not there. `eval/language.jsonl` is the frozen one without all that; a chat it lost because its history was written again is found in test
   by what was said. Everything is counted in `data/v3/stats.json`.
3. `eval/phone.jsonl`, made by the same script: the sections of validation and test the phone's functions are found for, marked `call` (the
   answer calls one), `decline` (it says this phone cannot do a need) and `no-call` (as many as `call`, chosen by hash). `node eval/run.js
   --data data/v3 --role phone ...` holds them to the app's checks and counts, for each kind, the answers that call the phone, call the
   reference's functions and decline (`phone` in `summary.json`): whether the model calls when it should, what it should, and only then.
   A section of `new-sections.js` is checked joined to the program its request shows (`tools/with-section.js`, as it was asked), not in
   place of the screen's written section: that program already has one, which the new section may use. The reference passes 416 of the
   419 it can measure (`--reference --role phone`, `VERA_HARNESS` the app at `46424b7`).
4. `eval/language.jsonl` is the frozen one, but the signatures in its requests are found by the requests of train (`request-index.json`,
   built from train), so they move whenever train does: its answers and needs do not. It is final with the last build of train.

| | train | validation | test | eval |
|---|---|---|---|---|
| examples | 6,909 | 489 | 672 | 174 |
| topics | 379 | 34 | 42 | |
| sections (first answers and declines) | 5,093 | 281 | 409 | 36 |
| sections that call a phone function | 472 | 147 | 192 | 6 |
| declines | 45 | 12 | 13 | 1 |

Train is 22.7 M tokens (`train/prepare.py`: about 17% of them answers, the part trained on). Sections in train call 84 different phone functions; the calendar's `addEvent` (72), `vibrate` (64), `makeCall`
(44), the torch (34), the battery (30), a photo (28) and text messages (27 + 26) the most; maps, settings and the screen are 4 to 9 each.
`eval/phone.jsonl`: 339 `call`, 26 `decline`, 194 `no-call` (fewer than `call`: there are no more). `eval/language.jsonl` lost 4 sections the
judge found wrong (178 to 174). Every example renders the same through the phone's `QwenTemplate.ets` as through transformers over
`train/qwen3.5-chat-template.jinja` (byte for byte, all splits).

Sections over 8,192 tokens were 21% in v2's form; in this one, 63 examples of about 7,100 (left out; counted as `train/prepare.py` counts, the
tools a chat is given included). A chat now carries 31% of its tokens in
phone search results (median 2,141, p95 4,467).

Where the sections that call the phone come from:
- Runs `b15` and `b16` (400 requests of the ten phone topics, `prompts/batches/b15-phone.tsv`, `b16-phone-lively.tsv`, app at `46424b7`):
  42 sections at first, 33 calling the phone. Most of those apps call the phone from the composer's parts, which no model writes; of the
  305 sections written, 90 declined a need in part, 58 missed one, 50 passed only after a repair (now first answers too).
- `tools/new-sections.js --phone` (`capture/mutations/ns-phone-*.jsonl`): one need the phone itself does (buzz, torch, calendar, call,
  message, maps, settings, camera; not the clock's alarms, which this phone gives an app no way to set) for 500 apps of train and 150 of
  test, the functions looked up as for the model on the phone (8 + 8), only sections that call the phone kept: 289 and 77 (a mended one
  as its first answer too). 25.6 M + 8.0 M tokens in (90% cached), 0.8 M out, 8 minutes.
- The same with more to choose from (`capture/mutations/ns3-*.jsonl`, 2026-12-10): validation's 120 apps, two needs each (140 sections);
  `--topics` (one kind of thing the phone does given to each app in turn: maps, settings, camera, message, battery/network/location, screen,
  torch, sound; 400 apps of train after the first 500 by hash, 206 of test): 158 and 74. 65 M tokens in (90% cached), 1.6 M out, with the
  declines below.
- Declines (`new-sections.js --decline`): a pair of needs for each app, one it can do and one this phone gives an app no way to do (a clock
  alarm or timer, someone's messages or another app's data, the phone's time, other apps, money); 300 apps of train after the first 900, 120 of validation, 100
  of test. A section that does the first and declines the second beside it: 180; the judge (`refusal-check.js`, route `partial`) accepted 40
  (21 / 10 / 9). The ones it rejected mostly do not say why it cannot, put the limit on the phone in general, or leave a button for the
  declined need. Asked for the second need alone, the writer either found a way (a reminder) or wrote a section that only declines it;
  none is kept.
- New topics (2026-12-10): `tools/new-topics.js` proposed 250 kinds of app that no topic, family or batch has; 13 that nearly repeat an old
  topic on another side of the split (`golf-scorecard` in test, `golf` in train) were taken out; 237 are in `prompts/topics.tsv` (`b17-new`),
  each on its side by its name's hash (182 train, 25 validation, 30 test). `gen-prompts.js` wrote 474 short requests (`b17-new-topics.tsv`)
  and 237 lively ones (`b18-new-topics-lively.tsv`), run through the app on the host (`agent-run.js -r`, runs `b17`, `b18`). Most of those
  apps are the composer's parts alone: 77 sections, 125 screen texts, 4 whole screens. So `new-sections.js --runs b17,b18` wrote sections
  for their programs too (the section request the app sent there, else `program.vera`): two needs an app (405 / 37 / 54 first answers, and
  the mended ones made first answers by the export) and, for validation and test, one the phone does (31 / 40). 35 M tokens in, 0.9 M out.
- Repaired sections as first answers (`--repaired-first`).

Checked, at a cost (DeepSeek):
- Partial declines (a section served with some needs declined in its own words) are kept when `review/verdicts.tsv` accepts them, or else
  when `tools/refusal-check.js`'s judge does (`review/auto-verdicts.tsv`, route `partial`): of 154, 27 accepted, 125 rejected, 2 not
  answered. Most rejected ones say a thing cannot be done and still show a button or call that pretends to do it; a plainly named nearer
  thing (one buzz instead of an alarm, a calendar event instead of a notification) is accepted.
- `tools/behaviour.js --rows ... --task section` on the sections that call the phone or decline, those of `b15`/`b16` and the new ones
  (`review/behaviour-sections-v3.jsonl`, 524 sections, 0.7 M + ~2 M tokens): 60 do not do their need (wrong 53, not made 7), 11%, the same
  as the sample of 120. `v3-language.py` leaves them out (87 examples with their repaired twins; not partial declines, whose declined need
  is not done by design).
- The same on every section of validation and test no one had judged (`review/behaviour-sections-v3b.jsonl`, 650): 87 do not do their need
  (wrong 73, not made 14), left out with the rest.

Known gaps:
- Sections of train that call no phone function were not judged (about 11% of them do not quite do their need, by the sample); those of
  validation and test were.
- Generated sections join a program that already has its written section (same `c_` names): the phone never sends that; the model
  only sees more context than it will get.
- Maps, settings and the screen are still few (the writer often does them on the screen alone, or Jev does not read them as done).
- 26 declines in `eval/phone`, not 30 or more.
- 53 sections (once each) were let go because the search no longer finds what they call (`RENDER_LOCAL_MISSING=FILE` writes them out):
  about half call what nobody asked for (a buzz on a random pick, the calendar for a worked-out date); most of the rest call a sibling of
  what is found (`ViewRoutes` and `StartNavigate`, `addEvent` and `addEvents`). A real miss of the search: "send a notification" does not
  find `notificationManager.publish`.

## 13. `data/v4` and the one-shot evaluation

`data/v4` is `data/v3`'s language set with 61 training rows taken out and 4 put in: 6,852 rows against 6,909, 383 families against 379.
Validation (489), test (672) and both frozen eval sets (`eval/language.jsonl.gz` 174, `eval/phone.jsonl.gz` 559) are v3's bytes, unchanged,
and so is `request-index.json`. It is trained as every weight of `Qwen2.5-Coder-1.5B-Instruct` (revision `2e1fd39`) at 8,192 tokens, with no
adapter: a bigger base, and one that has never seen this format, against the same held-out requests.

```bash
SMOKE=1 DATA=data/v4 train/run.sh            # FIRST: the chain on the 16 longest examples, minutes
DATA=data/v4 train/run.sh                    # runs/v4/full/wd-0.01
WEIGHT_DECAY=0 DATA=data/v4 train/run.sh     # the control, beside it: runs/v4/full/wd-0.0
```

`WEIGHT_DECAY` goes to AdamW and nowhere else; transformers leaves biases and every normalisation weight out of it. Each value is its own run
directory, so a control does not overwrite the run it is compared with; the prepared examples are shared (`runs/v4/full`), because they do not
depend on the decay. `LOSS_CHUNK_SIZE=128` is on by default here (section 5's bounded projection). `--lora`, `--template`, `--prep`, `--out`,
`--max-len` and `--weight-decay` are refused on the command line: the set is a full fine-tune, and the run directory has to name the decay.

The chat template is `train/qwen2.5-chat-template.jinja`, which is **the same bytes** as the app's
`tools/vera-harness/fixtures/qwen2.5-chat-template.jinja`, exactly as `train/qwen3.5-chat-template.jinja` is. That is the invariant to keep:
the app's `qwen-template-check.js` holds its copy to `QwenTemplate.ets`, the phone's own renderer, so a copy here that merely behaves the same
is not enough. (The two did drift once, by a rewrite that rendered identically on all 8,746 rows -- which is how little a drift shows.)

### How it is built

`tools/v4-language.py` reads `data/v3` **out of git** (`BASE`, commit `c10f853`), never the working tree, and writes the whole of `data/v4` in a
temporary directory before it replaces anything. `--check` rebuilds and compares byte for byte; `data/v4/manifest.json` carries the input and
output hashes, the builder's own hash, the policy, and one record per row it touched. It needs, as arguments or at their defaults: a clone of
the app at commit `46424b7` (`--harness`), node, the Qwen2.5 model directory for its tokenizer (`--model`), TypeScript (`--typescript`) and a
python with transformers (`--tokenizer-python`). It refuses to run if any of them is missing, and `tools/v4-synthetic.js` refuses an app clone
that is not at that commit or has a changed `entry/src/main/ets`, so what a rebuild renders is the same text every time.

What came out, all of it in `stats.json` and the manifest:

| taken out | rows | why |
|---|---|---|
| `complete_view_in_context` | 5 | the whole `<view>` the answer writes is already in the program the request shows |
| `requested_feature_already_in_context` | 5 | the need is already done by the base plan (read one by one, each with its reason in the builder) |
| `unreviewed_refusal_in_repaired_first` | 6 | a first answer that refuses, with no accepted refusal verdict behind it |
| `reconstructed_no_call_on_same_program` | 32 | more than one reconstructed section that calls nothing, on the same program |
| `duplicate_template_in_family` | 1 | the same template answer twice in one family |
| `common_reconstructed_first_call` | 12 | a reconstructed section whose first phone call is one of the most common (cap 54) |
| `duplicate_cannot` (changed, not dropped) | 3 | a `<cannot>` tag repeated for one need; the last is kept |

Nothing rare is thinned: a phone function with fewer than 10 rows behind it keeps all of them, a reviewed answer fix is never touched, and the
builder checks all of that again after the fact (`validate_overlay`). 77 different functions are called by train's first sections, before and
after; the most common first call is the calendar's `addEvent`, now 54.

The four new rows (`tools/v4-synthetic.js`) are hand-written -- a base section, a request, and the answer -- for four things the set is thin on:
`letterpress-lockup` (string input, snapshot and reset), `cyanotype-strip` (a number and a toggle read by a derived view), `stained-glass-cutlist`
(an array of records and removal by index), `shadow-puppet-cues` (a bounded state machine with controls that disable at the ends). No teacher
approved them, and that is said in `stats.json` (`teacher_approval: false`). What stands for approval instead: the request is built by the app's
own code (`writeSection`, `localRequest`, `LocalSignatures`) and must be the phone's byte for byte, the answer must pass at the first attempt
with no repair, and 9 fixtures must pass on the composed screen **and** fail on the same screen without the section -- a fixture that passes
either way proves nothing. Three more check that a control which should be disabled cannot be tapped. None of the four calls the phone or refuses
a need.

#### The second hole

The app declares exactly two holes a model may fill: `rowMatches`, which decides whether a row matches what was typed, and `whenFinished`, what a
countdown does when it reaches zero (`VeraTemplates.ets`). Every `catalogue-hole` row of v2 and v3 is `rowMatches`. `whenFinished` had three
examples and v3 dropped them with its reason written down -- "two of them wrong (return 0 for an alarm, a check of whether notifications are on
instead of one): too few and too bad to teach that system". That was the right call then and the wrong state to leave: `whenFinished` is the hole
that calls the phone, its own default is `return 0;`, and a screen that fills it with nothing counts down and then quietly does not do the thing it
was asked for. Nothing in the data or in a check said so.

The rows are written by `tools/v4-holes.js` and committed to `review/whenfinished-holes.jsonl`. The teacher proposes countdown apps; the app's own
search finds the phone's functions for each; the app's own writer (`fillHoles`) asks for the body, with the system prompt the hole's kind decides --
`whenFinished` is the one that allows `sdk.call`, which is why `catalogue-hole` now has two system prompts and `VARIED_SYSTEM` in
`tools/check-data.py` bounds it at two rather than exempting it. A body is kept only when four things hold: it compiles into the composed screen, it
calls a function the search actually offered, the behaviour fixture driving the screen to zero sees that call with its parameters, and Jev, asked
the app's own question at the app's own threshold, reads the screen as doing what the person asked. The last is what the other three cannot do:
firing *a* call is not doing the right thing, and the teacher's own failures bear that out -- a dialer opened with an empty number, a tone chained
behind a loading call that has not answered yet. Both were refused.

`tools/v4-language.py` does not trust the file. At every build it runs `tools/v4-holes.js --verify`, which composes each screen again, drives it to
zero, requires the same program bytes, requires the same request the app would build, and requires the fixture to fail when the body is replaced by
the hole's own default. It needs no teacher, no network and not the 7 GB capture, so anyone can rebuild the set. What each row proved is in
`manifest.json` under `holes`.

One thing is chosen rather than taken: which side of the splits a new app falls on. A family belongs to a split by the hash of its name, and four
names in five fall on the held-out side, where a new train row cannot go without moving a frozen artifact. So the generator picks the name --
`tea-steeping`, or `cake-cooling-timer` when the plain name does not land in train. These apps are new and in no split, and what the rule is for,
that no family straddles the splits and none is moved after the fact, is untouched by it.

#### The first hole, which was narrow rather than untaught

`rowMatches` had the opposite problem. 43 rows, and **eight bodies between them**, saying three things: show everything
while the box is empty, then look for the typed text in the row's name, or in its description, or compare the name to it
exactly. The first reading of that was that the rows re-invent the host's default. They do not: `strings.contains` is
`indexOf`, so the hole's default body is case-sensitive and loses "Coffee" for "cof", and six of the eight fold the case
before comparing. The rows add that much. What they do not add is anything else.

The reason the eight go so far is worth stating, because it bounds the fix. The hole's prompt allows only the operators,
`string.length()`, `strings.contains` and `strings.toLowerCase`, and the function is given one row's name and its
description and nothing more. There is no splitting a typed phrase into words and no matching from the start of a name.
So the answer space is small, and the eight bodies were most of it.

`tools/v4-rows.js` asks for the rest, along an axis of what the person wants the box to do -- which of the two texts is
searched, whether case is ignored, how much must be typed before anything is hidden, and the aliases a particular request
names, which is the one rule here that is about this request and no other ("typing *big* should bring up the ones
described as large"). The teacher proposes the screen with its items and the things a person would really type, and the
verification is the screen itself: the text goes into the real filter box, and the names that should survive it are read
off the real screen.

Two checks matter more than the rest. The **control** puts the hole's own default body into the same screen and requires
it to fail at least one of the same cases; without it a row can pass by doing what the host does anyway, which is what
eight bodies over 43 rows looks like. It runs *first*, before a body is paid for, so a screen the default already answers
costs nothing. The other was added after reading the run: two bodies passed their cases while saying
`if (query.length() === 2 ...)` and then returning, word for word, what the line below returns anyway -- a branch that
changes nothing, passing because no case typed a third letter. The fixture proves the cases, not the rule, so a branch
that fires at exactly N characters is now refused on sight. `< N` and `=== 0` are left alone; they mean something.

Of 202 screens asked for, 88 bodies filtered correctly and 44 were answered by the default before any body was bought.
**17 rows survive**, because at most six rows of the whole set may carry one body and the rows `data/v3` brought count
towards that: 16 of the 88 were the same generic case-folded body the set already has nine of. That is the point of the
cap -- the set gains behaviours, not copies. Eight distinct bodies before, eighteen now, and the new ones include
description-only matching, a two- and a three-letter gate, and request-named aliases and codes.

#### The text of a screen's blocks

`catalogue-content` is the call that fills the free text of whatever blocks the composer chose: the screen's title, the
labels on its controls, the records in its tables. Every one of v3's 550 rows carried the same two checks, `json read` and
`lists in shape` -- whether the answer parsed and whether its lists had the right number of columns. The first row of the
set shows what that leaves out: asked for the Beaufort scale, 0 to 12, it gives eight rows and stops at "Near gale", and
was kept as a right answer with nothing said. The field allows three to eight rows, so the answer obeyed the template and
the screen is still incomplete.

Two things were wrong with the set besides. Of the 85 text fields the app asks a model for, **23 were filled by no row at
all** -- every label of `actions`, `metrics`, `list_summary`, `settle_up`, `quick_log`, `filter_box`, `note` and the rest --
and 24 more by ten rows or fewer. And **95% of the rows asked for one block**, although `fillSectionsContent` fills a whole
screen in one call, so the shape the phone actually sends was nearly untaught. Both are now in the coverage report, the
first as a gate: a field the app asks for and no row fills is this task's version of an uncovered hole. Three fields are
named as exceptions with their reason -- `target`, `args` and `every` belong to the live section, whose call the host
writes from the source it found (`fillLive`), never a model.

`tools/v4-content.js` adds 948 rows, aimed block by block, rarest field first, then at pairs and triples. It asks through
the app's own call, so the request is the phone's. A row is kept when the app's own reader takes every field, no list falls
back to the template's rows or comes up short, **no field was cut to fit**, and the composed screen carries the written
title. The length check is the one the app's own note cannot make: the note calls a field `filled` whether or not what was
written survived `cutAtWord`, and a row whose answer overshot and was trimmed would teach overshooting. It refuses 38 of
1,050. A list filled to the template's maximum is recorded as `capped` rather than refused: the Beaufort case is the
template's limit, not a wrong answer, and 157 rows carry the mark.

What is still missing, and is written down rather than papered over: **nothing checks that the text answers the request.**
Jev was tried for it and taken out. Shown the composed program it refused answers that were right -- three labels reading
"Covers Booked", "Tables Open", "No-shows" for a request naming covers booked, tables open and no-shows -- because the
labels sit buried in generated code there. Shown the text instead it reads well at the edges, 0.93 and 0.04, but near the
middle it does not answer the same screen twice the same way: 0.48 on one it had refused and 0.48 on one it had kept. A
check that cannot be run again and agree with itself is not a check, and gating on it would pull the set toward text that
repeats the request word for word, which is a worse screen. It judges an action well, which is why the countdown hole does
gate on it; a screen's words are a different question.

The 550 rows the baseline brought are now held to the same checks, which is where the Beaufort row ends up. They carry no
record of which blocks they were written for, and the key alone does not say -- `items` belongs to `checklist`,
`master_list` and `due_items` alike -- so `tools/v4-content.js --audit` proves it: every set of blocks whose keys could
account for the answer is tried, and the one kept is the set whose request the app rebuilds exactly as the row stores it.
542 of 550 resolve that way, and never ambiguously. The remaining 8 are screens whose second block put nothing in the
answer, which leaves nothing to try; they are reported and left as they stand rather than guessed at. The build runs the
audit over the baseline's own rows and acts on the verdict: **two rows are dropped**, their field cut to fit
(`seed-start-107`, `shelf-life-001`), and **84 rows gain the `capped` mark**, Beaufort among them. The counts are in
`stats.json` under `content`, and every verdict is a fact about the row, so the build reaches the same one each time.

550 rows became 1,496, their key sets 26 became 102, and screens of more than one block 27 became 537.

#### What the report now asks of the app, and what it deliberately does not

The uncovered-hole gate works because the app declares its holes by name, so the data can be held to a list it did not
write. Two more such lists were added to `tools/v4-coverage.py` for the same reason.

The **catalogue**: the 66 `std/ui` components and 24 `std/gfx` functions the app declares. Five of them -- `AppTheme`,
`Column`, `Header`, `Screen`, `Tabs` -- are emitted by the composer itself, which puts the frame around whatever a model
wrote, so a count of zero there says nothing; the report reads that list out of `VeraSectionCompose.ets` rather than
carrying it, because the frame has changed before (`Screen` joined it for the master/detail panes). What is left at zero
after that is real. Read for the first time it was `BackHandler`, `Layers`, `World` and ten of the gfx functions, with
`std/gfx` written by 14 train rows out of 7,963; that reading is what the section below acted on. The report now leaves
`BackHandler` and nine gfx functions at zero, and names `World` as out of scope.

The gate is narrow on purpose: it fails on a component a held-out split writes and no train row does -- a measurement
asking for what was never taught -- and nothing else. The thin ones are reported only. Padding them would mean inventing
screens for `Skeleton` and `Snackbar`, and the set is already 62% generated sections; growing that share to raise a count
would buy a number, not an ability, with no evidence that a real request reaches for them.

The **answer forms**: `localForm` in `LocalPrompt.ets` switches on three openings -- one section, the whole app across its
screens, a widget for a program that exists -- and the data holds 5,065 rows of the first and **none of the other two**.
That is reported and not gated, because it is a decision and not an accident: the whole-app form is the multi-screen
contract (`APP_CONTRACT`, with its `c_view_<id>` per screen, one `BackHandler` on every secondary screen and drafts
discarded on Back), and teaching it is a generator of its own, not rows to be topped up. The 29 `whole-screen` rows in
hand are the older single-screen form: none of them carries a `c_view_` function, a `ui.Screen` or a `ui.BackHandler`.
Having it in the report means the next person reads it off a table instead of finding it by grep.

#### The parts of the language the set had barely written

The catalogue reading above is a list of things the model has been *told* about and never *shown*. Two of its lines are
worse than thin. `std/gfx` -- the whole of what a `ui.Surface` draws -- was written by 13 train rows of 7,963, with
twelve of its 24 functions in none of them; and a dozen components sat under twenty rows, `Skeleton` on two, `Camera` on
three, `Scroll` on four.

gfx is the worse of the two because of what the phone shows the model. A section that draws is asked for with the
signature of `ui.Surface` and nothing else: the cloud teacher is given the whole language, but the stored prompt is the
on-device form, and no gfx function is in the request index, so the model has to produce `gfx.sector` from its weights
with those thirteen rows as its whole evidence for how.

`tools/v4-parts.js` adds 37 rows, written the way the phone writes one: the teacher proposes a screen and the program it
joins, the app's own `writeSection` asks for the section with the app's own prompt and the on-device form, and the answer
is kept only where the finished screen does what was asked. **The request is a person's own words and never names a
component or a function** -- "a dial where the needle moves to the number I type", "a long list I can scroll through
without the rest of the screen moving". Finding the part is the model's job; a request that did the finding would teach
nothing. An answer that declines part of the request is refused rather than kept with the decline in it: what a decline
is worth is judged where declines are judged, and a part that was not written is not a row about writing it.

What a kept row has passed, all of it re-run offline at every build (`--verify`, no teacher and no network):

- the base runs -- the program the section joins is one of the catalogue's own blocks, composed as the phone composes
  it and filled with the teacher's words, and it survives the app's own smoke run. Asked for a base without the
  catalogue in front of it the teacher wrote `ui.Section` with one argument of four, every time;
- it was written at the first attempt, by `writeSection`'s own loop: no repair, nothing missed;
- the section joined as text and the section joined by the composer give the same behaviour, so the row teaches the
  text join its stored prompt shows;
- the teacher's fixtures, written with the finished screen in front of it, pass on the joined program -- and **every one
  of them fails on the base alone**, so a fixture cannot pass by testing what was already there. That control runs
  first, before the rest is paid for, and it refuses 27 of the 200 asks;
- for a section that draws, the surface is played for 120 frames by the phone's own painter (`paintGfx`): a drawing
  that paints nothing or traps is refused, and under a frame handler the picture at frame 0 and at frame 120 have to
  differ. This is the check that matters, because the behaviour scorer skips a surface's contents when it reads a
  screen -- a `ui.Surface` that draws an empty canvas passes everything else.

37 rows of 200 asked. The rest went: 48 not written at the first attempt, 81 whose fixtures failed on the finished
screen, 27 refused by the control above, 5 proposals the teacher made badly, one drawing that painted no surface, one
answer that declined. Eight of the kept rows draw. `std/gfx` goes from 13 train rows to 21 and from twelve functions
unwritten to nine -- `drift`, `linear` and `polyline` are now shown, and what is left at zero is the effects
(`blend`, `blur`, `glow`, `group`, `inside`, `moving`, `radial`, `repeat`, `shadow`). `ui.Surface` goes from 10 rows to
18, `Skeleton` from 2 to 4, `Timeline` from 8 to 10, `Scroll` from 4 to 5, `Spacer` from 8 to 9, and `Layers` from none
to one. The set is 7,963 rows to 8,000.

What these rows do not do, written down rather than left to be discovered: the program the section joins is a
catalogue block and not a real screen, so they add to the generated share the provenance table reports. A request aimed
at a drawing that the model answered with ordinary components instead is kept, and the row records which parts it used,
because what the model wrote is what the screen does -- it is not evidence about drawing. The effects at zero were not
reached for: they are the shapes a request has to want on purpose. And no first-shot measurement of the trained model
stands behind any of this; what is proved is that the rows are right, not that they teach.

### Lengths

`train/context-audit.py` counts the real thing: the examples rendered by the template, in the model's own tokenizer, with the per-task budget
`eval/run.js` asks for.

```bash
.venv/bin/python train/context-audit.py --model DIR --data data/v4        # or --public-tokenizer, which fetches the pinned tokenizer.json only
```

Nothing is over 8,192: the longest prompt in train is 7,648 tokens and the longest prompt and answer together 7,998, so `MAX_LEN=8192` leaves no
example out (`train/prepare.py` would silently drop it). The frozen sets are a different matter: at a context of 8,192, 545 of the 733 cases
(37 of `eval/language`, 508 of `eval/phone`) have their generation budget cut short by the prompt in front of it, and at 16,384 none do. So
evaluate at `--ctx 16384` unless the point is to measure the clamp.

### The one-shot evaluation (`eval/one-shot.js`)

`eval/run.js` measures a model the way the phone uses it: it retries and it repairs. `eval/one-shot.js` measures the other thing -- what comes
out at the first attempt -- and is strict about it: one POST per case, no retry on a malformed, timed-out or truncated answer, `cache_prompt`
off, and the run fails if the count of attempts is not the count of cases.

```bash
node eval/one-shot.js --list
node eval/one-shot.js --case phone:44 --local http://127.0.0.1:8091 --tokenizer DIR -o eval/results/NAME
node eval/one-shot.js --suite all --local http://127.0.0.1:8091 --tokenizer DIR --ctx 16384 -o eval/results/NAME
```

A case is `set:N`, the Nth row of that frozen file. Before anything is asked, every prompt is counted with the model's own tokenizer (through
`context-audit.py`), and a prompt that leaves no room in `--ctx` stops the whole suite before the first request. `manifest.json` in the output
directory then says exactly what was asked -- the hash of each prompt, its token count, the budget asked for and the budget after the clamp, the
tokenizer's hash, the fixture file's hash -- so two runs can be told apart, and `answers.jsonl` keeps the raw reply beside both verdicts.

Each answer gets a `status`: `pass` (structure and behaviour), `structure-only` (nothing more is covered), `model-failure`, `not-covered`,
`output-truncation`, `context-truncation`, `transport-error`, `harness-error`. Only the last two make the command exit non-zero: a model that
answers badly is a result, a harness that cannot measure is not.

`behavior` is `eval/one-shot-behavior.js`: it compiles the composed screen, runs `init`, then walks the fixture's steps -- tap this button, type
that into this field, deliver a tick to this countdown, resolve the phone call that was queued with this result -- and at the end requires certain
text to be on the screen and certain text not to be. The clock is fixed (12 May 2026, 09:30 UTC, every `std/time` function answered from it), nothing reaches the network, and
a phone call is not made but recorded: its target, its mode and its parameters are compared with the fixture, in order. Five cases are covered
(`eval/one-shot-fixtures.json`: `phone:44`, `382`, `431`, `514`, `556`), each pinned to its request by hash, and each is required to pass on the
dataset's own answer before the model is asked -- a fixture that the reference fails is a broken fixture. A fixture whose hash no longer matches
is dropped rather than failing the run, and counted in `summary.total.staleFixtures`.

What it cannot do offline: a section that the app composes into a screen (anything whose `metadata.source` is not `new-section` -- 169 of the 733
frozen cases) needs that screen, which lives in a `capture/` run. Without `--capture` pointing at it, those come out `not-covered`. The other 426
phone cases join the program their own request shows and need nothing.

A countdown's end is reached by delivering a tick, not by moving the clock: the timer fragment's `whenFinished` hole runs from `onTick`, which
accumulates the milliseconds each tick carries into state (`VeraTemplates.ets`), so the fixed clock was never what stood in the way. A step of
`{"select": {"kind": "ticker"}, "value": 5000}` hands the handler five seconds at once and crosses a five-second limit. A ticker carries no
`enabled` flag, so its running flag is what decides: a stopped countdown is refused as a control rather than ticked, since its handler returns the
state untouched and the fixture would quietly assert nothing. The value must be whole milliseconds above zero and at least the ticker's own
interval, which is what catches a fixture written in seconds.

`node --test eval/` runs the seven tests of the runner itself: that one case makes exactly one POST without the held-out answer in it, that the
suite does not retry a malformed, timed-out or truncated reply, that both preflights stop the run before any request, that `phone:44` passes
the fixture on the reference answer and fails it when the buzz lasts 121 ms instead of 120, and that a fixture drives a countdown to its end --
passing on a body that calls the phone there, failing on the hole's own default `return 0;`, which leaves the same text on the screen. The first
six need `VERA_HARNESS`, `VERA_TOKENIZER` and a python with `tokenizers` and `jinja2`; the countdown test needs only the harness and
`VERA_TYPESCRIPT_PATH`. Without them they skip, and say what to set.

### Not measured yet

- What the model answers after this training: no run on the target GPU, so neither the memory a full 8K fine-tune needs nor any first-attempt
  gain is known. The 61 rows out and 4 in are a judgement about the data, not a measured improvement.
- `UNTUNED_LOSS` in `train/train.py` (10.0) is a sanity bound, not a calibration: Qwen2.5-Coder has never seen this format, so `WRONG_LOSS`
  (2.5, calibrated on Qwen3.5) would refuse the first run outright. Bring it down to about twice what the smoke run prints.
- The behavioural fixtures cover 5 of 733 cases, all of them phone sections.

## Terms

| word | meaning |
|---|---|
| section | the part of a screen that the model writes |
| distillation | a small model learns from a large one's checked answers |
| epoch | one pass over all the examples |
| loss | a measure of the model's error on the answer's tokens; lower is better |
| LoRA, adapter | a small add-on; the base does not change |
| GGUF, Q4_K_M | the model file format for the phone, compressed to 4 bits |
| recurrent layer | carries a short state instead of looking at the whole text |
