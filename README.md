<p align="center">
  <img src="docs/assets/readme_banner.svg" width="100%" alt="point-cloud-harness: let a vision-language model work on a 3D scan the way you would in a 3D viewer">
</p>

<p align="center">
  <a href="#quickstart"><img alt="Quickstart: no key, no download" src="https://img.shields.io/badge/Quickstart-no_key,_no_download-2E7D32?style=flat"></a>
  <a href="#connecting-a-model-api-keys"><img alt="Models: any OpenAI-compatible endpoint" src="https://img.shields.io/badge/models-any_OpenAI--compatible-257de0?style=flat"></a>
  <a href="#benchmarking"><img alt="Benchmarks: 10 on ScanNet" src="https://img.shields.io/badge/benchmarks-10_on_ScanNet-6a4ce2?style=flat"></a>
  <a href="docs/INSTALL.md"><img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white"></a>
  <a href="docs/INSTALL.md"><img alt="Platform: Linux and Windows" src="https://img.shields.io/badge/platform-Linux_%7C_Windows-555555?style=flat"></a>
  <a href="LICENSE"><img alt="Licence: Apache 2.0" src="https://img.shields.io/badge/licence-Apache_2.0-b31b1b?style=flat"></a>
  <a href="#citation"><img alt="Cite: BibTeX" src="https://img.shields.io/badge/cite-BibTeX-008a17?style=flat"></a>
</p>

<p align="center">
  <b><a href="#quickstart">Quickstart</a></b> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#gallery">Gallery</a> ·
  <a href="#connecting-a-model-api-keys">Connect a model</a> ·
  <a href="#single-sample-runs">Use it</a> ·
  <a href="#benchmarking">Benchmarking</a> ·
  <a href="#results">Results</a> ·
  <a href="#sister-project">Sister project</a> ·
  <a href="#documentation">Documentation</a>
</p>

Give a vision-language model (VLM) a 3D scan and a question. It looks at images of the scan, moves the camera, picks
points, inspects candidate objects and measures, then answers **with the exact points it means**. You can follow every
step in an Open3D window or in the terminal, and replay it later.

![Episode replay GIF, rendered offline from a recorded run (not the GUI): the scene with the agent's camera path, the image the model saw, its step-by-step log, its requests and the current tool call](docs/assets/episode_scanrefer.gif)

*A real ScanRefer episode ([replay it yourself](samples/scanrefer_black_chair)): find "the black chair with three chairs to its left". This is an **episode replay GIF**, drawn
offline from a run's log. The GUI looks different ([docs/GUI.md](docs/GUI.md)).*

> 👁️ **It only sees images.** The model never reads raw points. It works from renders, as you would in a viewer.
>
> 🎯 **It answers in points.** "Which chair?" gets a set of point ids you can check, not just a sentence.
>
> 🔁 **Everything can be replayed.** Each run logs its actions and the images the model saw. Playback calls no model.

### 🧭 Where to start

| I want to... | do this |
|---|---|
| see it run, with no API key and no download | `pch run --scene synthetic:boxes3 --llm mock:...` ([Quickstart](#quickstart), step 1) |
| look through a finished episode | `pch replay samples/synthetic_boxes/run --html out.html`, or the [gallery](#gallery) |
| try my own model on a scene | [connect it](#connecting-a-model-api-keys), then `pch run --scene S --llm ROUTE:MODEL --task "..."` |
| watch, interrupt or hint the agent in 3D | `pch gui --scene S --llm ROUTE:MODEL` ([docs/GUI.md](docs/GUI.md)) |
| play the model's role myself | `pch manual --scene synthetic:table_chairs` ([action reference](docs/PROTOCOL.md)) |
| benchmark a model | [Benchmarking](#benchmarking): ten ScanNet benchmarks, public metrics |
| use these tools from Claude Code, Codex or another coding agent | [point-cloud-skill](https://github.com/liuQuan98/point-cloud-skill), the [sister project](#sister-project) |

### 📢 News

- **2026-12** Sister project: [point-cloud-skill](https://github.com/liuQuan98/point-cloud-skill) brings these tools to
  your own coding agent, with no API key
- **2026-12** GPT-6.3 Astra compared with GPT-6 Astra on the same 993 items: [docs/MODEL_COMPARISON.md](docs/MODEL_COMPARISON.md)
- **2026-12** Episode replay GIFs, one per benchmark: [docs/VISUALIZATIONS.md](docs/VISUALIZATIONS.md)
- **2026-11** GPT-6 Astra results on ten benchmarks, with every prediction: [results/release_v1/](results/release_v1/README.md)

<a id="how-it-works"></a>

## ⚙️ How it works

<p align="center">
  <img src="docs/assets/readme_loop.svg" width="100%" alt="The loop: the model sees images, acts through small JSON actions, the harness checks and runs them and sends back new images and results, until the model answers with the exact points it means. Below: five of the seven actions of a real ScanRefer episode.">
</p>

<a id="what-it-is"></a>

- **The point cloud is an environment.** The model sees the scene only through renders (RGB images, optionally with
  numbered candidate marks, tints, a scale bar and crosshairs). It acts through `pch/1` actions: one JSON object per
  action, checked against a schema before anything runs. Invalid actions are reported back, never silently repaired.
- **Answers are grounded in points.** Picks, candidates and selections become handles (`prev:1`, `ps:2/c:3`,
  `sel:1`, `obj:2`) that persist across steps. The final answer names the handles it relies on, so a "which object"
  answer is a set of point ids, not just text.
- **One engine, two front ends.** The `pch` command line and the Open3D GUI drive the same engine. In the GUI you
  watch the agent's camera move, see each image it saw, approve or deny edits, pause or cancel, and Ctrl+click a
  point to give a hint.
- **Everything is logged.** Each run writes its events, the images the model saw and the final answer to a run
  directory. `pch replay` and `pch gui --replay` play it back without calling any model.
- **Any OpenAI-compatible model.** Presets for OpenAI, Azure OpenAI, OpenRouter, Gemini, Anthropic, vLLM, Ollama,
  LM Studio, or any other compatible endpoint. Budgets are checked before every request.
- **Benchmarks from the original downloads.** An optional evaluator (`pcharness/eval/`) runs ten ScanNet benchmarks
  and grades them with each benchmark's public metric. The core never imports it, and deleting it leaves the CLI
  and the GUI working.

**Building on previous work.** It builds on zero-shot 3D grounding agents, active-perception and view-planning work, and MCP
point-cloud viewers. [docs/PRIOR_WORK.md](docs/PRIOR_WORK.md) introduces them, says what this project does
differently, and compares them in a table.

<a id="gallery"></a>

## 🎞️ Gallery

Three more recorded episodes, as replay GIFs. All ten, one per benchmark, with the question, the answer and the verdict:
**[docs/VISUALIZATIONS.md](docs/VISUALIZATIONS.md)**.

<table>
  <tr>
    <td width="33%" align="center"><a href="docs/VISUALIZATIONS.md#multi3drefer"><img src="docs/assets/episode_multi3drefer.gif" alt="Multi3DRefer episode replay GIF: two small red chairs next to the blue couch"></a></td>
    <td width="33%" align="center"><a href="docs/VISUALIZATIONS.md#sqa3d"><img src="docs/assets/episode_sqa3d.gif" alt="SQA3D episode replay GIF: counting the chairs in front of the observer"></a></td>
    <td width="33%" align="center"><a href="docs/VISUALIZATIONS.md#absspatialqa"><img src="docs/assets/episode_absspatialqa.gif" alt="AbsSpatialQA episode replay GIF: the centre coordinate of a bookshelf"></a></td>
  </tr>
  <tr>
    <td align="center"><b>Point at several objects</b><br>Multi3DRefer</td>
    <td align="center"><b>Answer from where you stand</b><br>SQA3D</td>
    <td align="center"><b>Measure a position</b><br>AbsSpatialQA</td>
  </tr>
</table>

<a id="quickstart"></a>

## 🚀 Quickstart

Install (details, Windows and the optional extras: [docs/INSTALL.md](docs/INSTALL.md)):

```bash
git clone https://github.com/liuQuan98/point-cloud-harness.git point-cloud-harness && cd point-cloud-harness
conda create -n pcharness python=3.11 -y && conda activate pcharness
pip install -r requirements.txt
pip install -e . --no-deps          # optional: adds the `pch` command; otherwise use `python -m pcharness.cli`
```

**1. A run with no API key and no download.** A scripted mock model works on a built-in scene of three boxes:

```bash
pch run --scene synthetic:boxes3 --llm mock:samples/synthetic_boxes/mock.txt \
    --task "Which box is the tallest? Ground it in your answer."
```

It prints one line per step and ends with `FINISHED outcome=answer`. The run directory
(`outputs/runs/<run_id>/`) holds the log, every image the model saw and a contact sheet.

**2. Replay a recorded run.**

```bash
pch replay samples/synthetic_boxes/run --html outputs/synthetic_replay.html   # no download needed
pch gui --replay samples/synthetic_boxes/run                                  # the same in the 3D viewer
```

**3. Replay a real benchmark episode** (needs your own ScanNet copy, see [docs/DATA.md](docs/DATA.md#scannet)):

```bash
pch replay samples/scanrefer_black_chair --html outputs/scanrefer.html
pch replay samples/scanrefer_black_chair --no-scene --html outputs/scanrefer.html   # without ScanNet: log and images
```

All samples and what they show: [samples/README.md](samples/README.md).

<a id="connecting-a-model-api-keys"></a>

## 🔌 Connecting a model (API keys)

Pick a route of [configs/llm.yaml](configs/llm.yaml) with `--llm ROUTE:MODEL`. No route has a default model, and
there is no default route: a live command always names one.

| route | base URL | API key from |
|---|---|---|
| `openai` | `https://api.openai.com/v1` | `OPENAI_API_KEY` |
| `azure` | `${AZURE_OPENAI_ENDPOINT}/openai/deployments/<deployment>?api-version=${OPENAI_API_VERSION:-2024-10-21}` | `AZURE_OPENAI_API_KEY` (sent as the `api-key` header) |
| `openrouter` | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` |
| `gemini` | `https://generativelanguage.googleapis.com/v1beta/openai` | `GEMINI_API_KEY` |
| `anthropic` | `https://api.anthropic.com/v1` | `ANTHROPIC_API_KEY` |
| `vllm` | `${VLLM_BASE_URL:-http://localhost:8000/v1}` | `VLLM_API_KEY` (optional) |
| `ollama` | `${OLLAMA_BASE_URL:-http://localhost:11434/v1}` | none needed |
| `lmstudio` | `${LMSTUDIO_BASE_URL:-http://localhost:1234/v1}` | none needed |
| `custom` | `${PCH_BASE_URL}` (model: `${PCH_MODEL}`) | `PCH_API_KEY` |

```bash
export OPENAI_API_KEY=...                         # Windows cmd: set OPENAI_API_KEY=...   PowerShell: $env:OPENAI_API_KEY = "..."
python scripts/ping_llm.py --llm openai:MODEL     # exactly one tiny request: checks URL, model and key
pch run --scene synthetic:table_chairs --llm openai:MODEL --task "How many chairs are there?"
```

Keys are never written to logs, ledgers, caches or run directories, and are redacted from error messages.

<details>
<summary><b>More options</b>: model names, key files, local servers, your own config, call budgets</summary>

- **Model names** go after the first colon and may contain `:`, `/` or `.` (`--llm ollama:<model>:<tag>`,
  `--llm openrouter:<vendor>/<model>`). The model must accept images.
- **Key file instead of a variable:** set `PCH_API_KEY_FILE=/path/to/key.txt` (the key on one line), or
  `api_key_file:` on the route. The shared `PCH_API_KEY_FILE` is used only by routes that require a key, so a cloud
  key is never sent to a local server.
- **Local servers** (vLLM, Ollama, LM Studio) run without a key; change their address with the variables above.
- **Your own copy of the config:** `PCH_LLM_CONFIG=/path/to/llm.yaml`. Each route's options (token parameter name,
  `reasoning_effort`, image detail, timeouts, extra headers) are documented at the top of the file.
- **Budgets:** every request is checked against `budget:` in `configs/llm.yaml` (by default 200 calls per session,
  1000 per day, 4 in flight) and against the run's own `--max-requests` (default 10). Live commands print the
  planned maximum number of calls before the first one. The benchmark runner needs an explicit cap
  (`--confirm-calls N`).

</details>

<a id="single-sample-runs"></a>

## 🖥️ Single-sample runs

| command | what it does |
|---|---|
| `pch run --scene S --llm L --task "..."` | the agent works on one task until it answers or runs out of requests |
| `pch chat --scene S --llm L` | like `run`, but you type the task and can send messages between steps (`:pause`, `:approve`, `:quit`, ...) |
| `pch gui --scene S [--llm L]` | the Open3D window: live point cloud, agent camera path, the model's images, timeline, approvals, hints ([docs/GUI.md](docs/GUI.md)) |
| `pch manual --scene S` | you type `pch/1` actions yourself (one JSON object per line); a good way to learn the protocol |
| `pch replay RUN_DIR [--html F]` | prints a recorded run; `--html` writes a timeline page with the images |
| `pch render --scene S --preset top` | one render to a PNG |
| `pch scenes` | the scene ids you can load (synthetic ones always; datasets once configured) |

<details>
<summary><b>Details</b>: scenes, tool tracks, actions per reply, offline models, where runs go, exit codes</summary>

- **Scenes:** `synthetic:boxes3`, `synthetic:table_chairs` (built in), `scannet:scene0011_00` (ScanNet v2),
  `s3dis:Area_5/office_19`, `structured3d:val/scene_03000/room_171`. Dataset paths: [docs/DATA.md](docs/DATA.md).
- **Tracks** decide which tools the model gets: `--track T0` views, picking and selections; `--track T1` (default)
  adds candidates, region selection, measurement and spatial relations; `--edit` adds moving and deleting points,
  each of which needs your approval (the dataset files are never changed). The full action reference:
  [docs/PROTOCOL.md](docs/PROTOCOL.md).
- **Per reply:** the model may send up to `--max-batch` actions (default 4); `--max-requests` caps the replies.
- **Offline models:** `--llm mock:FILE` replays one scripted action per line; `--llm replay:RUN_DIR` plays a
  recorded run's model replies back. Neither touches the network.
- **Where runs go:** `outputs/runs/<run_id>/` (or `--run-dir`): `events.jsonl`, `run.json`, `renders/`,
  `artifacts/` (answer, grounded point ids, candidate sets), `contact_sheet.png`. `python scripts/make_gif.py RUN_DIR
  --out episode.gif` turns a run into a replay GIF like the one above (an offline rendering, not the GUI).
- Exit codes: 0 answered, 1 usage or setup error, 2 no answer, 3 cancelled, 4 failed, 5 budget refused.

</details>

<a id="benchmarking"></a>

## 📏 Benchmarking

The evaluator runs benchmark items through the same agent, collects predictions and grades them. Protocol, task
templates, metrics and their sources: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| benchmark | task | primary metric |
|---|---|---|
| ScanQA | question answering | EM@1 (also BLEU, ROUGE-L, METEOR, CIDEr) |
| Scan2Cap | describe a given object (a Mask3D proposal) | CIDEr@0.5 |
| SQA3D, Real-3DQA, MSQA | situated question answering | EM@1 / EM / GPT-score |
| RelSpatialQA, AbsSpatialQA (ScanReQA) | spatial relations, coordinates | group accuracy / accuracy |
| 3D-POPE | object hallucination (yes/no) | accuracy, precision, recall, F1, yes-ratio |
| ScanRefer, Multi3DRefer | grounding one / several objects | Acc@0.25 and @0.5 / F1@0.25 and @0.5 |

```bash
# 1. data: download ScanNet and the benchmarks (docs/DATA.md), put the paths in configs/data.local.yaml
pch scenes --dataset scannet
# 2. plan: items and the worst-case call count, no key and no network
python -m pcharness.eval.bench.run --dry-run --subset release_v1
# 3. try the whole pipeline offline with built-in mock answers
python -m pcharness.eval.bench.run --exp mock1 --bench scanqa,pope,scanrefer --sample 2 --seed 0 --llm mock:builtin
# 4. ground truth from the original files, then grade
python -m pcharness.eval.bench.loaders --write-gt outputs/gt
python -m pcharness.eval.bench.grade --gt outputs/gt --preds outputs/eval/bench/mock1/preds --subset predicted \
    --out outputs/grade/mock1
```

A live run is refused without `--confirm-calls N`, a hard cap on the calls this invocation may send:

```bash
python -m pcharness.eval.bench.run --exp my-model --subset release_v1 --llm openai:MODEL \
    --proposal-mask3d labels --confirm-calls 15000 --workers 4       # live: sends API requests
```

<details>
<summary><b>Details</b>: choosing items, resuming, Mask3D candidates, grading and the judge, the two shipped fixes</summary>

- **Items:** `--subset release_v1` (the 993 items of the results below), `--sample N --seed S` (N per benchmark,
  stratified), or `--ids-file F` (for example `samples/items.jsonl`). `--bench` restricts to some benchmarks.
- **Runs are resumable:** re-running the same command skips finished items. `--workers W` (up to 8) runs items in
  parallel processes, each with its share of the call cap. Outputs go to `outputs/eval/bench/<exp>/`, predictions
  to its `preds/` folder.
- **Mask3D candidates** (`--proposal-mask3d masks|labels`) need the mask cache filled first, on a Linux machine with
  a GPU: `python pcharness/eval/scripts/mask3d_precompute.py --subset release_v1` (see
  [envs/mask3d/README.md](envs/mask3d/README.md)). The runner refuses to plan if a scene has no masks.
- **Grading** needs `pycocoevalcap` 1.2 and Java for the caption metrics ([docs/INSTALL.md](docs/INSTALL.md)).
  MSQA's GPT-score needs a judge model on an OpenAI-compatible endpoint, by default a local one, e.g.
  `vllm serve openai/gpt-oss-20b --port 8011`, then add `--judge-base-url http://127.0.0.1:8011/v1 --judge-model
  openai/gpt-oss-20b` to the grade command (remote endpoints also need `--judge-allow-remote`).
- **Two shipped fixes** (applied at load time; the downloaded files are never modified):
  - *RelSpatialQA:* 11 items whose question or answer repeats the object phrase are corrected, and one group of 2
    items that is not a spatial relation is dropped.
  - *3D-POPE:* some "no" items ask about a category that the scan's own ScanNet annotation does contain. They are
    flagged `label_suspect`, and 3D-POPE is reported both on all items and without the flagged ones. The official
    labels are kept.

</details>

<a id="results"></a>

## 📊 Results

Scores of the harness agent on the `release_v1` subset, under each benchmark's standard metric. These are **subsets
of about 100 items per benchmark** (RelSpatialQA: 93 items in 31 groups), spread over the scenes of each benchmark's
evaluation split, **not full splits**: compare them with published full-split numbers only with care.

<p align="center">
  <img src="docs/assets/readme_results.svg" width="100%" alt="Scores of GPT-6 Astra with 95% intervals: AbsSpatialQA accuracy 89.0, 3D-POPE accuracy 72.0, MSQA GPT-score 55.2, Multi3DRefer F1@0.25 55.2, ScanRefer Acc@0.25 54.0, SQA3D EM@1 51.0, Real-3DQA EM 38.0, ScanQA EM@1 29.0, Scan2Cap CIDEr@0.5 24.8, RelSpatialQA group accuracy 3.2">
</p>

- **Model:** `gpt-6-astra`, zero-shot (no task-specific training; the task text is the only instruction besides the
  harness's system prompt), reasoning effort medium.
- **Setup:** track T1 with Mask3D candidates and their predicted class names (`--proposal-mask3d labels`; Mask3D is
  a supervised model trained on ScanNet train, see [MASK3D.md](pcharness/segment/MASK3D.md)), edits off, a budget of
  10 model requests per item, up to 4 actions per request, a four-view overview as the first image.
- **Uncertainty:** 95% percentile bootstrap intervals, resampling scenes (10,000 resamples, seed 0).
- **Ours only:** other systems are not re-run here.

<details>
<summary><b>The numbers as a table</b>: items, scenes, intervals and the other metrics</summary>

| benchmark | items (scenes) | metric | score | 95% CI | other metrics |
|---|---:|---|---:|---|---|
| ScanQA | 100 (71) | EM@1 | 29.0 | [20.0, 38.6] | BLEU-1 39.5, ROUGE-L 45.8, METEOR 18.5, CIDEr 87.1 * |
| Scan2Cap | 100 (100) | CIDEr@0.5 | 24.8 * | [20.1, 29.0] | BLEU-4@0.5 14.8, METEOR@0.5 25.8, ROUGE-L@0.5 45.3 |
| SQA3D | 100 (67) | EM@1 | 51.0 | [40.4, 61.2] | |
| Real-3DQA | 100 (67) | EM | 38.0 | [29.0, 46.9] | |
| MSQA | 100 (67) | GPT-score | 55.2 | [45.8, 64.7] | judge: gpt-oss-20b, local, temperature 0, MSQA's prompt |
| RelSpatialQA | 93 in 31 groups (31) | group accuracy | 3.2 | [0.0, 9.7] | per question: EM-R 39.8, EM 26.9 |
| AbsSpatialQA | 100 (71) | accuracy | 89.0 | [82.8, 94.7] | |
| 3D-POPE, all items | 100 (79) | accuracy | 72.0 | [62.2, 80.8] | precision 65.8, recall 94.1, F1 77.4, yes-ratio 73.0 |
| 3D-POPE, without `label_suspect` | 93 (79) | accuracy | 76.3 | [67.4, 84.7] | precision 71.6, recall 94.1, F1 81.4, yes-ratio 72.0 |
| ScanRefer | 100 (100) | Acc@0.25 | 54.0 | [44.0, 64.0] | Acc@0.5 35.0 [26.0, 44.0] |
| Multi3DRefer | 100 (71) | F1@0.25 | 55.2 | [45.9, 64.2] | F1@0.5 43.2 [33.8, 52.6] |

\* CIDEr on a subset takes its IDF weights from the scored items only, so it is not comparable with full-split
CIDEr. METEOR is a corpus value without an interval. Every metric with its interval, the 3D-POPE confusion matrix by
sampling type and Multi3DRefer by evaluation type: [docs/RESULTS.md](docs/RESULTS.md).

</details>

<details>
<summary><b>Regrade it yourself</b>: every prediction ships with the repository</summary>

The agent's predictions for every item ship in [results/release_v1/](results/release_v1/README.md), with the
MSQA judge scores, so the table can be regraded without a model or a judge once ScanNet and the benchmarks are
downloaded:

```bash
python -m pcharness.eval.bench.loaders --write-gt outputs/gt
python -m pcharness.eval.bench.grade --gt outputs/gt --preds results/release_v1/preds --subset release_v1 \
  --judge-scores results/release_v1/judge_scores.json --out outputs/regrade
```

</details>

All results above come from `gpt-6-astra`. **GPT-6.3 Astra** ran the same items with the same setup and scores lower in
this harness, most of all on grounding (ScanRefer Acc@0.25 22.0 against 54.0); only captioning went up. The prompt and
protocol were developed with GPT-6 Astra, so this is not a verdict on the model itself. Scores, differences with
intervals, and what the run logs show: [docs/MODEL_COMPARISON.md](docs/MODEL_COMPARISON.md). GPT-6.2 was released in
between and was not tested.

<a id="sister-project"></a>

## 🔗 Sister project: point-cloud-skill

[point-cloud-skill](https://github.com/liuQuan98/point-cloud-skill) gives the same 3D tools to a coding agent you already
use, such as Claude Code or Codex. It is an [Agent Skills](https://agentskills.io) folder plus the `pcs` command, built
from this project's engine. They differ in who runs the loop:

| | point-cloud-harness (this repository) | point-cloud-skill |
|---|---|---|
| the model | any OpenAI-compatible endpoint, called by the harness | the coding agent you already use |
| you need | an API key or a local model server | an agent that can open images |
| you work in | the Open3D window or the `pch` command line | your agent's chat, with the `pcs` command |
| your own PLY files | no, dataset and built-in scenes only | yes |
| scene edits | need your approval | run directly, on the session's copy |
| request limits | built-in budgets, checked before every request | those of your agent |
| benchmarks | runs and grades ten ScanNet benchmarks | reads the questions, scores nothing |
| fit for benchmarking | made for it: a fixed environment that starts a fresh agent for every item | less stable: the agent's context (its instructions, the conversation, other tools) shapes how well it does |

**Which one to use.** The skill is the easier one to set up, use and try: install a package, link a folder, ask your
agent. Its weak spot is measurement. The model works inside your agent, so its answers also depend on everything else in
that agent's context: the agent's own instructions, the conversation so far, the other tools and skills it has, and
context compaction in long sessions. The same question can go differently from one session to the next, and from one
agent to another. This harness is a persistent environment outside the model. It gives every benchmark item the same
prompt, the same tools and the same budget, and starts a fresh agent for each item, so its scores can be compared across
runs and models. Use the skill to work on scans; use this harness to benchmark.

The [results](#results) above were measured with this harness's own agent, not with the skill.

<a id="architecture"></a>

## 🏗️ Architecture

```
            pch CLI (pcharness.cli)        pch gui (pcharness.gui)
                         \                   /
                   Agent loop (pcharness.agent) <--> LLM client, budgets, mock (pcharness.llm)
                                   |
             Engine (pcharness.runtime): parse/validate pch/1, dispatch, approvals, events, run dir
                 |                        |                         |
        tools (pcharness.tools)   renderer (pcharness.render)   scene store (pcharness.scene)
                 |                                                  |
        proposals (pcharness.segment)                     dataset adapters (pcharness.data)

   evaluator (pcharness.eval, optional): benchmark loaders, benchmark runner, grader
```

**The run loop.** A scene is loaded into a `SceneStore`, and the engine is built with the renderer and the tools of
the chosen track. The agent sends the system prompt, the task and a first image (a four-view overview by default) to
the model. Each reply holds 1 to `--max-batch` `pch/1` actions, one per line. The engine validates each one (unknown
tools, stale renders and bad handles are errors), runs them in order (a failed action stops the rest; `answer.final`
must be sent alone), commits scene changes through the store and returns one observation: status, results, new
handles, warnings, the remaining budget and the new images. The loop ends at `answer.final`, when the request budget
runs out, or when you cancel.

<details>
<summary><b>What each package does</b></summary>

| package | what it does |
|---|---|
| `contracts` | Shared types: handles (`sel:1`, `ps:2/c:3`, `r:4` ...), cameras and boxes, commands, events, tool results and error codes, the `pch/1` action envelope and observation. Pure dataclasses, no behaviour. |
| `data` | Dataset adapters (ScanNet, S3DIS, Structured3D, synthetic) to a `LoadedScene` of positions and colours; data roots from `configs/data.yaml`. Labels are never loaded here. |
| `scene` | `SceneStore`: the single writer of geometry and memberships (selections, objects), with revisions, undo and snapshots; synthetic fixtures. |
| `render` | CPU renderer (RGB, depth and point-ID passes), cameras and presets, exact pixel picking, overlays (candidate marks, tints, scale bar, cutaway), composite first views. |
| `segment` | Label-free proposals from xyz and rgb (planes, fine patches, coarse merges, plane parts, region growing) and the optional cached Mask3D masks. |
| `tools` | The tool specs (JSON Schemas, tracks) and implementations, the registry, and the prompt's tool table generated from the specs. |
| `runtime` | The engine shared by manual mode, the agent and the GUI: parsing and validation of actions, dispatch to tools, approval of edits, cancellation, observations, the event bus and the run directory. |
| `llm` | The only way to call a model: OpenAI-compatible client (`configs/llm.yaml`), budgets enforced before each request, persistent ledger, request cache, `MockLLM` and scripted replay. |
| `agent` | System prompt, conversation with image retention, the loop, task files, LLM selection. |
| `cli` | `pch`: `manual`, `run`, `chat`, `replay`, `render`, `scenes`, `gui`. |
| `gui` | Open3D window over the same engine. Everything except the window itself is headless and unit tested. |
| `testing` | Test support shared across packages: fake scene/renderer/tools, golden `pch/1` fixtures, fake Mask3D files, the evaluator hider. |
| `eval` | Optional evaluator: benchmark loaders, runner, grader (see [Benchmarking](#benchmarking)). |

</details>

<details>
<summary><b>The prompt and the evaluator</b></summary>

**The prompt.** `pcharness/agent/prompt.py` assembles the system prompt from the templates in
`pcharness/agent/prompt_templates/`, a tool table generated from the tool specs by `pcharness/tools/promptdoc.py`
(so the prompt and the validator cannot diverge) and worked examples from the golden episodes in
`pcharness/testing/golden_cases/`. It stays under 4000 estimated tokens. `pch run --print-prompt` shows it.

**The evaluator** (`pcharness/eval/`) is the only code that reads benchmark annotations or ground truth. No core
module imports it (`tests/test_import_rules.py`), and deleting the folder leaves the CLI and the GUI working; the GUI
then hides its "Show ground truth" toggle (`tests/test_eval_removable.py`).

</details>

<a id="tests"></a>

## 🧪 Tests

```bash
export EGL_PLATFORM=surfaceless                # headless Open3D for the GUI fidelity tests (Linux)
python -m pytest -q                            # core tests/ and pcharness/eval/tests/, a few minutes, no API calls
PCH_HIDE_EVAL=1 python -m pytest -q tests      # the core suite as if pcharness/eval were deleted
```

Tests that need datasets skip when those are not configured. Tests write only under `outputs/` (gitignored).

<a id="documentation"></a>

## 📚 Documentation

| to... | read |
|---|---|
| install on Linux or Windows, with the optional extras | [docs/INSTALL.md](docs/INSTALL.md) |
| get ScanNet and the benchmarks, and lay out the folders | [docs/DATA.md](docs/DATA.md) |
| use the Open3D window | [docs/GUI.md](docs/GUI.md) |
| look up an action of the `pch/1` protocol | [docs/PROTOCOL.md](docs/PROTOCOL.md) |
| see one episode per benchmark (replay GIFs, rendered offline, not the GUI) | [docs/VISUALIZATIONS.md](docs/VISUALIZATIONS.md) |
| play back the recorded episodes yourself | [samples/README.md](samples/README.md) |
| know how each benchmark is run and graded | [docs/BENCHMARKS.md](docs/BENCHMARKS.md) |
| read every score; get the predictions behind them | [docs/RESULTS.md](docs/RESULTS.md), [results/release_v1/](results/release_v1/README.md) |
| compare GPT-6.3 Astra with GPT-6 Astra | [docs/MODEL_COMPARISON.md](docs/MODEL_COMPARISON.md) |
| see the previous work and how this project differs | [docs/PRIOR_WORK.md](docs/PRIOR_WORK.md) |
| check what the candidate segmenters were tuned and trained on | [TUNING.md](pcharness/segment/TUNING.md), [MASK3D.md](pcharness/segment/MASK3D.md) |
| set up the Mask3D environment | [envs/mask3d/README.md](envs/mask3d/README.md) |

<a id="future-work"></a>

## 🔭 Future work

- Find out how much of GPT-6.3 Astra's drop comes from the model and how much from the harness: a baseline without tools,
  and higher reasoning effort.
- Results on full benchmark splits, and for other models through the same routes.

<a id="citation"></a>

## 📖 Citation

There is no paper yet. If you use this software, please cite the repository (GitHub's "Cite this repository" button
reads [CITATION.cff](CITATION.cff)):

```bibtex
@software{liu2026pointcloudharness,
  author  = {Liu, Quan},
  title   = {point-cloud-harness: an agentic harness for vision-language models on 3D point clouds},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/liuQuan98/point-cloud-harness}
}
```

<a id="acknowledgements"></a>

## 🙏 Acknowledgements

This code repository is inspired and supported by [Weihao Xuan](https://github.com/weihao1115) and
[Junjue Wang](https://github.com/Junjue-Wang) from the University of Tokyo.

The design of the [episode replay GIFs](docs/VISUALIZATIONS.md) is inspired by
[BV14nn66CE7e](https://www.bilibili.com/video/BV14nn66CE7e) by Charlie_Aya on Bilibili.

<a id="licence"></a>

## 📄 Licence

The code, documentation, samples and results in this repository are released under the
[Apache License 2.0](LICENSE) (see also [NOTICE](NOTICE)).

No ScanNet data and no benchmark files are included. ScanNet is used under the
[ScanNet Terms of Use](http://www.scan-net.org/), and each benchmark keeps its own licence. Files that refer to
benchmark items (the item ids in `pcharness/eval/bench/subsets/`, the fixes in `pcharness/eval/bench/fixes/`, the
predictions in `results/`) do not change those terms. The images in `samples/` and the episode GIFs in `docs/assets/`
are renders of ScanNet scans; use them in line with the ScanNet Terms of Use.
