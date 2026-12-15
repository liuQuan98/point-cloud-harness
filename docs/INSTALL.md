# Installing point-cloud-harness

You need Python 3.11 (open3d 0.18 has no wheels for 3.12 or later) and conda (Miniconda or Anaconda). The pinned
packages are in `requirements.txt`. Nothing is installed system-wide: everything goes into a conda env named
`pcharness`. No GPU is needed: the agent renders on the CPU.

## Linux

```bash
git clone https://github.com/liuQuan98/point-cloud-harness.git point-cloud-harness
cd point-cloud-harness
conda create -n pcharness python=3.11 -y
conda activate pcharness
pip install -r requirements.txt
pip install -e . --no-deps           # optional: the `pch` command (else: python -m pcharness.cli)
export EGL_PLATFORM=surfaceless      # headless rendering for the GUI fidelity tests
python -m pytest -q                  # full suite (core tests/ + pcharness/eval/tests/), a few minutes, no API calls
```

Check that it works without any download or API key:

```bash
python -m pcharness.cli run --scene synthetic:boxes3 --llm mock:samples/synthetic_boxes/mock.txt \
    --task "Which box is the tallest? Ground it in your answer."
```

## Windows

In an Anaconda Prompt (cmd.exe):

```bat
git clone https://github.com/liuQuan98/point-cloud-harness.git point-cloud-harness
cd point-cloud-harness
conda create -n pcharness python=3.11 -y
conda activate pcharness
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e . --no-deps
python -m pytest -q tests
python -m pcharness.cli gui --scene synthetic:table_chairs
```

PowerShell works the same way; set environment variables with `$env:NAME = "value"` instead of `set NAME=value`.
The Mask3D env (below) is Linux only; Windows can still replay Mask3D runs, because a run stores its candidate sets.

## About `pch` and `python -m pcharness.cli`

`pip install -e . --no-deps` registers the `pch` command and changes nothing else: the dependencies come from
`requirements.txt`, and the package stays in your checkout (so `configs/` and `samples/` are found). Without it,
`python -m pcharness.cli ...` does the same as `pch ...`, from the repository root. The tests never need the install:
`pytest.ini` puts the repository on the path.

## Optional: the benchmark grader's caption metrics

The grader computes BLEU, METEOR, ROUGE-L and CIDEr with the COCO caption toolkit, and tokenises with its PTB
tokenizer. METEOR and the tokenizer are Java programs, so they also need a Java runtime (8 or later) on the `PATH`.

```bash
pip install pycocoevalcap==1.2       # the same as the package extra: pip install -e ".[eval]"
java -version                        # Linux: e.g. sudo apt install default-jre; Windows: any OpenJDK build
```

If either is missing, grading ScanQA or Scan2Cap stops with a message that says which one (the toolkit or `java`).

MSQA's GPT-score needs a judge model behind an OpenAI-compatible endpoint. The default is a local server, for example
[vLLM](https://docs.vllm.ai/) with gpt-oss-20b, in its own environment: `vllm serve openai/gpt-oss-20b --port 8011`
(see [BENCHMARKS.md](BENCHMARKS.md#msqa-judge)).

## Datasets

Dataset paths go into `configs/data.local.yaml` (gitignored; same layout as the template `configs/data.yaml`, merged
over it key by key), or into a file named by `$PCH_DATA_LOCAL`. Every key, its download link and the expected layout:
[DATA.md](DATA.md). The synthetic scenes (`synthetic:boxes3`, `synthetic:table_chairs`, ...) need no download.

## LLM routes and API keys

Live model runs pick a route of `configs/llm.yaml` with `--llm ROUTE:MODEL`. Each route names the environment
variable that holds its API key (for example `OPENAI_API_KEY`); a route may instead read the key from a file
(`api_key_file`, or `$PCH_API_KEY_FILE`). Keys are never written to logs, ledgers or run directories. Local servers
(vLLM, Ollama, LM Studio) run without a key. Check a route with one tiny call: `python scripts/ping_llm.py --llm
ROUTE:MODEL`. The preset table: [README](../README.md#connecting-a-model-api-keys).

## Optional: Mask3D (Linux with an NVIDIA GPU)

Only needed to compute Mask3D candidates (`candidate.propose scale:"mask3d"`, the `--proposal-mask3d` conditions of
the benchmark runner; see [pcharness/segment/MASK3D.md](../pcharness/segment/MASK3D.md)). Mask3D runs in its own conda
env, `pcharness-mask3d` (torch, CUDA 11.8, MinkowskiEngine), never in `pcharness`; the harness calls it as a
subprocess and caches its masks under `outputs/cache/mask3d/`. Build, checkpoints, cache and runtimes:
[envs/mask3d/README.md](../envs/mask3d/README.md); which checkpoint is used for which scene and what it was trained on:
[envs/mask3d/CHECKPOINTS.md](../envs/mask3d/CHECKPOINTS.md).

```bash
bash envs/mask3d/build.sh && bash envs/mask3d/fetch.sh
python pcharness/eval/scripts/mask3d_precompute.py --subset release_v1     # fill the cache for the benchmark subset
```

Replays never run Mask3D: a run's proposal sets are stored in its run directory.

## Notes

- The agent renders on the CPU, so no GPU, CUDA or EGL is needed for agent runs. The Open3D window uses your normal
  graphics driver and needs a display; on a headless machine use `pch run` and `pch replay --html`.
- Run commands from the repository root: relative paths such as `samples/...` and `outputs/...` resolve against it.
