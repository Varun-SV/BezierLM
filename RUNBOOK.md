# Running BézierLM on the training PC

Written for Windows with an NVIDIA GPU of 12 GB. On Linux or WSL2 use `scripts/setup_pc.sh` and `.venv/bin/python`.

## Day 0: setup (GPU stays free, any time)

Needs Python 3.12 or [uv](https://docs.astral.sh/uv/), a current NVIDIA driver, and 30 GB of free disk.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_pc.ps1
```

This installs the libraries, runs the tests, builds the dataset and ends with a readiness report. The dataset build is
CPU work; `-Workers 2` keeps it out of the way of video editing. Run the report again whenever something changed:

```powershell
.venv\Scripts\python -m bezierlm doctor
```

## Day 1: test run (about 10 minutes of GPU)

```powershell
.venv\Scripts\python -m bezierlm train --config configs\smoke.json --out outputs\smoke
```

Look at three numbers at the end:

- `peak_vram_gb`: must stay clearly below the card's memory. If it fails with "out of memory", halve `tokens_per_batch` and
  double `grad_accum` in the config.
- `hours_per_epoch_at_this_speed`: the real cost of one pass over the full dataset on this card.
- `history`: the loss must fall.

Then draw something. Forty steps is far too little training for a good picture; this only proves the path works.

```powershell
.venv\Scripts\python -m bezierlm generate "Draw a red circle." --run outputs\smoke --out outputs\smoke\circle.svg
```

## Day 2: choose the base model

Same data and settings for both candidates. The second command compares itself with the first automatically.

```powershell
.venv\Scripts\python -m bezierlm cycle --config configs\bakeoff-qwen.json
```

```powershell
.venv\Scripts\python -m bezierlm cycle --config configs\bakeoff-minicpm.json
```

Copy the winner's `base` and `revision` lines into `configs\v1-full.json`. They belong together.

## Day 3: the full run

```powershell
.venv\Scripts\python -m bezierlm cycle --config configs\v1-full.json --max-hours 8
```

- **You need the GPU back:** create an empty file named `STOP` in `outputs\v1-full`. Training saves and exits after the current
  step. `--max-hours` does the same on a timer.
- **Continue:** run the same command again. It resumes from the last save.
- **Two GPUs:** add `--gpu 1` to train on the second card while the first one renders video.
- **Sleep:** turn off automatic sleep in Windows for the night.

When training is done the same command evaluates the base model and the new model, compares them, and writes the decision to
`registry/`.

## The cycle

1. Look at `outputs\<run>\eval\*.png` and `registry\LEADERBOARD.md`. Decide on **one** change: data, settings or base model.
2. Copy the config to a new name (`configs\v1.1-more-animals.json`) and edit it. For new data, change `configs\sources.lock.json` and
   build into a new folder, then pass `--data`.
3. Run `bezierlm cycle` with it. It is promoted only if it clearly beats both its base model and the current champion.
4. Commit `configs/` and `registry/`, win or lose. A recorded failure saves repeating it.

To fine-tune further from an earlier run, set `init_adapter` to its adapter folder, for example `outputs/v1-full/adapter`.

What promotion requires: the 95% confidence interval of the improvement lies above zero, valid SVG falls by at most one point,
and no single suite falls by more than 0.05. Do not edit `benchmarks/v1.json` to help a model. If it stops being
useful, create v2 and score the champion on it again.

## Release

Log in once with a write token from your Hugging Face settings:

```powershell
.venv\Scripts\hf auth login
```

Prepare the files without uploading, then read `outputs\<run>\release\README.md`:

```powershell
.venv\Scripts\python -m bezierlm publish --repo YOUR_NAME/BezierLM-1.5B --dry-run
```

Upload privately:

```powershell
.venv\Scripts\python -m bezierlm publish --repo YOUR_NAME/BezierLM-1.5B
```

Make it public after looking at the contact sheets. This refuses if fewer than 95% of answers are valid SVG:

```powershell
.venv\Scripts\python -m bezierlm publish --repo YOUR_NAME/BezierLM-1.5B --public --reviewed
```

Only the champion can be published. Add `--merged` for a standalone model that llama.cpp can convert to GGUF.
