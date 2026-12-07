<div align="center">
  <img src="docs/assets/banner.svg" alt="BézierLM — Language into geometry" width="900" />

  # BézierLM
  **Language into geometry.**

  An open research framework for learning to generate editable SVGs directly from text.

  [Architecture](research/ARCHITECTURE.md) · [Research protocol](research/EXPERIMENTS.md) · [Data and licensing](research/DATA_AND_LICENSES.md) · [Landing page source](docs/index.html)

  ![Status](https://img.shields.io/badge/status-research%20prototype-7656cc) ![License](https://img.shields.io/badge/license-Apache%202.0-blue) ![Python](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue)
</div>

> **Status:** v0.1.0 research scaffold. CPU fixture workflow and unit tests run locally; actual Unlimited-SVG conversion, Kaggle download and GPU fine-tuning have not yet been executed. No trained checkpoint, performance claims, or live generation service is included.

## Why BézierLM?

Traditional text-to-image systems generate pixels. BézierLM explores a different route: a compact code language model emits an editable vector document with paths, shapes, fills and gradients. At training time a raster-to-SVG teacher supplies targets; at deployment time only the student and an SVG renderer are required.

The hypothesis is that curated teacher-generated SVGs, coupled with prompt/target alignment and visual quality filters, can improve a small open code model's native text-to-SVG performance. This is a hypothesis to test against the unmodified base model, not a novelty or superiority claim.

```mermaid
flowchart TD
  A[Kaggle / local raster datasets] --> B[Reviewed manifests and prompts]
  B --> C[Unlimited-SVG teacher]
  C --> D[Strict XML / static SVG validation]
  D --> E[Render and compare to raster]
  E --> F[SQLite audit / exact dedup / grouped splits]
  F --> G[Qwen2.5-Coder 1.5B + QLoRA]
  G --> H[Text to SVG adapter]
  H --> I[Held-out baseline comparison]
```

## What is implemented?

| Component | Current status |
|---|---|
| Kaggle fetcher | KaggleHub integration, specific-file option; download not executed |
| Quick Draw adapter | `.npy` bitmaps → PNG + class-conditioned prompt + attribution; tested on synthetic arrays |
| Dataset factory | Multiple local manifests, persistent jobs, policy checks, quality filtering, exact dedup, grouped 80/10/10 split |
| Unlimited-SVG | Local HF custom-code adapter based on Baidu's published inference interface; GPU test pending |
| SVG safety and rendering | Conservative static allowlist, no embedded raster/script/external references; CairoSVG renderer |
| Captions | Class-conditioned templates or caller-supplied captions; optional class paraphrase; no learned captioner yet |
| Training | PEFT QLoRA, assistant-only loss, overlength rejection, checkpoint resume; GPU test pending |
| Evaluation | Base vs adapter runs, validity, reference raster similarity, output bytes and latency; no semantic score yet |
| Web | Static GitHub Pages-ready site, original SVG branding, interactive example selector; no model endpoint |

## Quick start (CPU, no downloads)

Use Python 3.10–3.12. On Ubuntu/WSL2, install Cairo if necessary: `sudo apt install libcairo2`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q
bezierlm synthetic --out work/fixture --count 100
bezierlm build work/fixture/manifest.jsonl --teacher fixture --out work/fixture-run --limit 100 --threshold 0.98
cat work/fixture-run/summary.json
```

The fixture teacher returns exact, programmatically authored targets to exercise the pipeline. These results do **not** measure neural vectorization or student learning. `python -m bezierlm` is equivalent to `bezierlm`. On PowerShell, activate with `.venv\Scripts\Activate.ps1`; use WSL2 for GPU steps below.

## Clone → train → test → stage a Hub upload

**Start here on the P510:** use Ubuntu under WSL2, with the NVIDIA Windows host driver and `nvidia-smi` working inside WSL. Keep the checkout and Hugging Face cache on the WSL filesystem. Use one 12 GB GPU at a time; separate cards do not pool VRAM in this workflow. Select the RTX 3060 by the index shown by `nvidia-smi -L`; GPU fit and run time are not verified here.

```bash
git clone https://github.com/Varun-SV/BezierLM.git
cd BezierLM
sudo apt-get install -y libcairo2 python3-venv
python3 -m venv .venv
source .venv/bin/activate
# Fast, no pretrained model or dataset downloads; requires Python package downloads once.
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[cpu,dev]'
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 bezierlm smoke --out work/neural-smoke
python -m pytest -q
```

The smoke test actually trains a tiny, randomly initialized Qwen-style model with LoRA, runs two held-out prompts through the base and adapter, stages an adapter folder, verifies checksums and reloads it for generation. **It is not a trained SVG model.** Its outputs need not be valid SVG and the fixture bundle must not be uploaded.

For a **real** run, prepare a reviewed dataset using steps 1–2 below. To test the P510 GPU path without Kaggle or the teacher, run the two authored fixture commands in the CPU quick start below and use `DATA=work/fixture-run`; these render generated shapes and do not establish real-world quality. Use a different virtual environment with a CUDA PyTorch build appropriate for your driver ([PyTorch installation selector](https://pytorch.org/get-started/locally/)), then install `.[train]`. Point `DATA` at the built dataset directory containing `train.jsonl`, `validation.jsonl` and `test.jsonl`. Use `configs/p510-smoke.json` for a separate five-step GPU run before committing to the full run.

```bash
DATA=work/quickdraw-pilot
export CUDA_VISIBLE_DEVICES=0  # replace 0 with your intended GPU index
bezierlm train --data "$DATA" --out outputs/1.5b --config configs/p510-1.5b.json
bezierlm compare --run outputs/1.5b --data "$DATA/test.jsonl" --out outputs/1.5b-eval
# Write this file locally first. Include public dataset/teacher names, versions, attribution,
# licenses and review notes. Do not include tokens, private paths, texts, or files.
bezierlm export --run outputs/1.5b --comparison outputs/1.5b-eval/comparison.json \
  --metadata work/public-dataset-notes.md --out outputs/1.5b-hub
bezierlm verify-export outputs/1.5b-hub --prompt 'Draw a blue circle.'
```

`compare` checks the held-out split hash and runs the base and adapter sequentially, with identical decoding settings. Inspect the two reports and generated samples before publishing. A successful reload proves the packaged weights run, not that they generate useful vectors. `export` stages only adapter/tokenizer inference files, aggregate metrics, checksums and a model card; it does not send anything to Hugging Face and does not copy raw evaluation prompts or optimizer checkpoints. It does not establish that publication rights exist. Review the model card and edit license metadata only after checking all terms. If you edit bundled files, refresh the SHA-256 values in `checksums.json` and re-run `verify-export`.

When satisfied, create your model repo, authenticate locally and upload **only** the reviewed export folder:

```bash
hf auth login
hf upload YOUR_USERNAME/BezierLM-1.5B outputs/1.5b-hub --repo-type model
```

See [Hugging Face upload documentation](https://huggingface.co/docs/huggingface_hub/guides/upload). The upload is a PEFT adapter and does not include the Qwen base weights or assert an inference-provider deployment. With the unpacked folder, run `bezierlm generate 'Draw a blue circle.' --adapter PATH_TO_BUNDLE --out outputs/example.svg`.

## 1. Fetch a Kaggle dataset

Initial candidate: [Quick Draw (NumPy Bitmaps)](https://www.kaggle.com/datasets/drbeane/quickdraw-np). The mirror declares CC0 but Google's original dataset is [CC BY 4.0](https://github.com/googlecreativelab/quickdraw-dataset/blob/master/LICENSE). Keep source attribution, document transformations, verify the actual mirror contents and terms before training, and do not publish raw or derived third-party files automatically. See the [licensing register](research/DATA_AND_LICENSES.md).

```bash
pip install -e '.[kaggle]'
# Check Kaggle's file list and sizes first; the full mirror may be large.
bezierlm fetch-kaggle --handle drbeane/quickdraw-np --file 'EXACT_FILE_NAME_FROM_KAGGLE.npy'
# Or omit --file to explicitly download the complete mirror.
# If Kaggle requests authentication, configure KaggleHub locally; never commit credentials.
bezierlm import-quickdraw "$(cat work/kaggle-path.txt)" --out work/quickdraw --limit 100 --per-class 20 --confirm-rights
```

Pass `--confirm-rights` only after reviewing the downloaded source and its terms; without it, the manifest remains unapproved and the dataset builder rejects it. The adapter expects unsigned 8-bit 28×28 bitmaps with positive ink values, conventionally named by class. Select 5 or more classes for a balanced pilot; fetching a single file tests only one class. The actual Kaggle file listing is not verified here. If it differs from the assumed format, the importer fails rather than guessing. You can also use a locally downloaded source directory.

For arbitrary raster datasets create a JSONL manifest with one record per image, paths relative to the manifest. Each record includes `image`, `id`, `prompts`, `source`, `license`, `attribution`, and `rights_reviewed`; optional `label` supports paraphrases. `rights_reviewed: true` is your human-reviewed attestation, not a legal verdict by the software. See [example schema](examples/manifest.example.jsonl). Use multiple manifests in one build invocation to compose datasets.

## 2. Convert with Unlimited-SVG

The teacher uses its own environment to avoid dependency conflicts. Follow the published [Baidu model card](https://huggingface.co/baidu/Unlimited-SVG) and review the custom Python code in the exact revision before enabling it. Running custom remote code is equivalent to executing code from that repository; use an isolated account/environment with no secrets. `requirements-teacher.txt` records the upstream versions (not installed here); compatible CUDA wheels and dependency availability must be confirmed on your machine.

```bash
python3.12 -m venv .venv-teacher
source .venv-teacher/bin/activate
pip install -e .
pip install -r requirements-teacher.txt
# Display the current revision; review and replace with a fixed commit SHA before proceeding.
python -c 'from huggingface_hub import HfApi; print(HfApi().model_info("baidu/Unlimited-SVG").sha)'
export TEACHER_REVISION=REPLACE_WITH_REVIEWED_40_CHARACTER_SHA
CUDA_VISIBLE_DEVICES=0 bezierlm build work/quickdraw/manifest.jsonl \
  --out work/quickdraw-pilot --revision "$TEACHER_REVISION" --trust-teacher-code \
  --limit 100 --max-tokens 4096 --threshold 0.55 --paraphrase
```

The upstream model uses a BF16 GPU, a 2048-square preprocessed image and `model.infer()` with prompt `<image> SVG:`. The pilot caps generation at 4096 tokens to bound memory; incomplete outputs are rejected. Measure GPU usage with `nvidia-smi` and reduce token limit if necessary. Full model fit is unverified. The optional strict SVG subset rejects some legitimate advanced features; keep rejection reasons and expand only after safety testing.

Run the same command to resume; accepted/rejected items are retained, errors retried. Change `--limit` to extend a run; changed teacher/threshold/paraphrase policy requires a new run directory. One process per output directory. `audit.jsonl` preserves all per-image outcomes; `summary.json` provides counts. Splits are deterministic by exact raster hash and identical canonical output hashes are excluded; near-duplicate detection remains future work. Inspect audit results manually, especially sparse images, before training.

## 3. Train BézierLM-1.5B

First student: [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct), Apache 2.0. The default profile uses NF4 QLoRA, rank 16, 2048-token sequence cap, microbatch 1, accumulation 8, BF16 if supported, gradient checkpointing. This avoids trying to pool separate GPUs into one VRAM allocation. First train the smoke profile for five steps; then train the full profile only with enough reviewed samples in both train and validation.

```bash
deactivate
python -m venv .venv-train
source .venv-train/bin/activate
pip install -e '.[train]'
# The supplied profiles are pinned. Review any new revision before changing them.
CUDA_VISIBLE_DEVICES=0 bezierlm train --data work/quickdraw-pilot \
  --out outputs/smoke --config configs/p510-smoke.json
CUDA_VISIBLE_DEVICES=0 bezierlm train --data work/quickdraw-pilot \
  --out outputs/1.5b --config configs/p510-1.5b.json
# Add --resume outputs/1.5b/checkpoints/checkpoint-N to resume same experiment.
```

The pipeline intentionally does not silently truncate SVG targets, trains only on the assistant completion and excludes overlength rows from the training set. Record rejection counts. A 100-image pilot is for functionality, not a production-quality image generator. Model downloads need Internet and storage. On a dual 12GB Ampere workstation, run the teacher and student sequentially on the faster GPU initially; the second GPU can run independent experiments with a separate directory. Peak memory, conversion throughput and training speed must be measured. No paid API is needed.

## 4. Generate and evaluate

```bash
# Use the same pinned base revision as training (see outputs/1.5b/run_config.json).
export BASE_REVISION=$(python -c 'import json; print(json.load(open("outputs/1.5b/run_config.json"))["resolved_revision"])')
CUDA_VISIBLE_DEVICES=0 bezierlm generate 'Draw a black line cat doodle on white.' \
  --revision "$BASE_REVISION" --adapter outputs/1.5b/adapter --out outputs/cat.svg
bezierlm validate outputs/cat.svg --preview outputs/cat.png
# Evaluate identical held-out prompts, settings and limits for both runs.
CUDA_VISIBLE_DEVICES=0 bezierlm evaluate --data work/quickdraw-pilot/test.jsonl \
  --revision "$BASE_REVISION" --out outputs/eval-base
CUDA_VISIBLE_DEVICES=0 bezierlm evaluate --data work/quickdraw-pilot/test.jsonl \
  --revision "$BASE_REVISION" --adapter outputs/1.5b/adapter --out outputs/eval-adapter
```

Compare the two `summary.json` reports and inspect actual generated SVGs. Invalid outputs contribute zero to all-sample visual similarity. Reference similarity is not semantic prompt adherence, and doodles can legitimately vary. Hold out categories, evaluate diversity and run blind human scoring before public quality claims. See [experimental design](research/EXPERIMENTS.md).

## Roadmap

- **v0.1:** CPU scaffold and tests; actual 100-image teacher run and five-step training acceptance gate.
- **v0.2:** Larger multi-source dataset; reviewed learned captions, near-duplicate clustering and dataset cards.
- **v0.3:** Base/adapter comparison on held-out categories and multi-object prompts; release adapters if rights permit.
- **v0.4+:** Render-aware preference learning, richer SVG vocabulary, optimized inference, natural-language SVG editing and larger students.

## Documentation and publication

Open `docs/index.html` directly, or `python -m http.server 8080 --directory docs`. The landing page examples are authored SVGs, not model outputs. GitHub Pages: choose Settings → Pages → Deploy from a branch → `main` → `/docs`. An empty `.nojekyll` makes the site a static deployment.

The project code and original branding use Apache-2.0. Third-party model weights and source data retain their original terms; no model weights or external data are redistributed here. See [DATA_AND_LICENSES.md](research/DATA_AND_LICENSES.md). The name BézierLM has not been trademark-cleared.

## Citation and acknowledgements

Baidu ERNIE Multimodal Team, *Unlimited SVG Works: Trace On — Projection of Visual Worlds into SVG-Anything* (2026), [project](https://unlimited-svg.github.io/). Qwen team, [Qwen2.5-Coder technical report](https://arxiv.org/abs/2409.12186). Google, Inc., [Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset), CC BY 4.0. These are independent upstream projects; no affiliation or endorsement is implied.

Contributions welcome. Report reproducible commands, package versions and hardware; distinguish measured results from estimates.

## Recorded CPU acceptance evidence

See [`research/results/`](research/results/) for the actual unit-test output, 100-fixture summary, and execution environment. These are authored ground-truth fixtures, not neural teacher outputs or model benchmarks.
