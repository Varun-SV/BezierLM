<div align="center">
  <img src="docs/assets/banner.svg" alt="BézierLM: language into geometry" width="900" />

  # BézierLM

  **Language into geometry.** An open framework for training small language models that draw editable SVG from text.

  [Runbook](RUNBOOK.md) · [Base model decision](research/BASE_MODEL.md) · [Architecture](research/ARCHITECTURE.md) · [Experiments](research/EXPERIMENTS.md) · [Data and licences](research/DATA_AND_LICENSES.md)
</div>

> **Status, v0.2:** the dataset, the benchmark and the train, test, compare and publish cycle are built and tested on a CPU. No model
> has been trained on a GPU yet, so there are no weights and no performance claims.

## What is here

| | |
|---|---|
| **Dataset v1** | 58,144 training drawings of about 19,000 subjects, from 32 permissively licensed icon and emoji sets, Quick Draw strokes and generated scenes. Built on a CPU in minutes from pinned downloads |
| **One drawing language** | 200x200 canvas, absolute commands, integer coordinates. Each converted icon is rendered and compared with its original |
| **Frozen benchmark** | 300 prompts in four suites: unseen subjects, familiar subjects, exact scenes, open requests |
| **Training** | LoRA on one 12 GB GPU. Pause any time, resume with the same command, keeps the best checkpoint |
| **Release gate** | A model is promoted only if it clearly beats its base model and the current champion, and only the champion can be published |

```mermaid
flowchart LR
  A[Pinned icon sets, doodles, scenes] --> B[Normalise, check, deduplicate]
  B --> C[Dataset split by subject]
  C --> D[LoRA training]
  D --> E[Frozen benchmark]
  E --> F{Clearly better than the champion?}
  F -- yes --> G[New champion, publish]
  F -- no --> H[Record why]
  G --> I[Change one thing]
  H --> I
  I --> D
```

## Quick start

Python 3.10 to 3.12. No GPU needed for this part, and no system libraries.

```bash
python -m pip install -e ".[dev]"
```

```bash
python -m pytest -q
```

```bash
bezierlm dataset build --sample 2000 --out work/sample
```

Open `work/sample/preview.png` to see what the model learns from. Leave out `--sample` and `--out` for the full dataset.
To train, follow the [runbook](RUNBOOK.md). The whole cycle is one command:

```bash
bezierlm cycle --config configs/v1-full.json --max-hours 8
```

## Commands

| Command | Purpose |
|---|---|
| `bezierlm doctor` | Is this machine ready to train? |
| `bezierlm dataset build` / `lock` | Build the dataset; move the pinned sources forward |
| `bezierlm cycle` | Train, evaluate, compare, record |
| `bezierlm train`, `evaluate`, `generate`, `merge` | The single steps |
| `bezierlm publish` | Upload the champion, private by default |
| `bezierlm validate` | Check any SVG against the safe subset |

## Layout

`bezierlm/` code · `configs/` one file per experiment, plus the source lock · `benchmarks/` frozen tests · `registry/` results of every run, created by
the first cycle · `research/` decisions and protocol · `docs/` website · `work/` and `outputs/` local data and weights, not in Git

## Limits

The first model will draw icons, emoji-style pictures and simple scenes. Captions come from file names, so it will not learn long
descriptions yet. Brands, national flags and skin-tone variants are left out on purpose. SigLIP2 scores are a proxy for "is this
recognisable"; look at the contact sheets before believing a number.

## Licence and credits

Code and original artwork: Apache-2.0. Training sources keep their own licences and every build writes an `ATTRIBUTION.md`; see
[data and licences](research/DATA_AND_LICENSES.md). Upstream projects are independent and do not endorse this one. The name BézierLM has not been
cleared as a trademark.
