# Which base model first?

Decided 2026-12-22. **Start with Qwen2.5-Coder-1.5B-Instruct. Run one short bake-off against MiniCPM5-2B on the
training PC, then give the winner the full run.**

## What the model has to satisfy

1. A licence that allows a public release, commercial use included.
2. Trains comfortably on one 12 GB GPU, ideally without 4-bit weights.
3. Works with the pinned, tested library versions and converts to GGUF for local use.
4. Some evidence that a model of this size can learn SVG at all.

## Candidates

| Model | Size | Licence | Evidence on SVG | Verdict |
|---|---|---|---|---|
| **Qwen2.5-Coder-1.5B-Instruct** | 1.5B | Apache-2.0 | Direct: see below | **First base** |
| MiniCPM5-2B | 2.5B | Apache-2.0 | None found; strong general coding scores, standard Llama architecture | **Challenger** in the bake-off |
| Qwen2.5-Coder-3B, Qwen2.5-3B | 3B | **Qwen-Research** | Good, used by SVGen and others | Rejected: non-commercial licence |
| Qwen3.5-2B / 4B | 2B / 4B | Apache-2.0 | None found | Later: needs Transformers 5 and extra GPU kernels for full speed; 4-bit training is discouraged for it |
| Qwen2.5-Coder-7B | 7B | Apache-2.0 | Best model in the SVGen paper | Later: 4-bit only on 12 GB, and several times slower per experiment |

The 3B row is the trap. Much of the published small-model SVG work uses a 3B Qwen2.5 checkpoint, and that size is the
exception to the family's Apache licence. A model fine-tuned from it could not be released freely.

## Evidence for the choice

- An independent project fine-tuned Qwen2.5-Coder-0.5B and 1.5B on about 24,000 icon and caption pairs from npm icon sets.
  The 1.5B took about 4.5 hours on a Colab GPU, produced 98.8% valid samples, and its best of four samples came close to real icons
  on unseen subjects by SigLIP2 score. It also overfit after its best checkpoint, which is why our trainer keeps the best
  checkpoint and stops early. [1]
- General coding leaderboards favour newer models such as MiniCPM5-2B, but they do not measure drawing. That is a reason to
  test it, not to assume it.

## Choices about the data that follow from the literature

- **Absolute commands and integer coordinates on a 200x200 canvas.** In the IntroSVG ablation this gave FID 32.2, against
  34.6 with decimals and 37.3 with relative commands (lower is better). [2] `bezierlm/canon.py` implements it.
- **Not SVG-1M.** The largest public text-to-SVG set was scraped from Iconfont "for non-commercial academic research". [3]
  Our dataset uses only sources whose licences allow redistribution.
- **Exact checks for layout, SigLIP2 for identity.** SVGFaith reports that CLIP-style metrics reach at least 0.789 pairwise
  accuracy on what an object is, but at most 0.672 on spatial relations and attributes, where chance is 0.5. [4] So counts,
  colours and positions are taught with synthetic scenes and graded from pixels.
- **Native vectors before a teacher.** Unlimited-SVG traces images into SVG. It needs the GPU, and its output is a
  reconstruction, while icon sets are the designers' own geometry. It stays available for a later version. [5]

## Checked on real weights

On 2026-12-23, on a CPU:

| Check | Qwen2.5-Coder-1.5B | MiniCPM5-2B |
|---|---|---|
| Licence on Hugging Face | Apache-2.0 | Apache-2.0 |
| Parameters | 1.54B | 2.52B |
| Loads with the pinned Transformers | yes | yes |
| Loss on six validation drawings before training (guessing is about 12) | 0.79 per token | 1.43 per token |
| Average tokens per training example | 468 | 324 |
| Two optimiser steps with our trainer | yes | not run |

The losses are not comparable per token, because MiniCPM packs several digits into one token. Shorter sequences also mean its
larger size costs less extra time than it seems.

Asked for a camel, untrained Qwen drew one short curve. That is valid SVG and useless as a picture, so the benchmark has to measure more than
validity.

## How far to trust this

Read directly: the model pages, and the projects behind [1] and [3]. The papers behind [2] and [4] were only read through search
excerpts. The licence of Qwen2.5-Coder-3B is given as "other" on Hugging Face, and Qwen's own release post names it as the
Qwen-Research licence.

Nothing has been measured on our own GPU yet. The bake-off is what turns this recommendation into a result.

[1]: https://github.com/artamrj/SVGen
[2]: https://arxiv.org/abs/2603.09312
[3]: https://github.com/gitcat-404/SVGen
[4]: https://arxiv.org/abs/2611.06048
[5]: https://huggingface.co/baidu/Unlimited-SVG
