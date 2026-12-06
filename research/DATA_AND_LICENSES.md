# Data and licensing register

Reviewed against public model cards and original dataset documentation on 2026-12-06. This is an engineering provenance review, not legal advice or trademark clearance. Check the exact revisions and source assets before publication.

| Component | Declared terms | Treatment |
|---|---|---|
| BézierLM code and original branding | Apache-2.0 (project choice) | Repository LICENSE |
| [Baidu Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) | MIT | Download separately; retain upstream notice if distributing software or weights; review custom code |
| [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) | Apache-2.0 | Download separately; retain required notices and document modifications |
| [Kaggle Quick Draw NumPy Bitmaps](https://www.kaggle.com/datasets/drbeane/quickdraw-np) | Mirror declares CC0 | Mirror's declaration does not supersede original rights; actual file content/format and download terms pending |
| [Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset/blob/master/LICENSE) | CC BY 4.0 | Credit Google, link license and source, indicate changes; treat original as controlling |
| Original synthetic fixtures and demo assets | Apache-2.0 | Clearly label authored fixtures; not neural model outputs |
| Icons-50 | Asset-level rights not verified | Not the default; no ingestion or redistribution without review |

Original dataset attribution: Google, Inc., Quick, Draw! Dataset, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Rasterized and vectorized/converted, with class-conditioned captions; any derived samples should identify the actual transformations. Drawings may contain problematic or offensive content; perform human moderation before training/release. Kaggle competition terms are separate; no competition data is used by default.

No third-party model weights, Kaggle data, or trained adapters are included or published. An MIT teacher license does not grant rights over the source image or reconstructed SVG. Similarly, do not assume a fine-tuned adapter or derivative dataset may be released just because the student base is Apache-2.0. Review source terms, notices, copyright and privacy, then produce a dataset/model card and record approved release decisions. Public code does not imply public data. Preserve provenance in every sample. The license gate requires a reviewed attestation; it does not independently verify legal ownership. Do not publish corporate or personal data.
