# Research protocol

## Hypothesis

Teacher-derived SVG supervision improves static SVG validity and prompt adherence over the same unmodified base model. The initial pilot deliberately uses simple doodles; transfer to illustrations is a separate question.

## Stage gates

1. CPU fixture acceptance: run unit tests and the synthetic pipeline, record package versions and outputs. This is an infrastructure check only.
2. Teacher pilot: convert 100 reviewed images across 5–10 categories; record attempts, failures, accepted fraction, distinct SVGs, token counts, wall time, GPU peak VRAM (sample with `nvidia-smi`), and manual visual quality. Calibrate the similarity threshold on manually reviewed validation examples. Reject unsafe/overlong outputs. Inspect every pilot example before scaling.
3. Student smoke: five optimizer steps; confirm finite loss, adapter/checkpoint saved, reload, generate complete SVG. Log actual GPU and resolved revisions. Compare baseline output.
4. Controlled study: build 1k–5k independent sources, preserve source grouping, prevent near-duplicate leakage; compare unmodified Qwen, QLoRA on teacher targets, and QLoRA on original native vectors where available. Keep dataset size, sequence length, optimizer, seed and evaluation budget controlled. For robustness run at least 3 seeds when resources permit.
5. Report: use held-out source/category sets and novel compositional prompts. Include error bars and blind human ratings, not just visually selected wins. Publish only reviewed artifacts.

## Metrics

- Validity = number of outputs accepted by the strict validator and renderer / attempted generations.
- Pixel similarity = 1 − mean absolute RGB error after normalized render; foreground similarity restricts to union of non-white pixels. Both are crude reference reconstruction proxies, not semantic alignment; invalid samples count as zero in all-sample mean.
- Median/mean latency and peak GPU memory; report generation token limit and hardware.
- Complexity: output bytes, SVG token count, primitive count; measure editability separately, not inferred from validity.
- Semantic adherence: blinded rubric for object count, spatial relations, colors and style; CLIP-based metric may complement human judgments in later work.
- Diversity: independent source count, unique SVGs, near-duplicate rate and variation per prompt. Do not equate paraphrase count with new images.

Current CLI reports validity, mean reference similarity (all attempts), mean latency and mean bytes (valid outputs). More advanced metrics and statistical analyses are planned, not implemented. Quick Draw reference SVG is available from Google's original stroke-format data for a separate native-vector baseline. Do not treat Kaggle bitmap labels as detailed captions.

## Experiment record

Fill in dataset handle/version and hashes, rights review, manifest checksum, teacher/student revisions, config, exact command, package versions, GPU/driver, elapsed times, actual counts, metrics, errors, review notes and reproducible artifact path. Preserve a frozen test set once created. Never tune on it.
