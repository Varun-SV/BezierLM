# Research protocol

**Question.** How well can a model of 1.5 to 2.5 billion parameters learn to draw recognisable, editable SVG on one consumer GPU, from
openly licensed vectors only?

## Stages

1. **CPU acceptance (done).** Tests pass, dataset v1 is built and audited, the full path trains, pauses, resumes, evaluates and rejects on a tiny model.
2. **Smoke run.** Forty steps on the real GPU. Accept if the loss falls, memory has headroom and a drawing can be generated.
3. **Bake-off.** Two base models, 12,000 examples and one epoch each. The gate decides.
4. **Full run.** The winner on all data with early stopping.
5. **Cycles.** One change at a time against the champion.

## Benchmark v1

| Suite | Prompts | Score per prompt |
|---|---|---|
| unseen | 80 subjects removed from training | 1 / rank of the right caption according to SigLIP2, among all 80 |
| seen | 60 common subjects, wording not used in training | the same, among 60 |
| scenes | 120 with counts, colours and layout | share of exact checks passed |
| freeform | 40 open requests | the same as unseen, among 40 |

An unusable SVG scores 0, and usable means inside our safe subset: filters, gradients styled with CSS and embedded text do not count. The overall
score is the plain mean of the four suites.

**Ceiling.** The benchmark's own drawings score 0.98 on unseen, 0.98 on seen and 1.00 on scenes, so SigLIP2 recognises good icons reliably. Freeform has
no reference drawings. Repeat this with `bezierlm evaluate --reference --out outputs/reference`.

**Promotion.** Prompts are resampled within suites 4,000 times. The 95% interval of the paired difference must lie above zero, against the base
model and against the champion. Valid SVG may fall by at most one point and no suite by more than 0.05.

## Rules

- Never train on, tune the prompt for, or edit the benchmark after its first use. Repeated selection on 300 prompts still overfits slowly: plan a
  v2 after about ten promotions.
- Record every run, including failures. `bezierlm cycle` does this.
- For a claim in public, repeat the winner with three seeds, and have people compare drawings without knowing which model made them.
- Say what was measured on which hardware, and keep estimates apart from measurements.

## Ideas for the next versions, in order

1. **Better captions.** A local vision model describes each drawing, once the GPU is free. Likely the largest gain, because file names say little.
2. **Several candidates, best one kept** by SigLIP2 at generation time. No training needed.
3. **Preference tuning** (DPO), using pairs ranked by rendering checks and SigLIP2.
4. **Richer drawings:** gradients, then illustrations traced by a teacher.
