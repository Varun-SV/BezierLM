# Architecture

| Module | Responsibility |
|---|---|
| `sources` | Downloads pinned npm packages and Quick Draw files, verifies hashes, writes attribution |
| `canon` | Rewrites SVG into the one form the model learns; refuses what it does not support |
| `captions` | File names to subjects, styles and prompts |
| `scenes` | Generates scenes with exact captions, and grades renderings against them |
| `dataset` | Balances, checks, deduplicates and splits; writes JSONL, summary and preview |
| `benchmark` | Creates and loads the frozen test |
| `model` | LoRA training with pause and resume, batched generation, merging |
| `evaluate` | Scores answers on the benchmark, draws contact sheets |
| `cycle` | Compares with the champion, keeps the registry, publishes |
| `doctor` | Checks a machine before a long run |
| `svg` | Safe SVG subset and the renderer |
| `data`, `teacher` | Optional raster-to-vector stage, see [TEACHER.md](TEACHER.md) |

## Decisions

**One canonical form.** `canonicalize` resolves transforms, inheritance and CSS, scales to 200x200 and rounds to integers. It is
idempotent. Rounding is not harmless for arcs: moving the end of a near-semicircle by half a unit can move its centre by nine, so
`_grid_arc` picks the integer radius that best keeps the curve and splits the arc when none does. Every icon is rendered before and
after, and dropped below 0.92 foreground similarity.

**Splits by subject, not by file.** Thirty teams drew a cat. If one cat is in the test set, all cats are. Drawings that look alike
are tied together too, whatever their names. Subjects held out by the benchmark are removed from training along with anything
that contains them: holding out "turtle" also removes "sea turtle".

**A token budget per batch.** Drawings range from 60 to 1,600 tokens. Batches hold drawings of similar length up to a fixed number of
padded tokens, so memory stays flat. Over-long drawings are dropped, never truncated.

**Loss in chunks.** The vocabulary has 151,936 entries, so scores for 4,096 tokens take 2.5 GB in float32, several times over with the
usual loss. `chunked_loss` scores 512 tokens at a time. A test checks that values and gradients match the standard loss.

**One renderer.** resvg is a self-contained wheel on Windows, Linux and macOS and is pinned exactly, so scores from different machines
are comparable.

**Safety.** Model output is untrusted. `validate` allows only static shapes, no scripts, links, images, styles or external references. It
is not an audited sandbox; run a public service in a restricted container.

## Extending

New icon set: add an entry to `configs/sources.lock.json`, run `bezierlm dataset lock` and read the diff. Licences outside the allow list
in `sources.py` are refused. New base model: set `base` in a config. Any Llama-style or Qwen-style causal model supported by the pinned
Transformers version should work, because training reaches into `model.model` and `model.lm_head`.
