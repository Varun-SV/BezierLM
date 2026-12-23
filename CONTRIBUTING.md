# Contributing

Run `python -m pytest -q` before proposing a change. `tests/test_training.py` runs only when the training libraries are installed.

- **Data:** new sources go through `configs/sources.lock.json`. Only licences that allow redistribution, with credit where it is asked for.
- **SVG policy:** changes to `svg.py` or `canon.py` need tests for what must be refused: scripts, external references, malformed or huge documents.
- **Benchmark:** never edit a benchmark file that a model has been scored on. Make a new version.
- **Claims:** say what was measured, on what hardware, and keep estimates apart from measurements.
- **Never commit** weights, datasets, credentials or drawings of unclear origin.
