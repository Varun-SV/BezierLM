# Later stage: vectors traced from images by a teacher

The first dataset does not need this. It becomes interesting when icons are no longer enough, for example for detailed illustrations.
It has not been run yet, and it needs the GPU.

[Baidu Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) (MIT) turns an image into SVG. Reports put its weights at 6.7 GB in
BF16 and one user measured a peak of 8.8 GB even in 4-bit, so a 12 GB card is plausible but unproven. It runs custom code from its
repository: review that code at a fixed revision first, and use a separate environment without secrets.

```bash
python3.12 -m venv .venv-teacher
.venv-teacher/bin/pip install -e . -r research/requirements-teacher.txt
.venv-teacher/bin/bezierlm build work/images/manifest.jsonl --out work/teacher-pilot \
  --revision REVIEWED_40_CHARACTER_SHA --trust-teacher-code --limit 100
```

The manifest has one JSON object per image; see [the example](../examples/manifest.example.jsonl). `rights_reviewed: true` is your own
statement that you checked the rights. `fetch-kaggle` and `import-quickdraw` create manifests from the Kaggle bitmap mirror of Quick Draw.
`--teacher fixture` runs the same pipeline on generated images without a model.

Before mixing teacher output into training: pass it through `bezierlm.canon.canonicalize`, exclude the benchmark's held-out subjects,
and compare a run with it against a run without it.
