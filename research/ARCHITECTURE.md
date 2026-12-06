# Architecture

## Boundaries

`bezierlm.data` is the ingestion/orchestration layer; its JSONL manifest is the extensibility contract. `bezierlm.teacher` provides `identity` and `convert(path,row)`; replacing the teacher does not change data schema or training. `bezierlm.svg` enforces a deliberately narrow static SVG policy and renders only accepted documents. `bezierlm.model` provides masked completion training, inference and evaluation. The CLI connects them; dependencies for teacher and student are isolated.

```mermaid
sequenceDiagram
 participant C as CLI
 participant D as Dataset factory
 participant T as Teacher
 participant V as SVG quality gate
 participant S as SQLite
 C->>D: manifests + immutable policy
 D->>S: check exact job key
 D->>T: image and label metadata
 T-->>D: raw SVG output
 D->>V: extract, validate, render, compare
 V-->>D: scores / error
 D->>S: commit status and provenance
 D-->>C: split JSONL and summary
```

## Contracts

Manifest `image` must be a relative image path below the manifest folder. The source ID describes the original asset; licensing and attribution are mandatory. Class labels alone may not describe layout, color or exact shapes. Use human-reviewed detailed captions for complex graphics. Multiple prompts derived from the same source remain in the same split. A job key includes normalized image pixels and manifest record; its policy includes teacher identity, threshold and paraphrase. Only one writer per run is supported. Failed jobs may be retried. Do not edit prior input manifests in-place when reporting an experiment.

Quality policy: exact one complete SVG, bounded length/tree depth/node count, approved static tags and attributes, local gradient references only, real vector drawing primitives, valid viewBox, no script/foreignObject/image/href/style/animation/DOCTYPE. Rendering and foreground-sensitive pixel similarity filter gross failures. This is not an audited browser security sandbox; process untrusted inputs in a restricted container, not a service with network/secrets. CairoSVG does not cover the entire SVG specification. SVG optimization, perceptual near-duplicate detection, and learned captioning are future enhancements.

## Scaling

Start with one writer and one GPU worker; retain SQLite audit as the durable job store. The current export and training paths materialize data in memory, so this prototype is appropriate for bounded pilots, not millions of records. Future workers can lease jobs from a centralized queue and export streaming Parquet shards. For multiple concurrent runs use different directories and perform a global dedup/group split before merging. Use content-addressed files and pinned revisions. Track raw-source hash, teacher revision, prompt template version, SVG hash, quality policy and dataset split. Do not multiply training rows without recording the independent source count.

## Hardware

Target: dual 12GB consumer/workstation Ampere GPUs, Linux/WSL2, initially single-GPU teacher/student jobs. BF16 teacher memory needs empirical measurement. QLoRA student uses one CUDA device; use CUDA_VISIBLE_DEVICES to select it. Disk caches and outputs are excluded from Git. No cloud service or API key is needed for generation/training.
