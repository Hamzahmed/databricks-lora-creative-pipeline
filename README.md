# Databricks LoRA Creative Asset Pipeline

A GPU-oriented Databricks workflow for adapting a foundation image model to an existing visual language, generating structured asset variations, filtering obvious failures, and handing the best candidates to designers with traceable prompts and metadata.

The original project used a small set of high-performing game-asset references to fine-tune an SDXL LoRA. The public version replaces those images and brand details with synthetic reward-chest examples.

## Workflow

```mermaid
flowchart LR
    A[Reference assets] --> B[BLIP captions]
    B --> C[SDXL LoRA fine-tuning]
    C --> D[MLflow run and adapter weights]
    D --> E[Delta prompt library]
    E --> F[Batch generation]
    F --> G[Vision quality scoring]
    G --> H[Human review queue]
    H --> I[Design handoff]
    I --> J[Approved assets + line-art previews + manifest]
```

## What it demonstrates

- reference-image discovery in Unity Catalog Volumes;
- automatic caption generation with manual override support;
- SDXL LoRA adaptation using Diffusers, PEFT, and Accelerate;
- GPU-conscious training configuration;
- MLflow parameter, metric, artifact, and adapter tracking;
- deterministic prompt-library construction in Delta;
- batch generation with seed and LoRA-scale provenance;
- structured vision-model quality scoring;
- safe score updates through Delta `MERGE` rather than self-overwrite;
- human-review ranking and thresholding;
- designer handoff with copied assets, JSON/CSV manifests, contact sheets, and line-art previews.

## Run the local demo

The local demo does **not** train or download an image model. It creates synthetic placeholder assets, builds a prompt library, ranks deterministic review scores, and exports a complete design-handoff folder.

```bash
python -m pip install -e '.[dev]'
creative-lora-demo
pytest
```

Outputs are written under `local-output/`.

## Databricks notebooks

1. [`01_prepare_reference_images.py`](notebooks/01_prepare_reference_images.py)
2. [`02_train_sdxl_lora.py`](notebooks/02_train_sdxl_lora.py)
3. [`03_generate_review_and_handoff.py`](notebooks/03_generate_review_and_handoff.py)

The GPU path is intentionally outside CI. It should be smoke-tested in the target Databricks ML runtime before being described as deployable without modification.

## Repository layout

```text
src/creative_lora/     prompt, score, and design-handoff utilities
notebooks/              Databricks preparation, training, generation, and review
sample_data/            generic prompt dimensions
scripts/                local demonstration and placeholder-asset generation
tests/                  deterministic tests
docs/                   architecture, GPU notes, and source boundaries
```

## About the line-art step

The original wireframe/line-art extraction component was not present in the recovered files. The public `handoff.py` helper is a clearly documented reconstruction based on the intended designer workflow. It creates an edge-based line-art preview, not production vector artwork.

## Source boundary

The recovered notebook supports the LoRA, MLflow, prompt-library, generation, vision-scoring, and human-review architecture. It does not include the original reference images, generated assets, adapter weights, MLflow run, review decisions, production endpoint, or wireframe extractor. No generation-quality, cost, runtime, or design-time-saved claims are invented.
