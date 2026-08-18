# Source boundaries

## Recovered implementation

The recovered LoRA notebook supports:

- Unity Catalog Volume paths for reference, adapter, and generated assets;
- GPU checks;
- BLIP captioning;
- SDXL component loading;
- LoRA adapter injection;
- a custom training loop;
- MLflow parameter, metric, caption, and adapter logging;
- smoke-test inference;
- a Delta prompt library;
- seeded batch generation;
- generation metadata in Delta;
- vision-model quality scoring;
- ranked human review.

## Public refactor fixes

- client and brand names are removed;
- cost and runtime estimates are omitted because no run evidence was supplied;
- xFormers enablement is guarded rather than assumed;
- candidate score updates use `MERGE` instead of reading from and overwriting the same table;
- the stray `orderBy(None)` path is removed;
- prompts no longer claim a true transparent background from an RGB diffusion image;
- local utilities are testable without a GPU or model download.

## Reconstructed component

The user described a designer handoff that included extracting wire or line diagrams, but that code was not recovered. `creative_lora.handoff` reconstructs a simple edge-based line-art preview and manifests. It is explicitly not presented as the original algorithm or as vector-quality artwork.

## Not recovered

- original reference images and performance-selection criteria;
- captions after human correction;
- trained LoRA weights;
- MLflow run or metrics;
- generated image set and human approvals;
- production model-serving endpoint;
- original wireframe extraction code;
- measured design-time savings.

A separate recovered notebook is an exploratory game-sales and sentiment exercise and is not part of this creative pipeline.
