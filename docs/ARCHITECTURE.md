# Architecture and design decisions

## Stages

1. **Reference preparation** — scan a governed volume, verify image modes and dimensions, generate captions, and preserve manual overrides.
2. **LoRA training** — freeze the SDXL base components, train a small attention adapter, and log the run and adapter files to MLflow.
3. **Prompt materialization** — create stable prompt IDs from theme, treatment, state, framing, and negative-prompt dimensions.
4. **Generation** — save every image with its seed, adapter run, prompt ID, and inference settings.
5. **Quality review** — parse structured scores, compute a bounded total, and update the generation table with Delta `MERGE`.
6. **Design handoff** — copy approved candidates and produce manifests, a contact sheet, and edge-based line-art previews.

## Why LoRA

The recovered project used LoRA because a small adapter can capture a narrow asset style without retraining or distributing a full foundation model. The public repository demonstrates that pattern but does not claim the recovered training run was reproduced here.

## Why materialize prompts

A Delta prompt table makes creative exploration reproducible. A designer can compare outputs by theme, treatment, state, seed, or adapter version instead of relying on untracked prompt text.

## Why keep human review

The vision score removes obvious failures; it does not decide what ships. Final selection remains a design decision, with the model score treated as queue prioritization rather than truth.
