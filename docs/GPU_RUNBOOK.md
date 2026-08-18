# GPU runbook

The training notebook is source-derived and intentionally not executed in CI.

Before a real run:

1. choose a single-node Databricks ML GPU cluster with enough memory for the selected resolution;
2. install the optional `train` and `databricks` dependencies in a clean session;
3. confirm the base-model terms and workspace access;
4. begin with a tiny smoke run and one generated sample;
5. inspect GPU memory, loss, captions, and sample quality before increasing steps;
6. preserve the MLflow run ID and adapter path in every generation record;
7. run the quality stage on a copy or use `MERGE`—never overwrite a Delta table while reading from the same table;
8. retain a human review gate.

Dependency APIs for Diffusers, PEFT, Accelerate, and Databricks runtimes change. Revalidate imports and adapter-save behavior in the target runtime rather than assuming a historical notebook remains executable unchanged.
