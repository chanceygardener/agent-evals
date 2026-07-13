# agent-evals (`kgeval`)

Evaluation suite for KG-backed AI systems in this workspace. Owns:

- **Langfuse integration** (`kgeval.tracing`): client lifecycle,
  spans, BAML generation logging, LLM-as-judge functions, and score
  recording — all degrade gracefully to no-ops when
  `LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY` are unset.
- **Gold-graph infrastructure**: a neutral KG schema, a YAML gold
  authoring format, and a Graphiti/Neo4j adapter.
- **Comparison metrics**: correspondence-free graph alignment
  (soft-SMATCH hill-climbing and Fused Gromov-Wasserstein via POT)
  with decomposed entity/relation/triple P/R/F1 and an
  anchor-matching safeguard.
- **Experiment CLI** (`kgeval`): ingest / compare / perturb /
  retrieve / dataset / ablate / report against any registered target
  system.
- **Observability stack**: `docker-compose.yml` runs self-hosted
  Langfuse v3 (web/worker, clickhouse, redis, minio, dedicated
  postgres).

## Quick start

```bash
docker network create agents-shared   # once, shared with sibling stacks
docker compose up -d                  # Langfuse UI at http://localhost:3000
uv sync --all-extras
uv run pytest tests/unit -q
```

Create an org/project + API keys in the Langfuse UI, put them in
`.env` (see `.env.example`).

## Evaluating a system

A system registers an entry point in group `kgeval.targets` returning
an object implementing the capability protocols in
`kgeval/targets/protocol.py` (`SupportsRun`, `SupportsIngest`,
`SupportsRetrieve`). Run the CLI from that system's venv, e.g.:

```bash
cd ../kgrisk
uv run kgeval ablate --target kgrisk-risk-analysis --dataset toy-risk
```

Detailed docs (gold-YAML authoring guide, CLI cookbook) land with the
full pipeline.
