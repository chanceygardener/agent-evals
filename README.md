# agent-evals (`kgeval`)

Evaluation suite for KG-backed AI systems in this workspace. It
answers two questions, separately and then together:

- **Intrinsic**: how faithful is an LLM-extracted knowledge graph to
  a gold reference graph? (correspondence-free alignment + decomposed
  scoring)
- **Extrinsic**: how well does a system built on that graph perform
  its downstream task? (dataset ablations across conditions)

`kgeval report` correlates the two — the research question being
whether graph fidelity predicts downstream utility. If it doesn't,
that's a finding, not a bug.

## What lives here

| area | modules |
|---|---|
| Langfuse tracing/scoring (moved out of kg-assistant) | `kgeval.tracing` — client lifecycle, spans, BAML-collector bridge, LLM judges, `intrinsic/`/`extrinsic/` score recording; all graceful no-ops when keys are unset |
| Neutral graph model | `kgeval.graphmodel` — `KGNode`/`KGEdge`/`KGraph` (epoch-ms timestamps), `CanonicalEncoder` re-embedding |
| Adapters | `kgeval.adapters.graphiti_neo4j` (Cypher over Graphiti's storage; its own embeddings are discarded), `kgeval.adapters.gold_yaml` |
| Aligners | `kgeval.align` — `smatch` (hill-climbing, soft node **and** relation labels) and `fgw` (Fused Gromov-Wasserstein via POT); both produce the same `Alignment` |
| Scoring | `kgeval.scoring` — entity/relation/triple soft P/R/F1, borderline LLM adjudication, temporal-consistency v2 stub |
| Targets | `kgeval.targets` — capability protocols + entry-point/dotted-path loading |
| Experiments | `kgeval.experiments` — compare, perturb (self-consistency), ablate, report |
| Datasets | `kgeval.datasets` — YAML definitions pushed to Langfuse |
| Observability stack | `docker-compose.yml` — self-hosted Langfuse v3 (web/worker, clickhouse, redis, minio, dedicated postgres) |

## Setup

```bash
docker network create agents-shared   # once; shared with sibling stacks
docker compose up -d                  # Langfuse UI at http://localhost:3000
uv sync --all-extras                  # align/neo4j extras pull torch/POT
uv run pytest tests/unit -q
```

First boot: create a Langfuse org/project + API keys in the UI and
put them in `.env` (see `.env.example`). Note: this stack has its own
`langfuse-postgres`; if you previously ran Langfuse inside
kg-assistant's compose, that old `langfuse` database in kg-assistant's
postgres is orphaned (harmless; drop it if you like) and keys must be
re-created here.

Sibling stacks reach Langfuse as `http://langfuse-web:3000` over the
external `agents-shared` network; host processes use
`http://localhost:3000`.

## Registering a system for evaluation

kgeval never imports the systems it evaluates. A system exposes a
factory returning an object satisfying whichever capability protocols
in `kgeval/targets/protocol.py` it supports:

- `SupportsRun` — execute the full task in a named condition
  (`run(condition, payload, session_id) -> TargetRunResult`)
- `SupportsIngest` — ingest documents (with `group_id_override`, used
  by the perturbation harness)
- `SupportsRetrieve` — answer retrieval queries in a named mode

Register it in the system's own pyproject:

```toml
[project.entry-points."kgeval.targets"]
my-system = "my_package.eval_target:build_eval_target"
```

Run the kgeval CLI **from that system's venv** (kgeval is one of its
dependencies), so the entry point resolves: `uv run kgeval targets
list`. Ad-hoc targets work without packaging via
`--target 'my_module:build_eval_target'`.

Current targets: `kg-assistant` (ingest + retrieve; see
`kg-assistant/agentctl/eval_target.py`) and `kgrisk-risk-analysis`
(run + retrieve, conditions `kg_grounded`/`vector_only`; see
`kgrisk/kgrisk/eval_target.py`).

## Authoring gold graphs

YAML per document (loader: `kgeval.adapters.gold_yaml`; example:
`fixtures/gold/toy_acme.yaml`):

```yaml
graph_id: gold__my_doc
nodes:
  - id: acme                       # short slug, referenced by edges
    label: Acme Industrial
    anchor_id: lei:5493001KJTII...  # canonical ID when one exists
  - id: covenant
    label: Leverage Covenant
edges:
  - source: acme
    target: covenant
    relation: breached
    valid_at_ms: 1743465600000     # epoch milliseconds
```

Guidance:

- **anchor_id** (LEI, ticker, URI...) is the anti-reward-hacking
  lever: an anchored gold node can only be matched by a candidate
  with the same anchor — embedding proximity alone never suffices
  (`strict_anchor=false` additionally allows exact label matches).
- **relations** are free text; alignment softens them with the
  canonical encoder, and borderline matches can be LLM-adjudicated
  (`--adjudicate`).
- optional `attrs` may carry `epistemic_status`
  (`verified|tentative|contested|false`) and `temporal_deixis`
  vocabulary (borrowed from kgloader's event taxonomy); v1 scoring
  ignores them, the v2 temporal scorer will not.

## CLI cookbook

```bash
# 1. ingest a document through a target's pipeline
uv run kgeval ingest --target kg-assistant --file doc.txt

# 2. intrinsic: score the extracted graph against gold
uv run kgeval compare --candidate <group_id> \
  --gold fixtures/gold/toy_acme.yaml --aligner smatch --run-id exp1
uv run kgeval compare --candidate <group_id> \
  --gold fixtures/gold/toy_acme.yaml --aligner fgw --run-id exp1

# 3. extraction stability, no gold needed
uv run kgeval perturb --target kg-assistant --file doc.txt --n 3

# 4. extrinsic: benchmark conditions over a dataset (from kgrisk/)
uv run kgeval dataset push --file ../agent-evals/fixtures/datasets/toy_risk_dataset.yaml
uv run kgeval ablate --target kgrisk-risk-analysis \
  --dataset toy-risk --run-id exp1

# 5. does fidelity predict task performance?
uv run kgeval report --run-id exp1
```

Joining intrinsic and extrinsic scores relies on `pair_key`:
intrinsic scores carry the candidate `group_id`; dataset items
declare `metadata.pair_key` naming the graph they exercise. The
report needs 3+ joined observations per metric pair.

The commands above use the tiny smoke fixtures in `fixtures/`; for a
richer worked example (a real gold graph plus five injected-risk
cases at three difficulty tiers) see
[kgrisk-testdata/snf](../kgrisk-testdata/snf).

## Development

```bash
uv run pytest tests/unit -q            # no services needed
KGEVAL_COMPOSE_TESTS=1 uv run pytest tests/integration -m compose
uv run ruff check . && uv run ruff format --check .
uv run baml-cli generate --from baml_src   # after editing baml_src/
```

Metric knobs (env or `.env`): `KGEVAL_TAU_NODE` / `KGEVAL_TAU_REL`
(similarity thresholds), `KGEVAL_TAU_BAND` (adjudication band),
`KGEVAL_FGW_ALPHA` (structure vs label tradeoff),
`KGEVAL_STRICT_ANCHOR`, `KGEVAL_ENCODER_MODEL`,
`KGEVAL_SMATCH_RESTARTS`.
