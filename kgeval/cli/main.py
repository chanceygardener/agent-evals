"""kgeval CLI entrypoint.

The full experiment loop: ingest -> compare/perturb (intrinsic) ->
dataset push -> ablate (extrinsic) -> report (correlation).
"""

import asyncio
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

import kgeval
from kgeval.config import load_kgeval_config
from kgeval.datasets.definitions import load_dataset_definition
from kgeval.datasets.langfuse_datasets import (
    push_dataset,
    require_langfuse_client,
)
from kgeval.experiments.ablate import AblationReport, run_ablation
from kgeval.experiments.compare import ComparisonReport, run_comparison
from kgeval.experiments.perturb import (
    SelfConsistencyReport,
    run_self_consistency,
)
from kgeval.experiments.report import RunReport, build_run_report
from kgeval.targets.loading import installed_target_names, resolve_target
from kgeval.targets.protocol import (
    SupportsIngest,
    SupportsRetrieve,
    SupportsRun,
)
from kgeval.tracing import flush_traces

app = typer.Typer(
    name='kgeval',
    help='Evaluate KG-backed AI systems: graph fidelity and task '
    'performance, logged to Langfuse.',
    no_args_is_help=True,
)
targets_app = typer.Typer(help='Inspect registered eval targets.')
app.add_typer(targets_app, name='targets')
dataset_app = typer.Typer(help='Manage Langfuse benchmark datasets.')
app.add_typer(dataset_app, name='dataset')
console = Console()


def _require_capability(target, protocol: type, capability: str):
    if not isinstance(target, protocol):
        raise typer.BadParameter(
            f'target {target.name!r} does not support {capability}'
        )
    return target


@app.command()
def version() -> None:
    """Print the kgeval version."""
    typer.echo(kgeval.__version__)


@targets_app.command(name='list')
def list_targets() -> None:
    """List entry-point targets installed in this environment."""
    names = installed_target_names()
    if not names:
        console.print(
            'no kgeval.targets entry points installed; run inside '
            "the target system's venv or use module:factory specs"
        )
        return
    for name in names:
        console.print(name)


@app.command()
def ingest(
    target: str = typer.Option(
        ..., help='entry-point name or module:factory spec'
    ),
    file: Path = typer.Option(
        ..., exists=True, dir_okay=False, help='document to ingest'
    ),
    title: str | None = typer.Option(
        None, help='document title (defaults to the file stem)'
    ),
    source_uri: str | None = typer.Option(None),
    group_id: str | None = typer.Option(
        None, help='override the target-chosen graph namespace'
    ),
) -> None:
    """Ingest one document through a target system's pipeline."""
    resolved = _require_capability(
        resolve_target(target), SupportsIngest, 'ingest'
    )
    result = asyncio.run(
        resolved.ingest_document(
            document_title=title or file.stem,
            content=file.read_text(encoding='utf-8'),
            source_uri=source_uri,
            group_id_override=group_id,
        )
    )
    console.print(f'ingested into group_id: {result.group_id}')
    if result.detail:
        console.print(result.detail)


@app.command()
def retrieve(
    target: str = typer.Option(
        ..., help='entry-point name or module:factory spec'
    ),
    query: str = typer.Option(...),
    mode: str = typer.Option(
        ..., help="target-defined retrieval mode, e.g. 'kg-grounded'"
    ),
) -> None:
    """Run one retrieval query against a target system."""
    resolved = _require_capability(
        resolve_target(target), SupportsRetrieve, 'retrieve'
    )
    result = asyncio.run(resolved.retrieve(query, mode))
    for passage in result.passages:
        # markup=False: passages legitimately contain [bracketed]
        # provenance labels that Rich would otherwise eat as tags.
        console.print(passage, markup=False)
    console.print(f'({len(result.passages)} passages, {result.latency_ms} ms)')


@app.command()
def perturb(
    target: str = typer.Option(
        ..., help='entry-point name or module:factory spec'
    ),
    file: Path = typer.Option(..., exists=True, dir_okay=False),
    title: str | None = typer.Option(None),
    n: int = typer.Option(3, min=2, help='number of re-ingestions'),
    aligner: str = typer.Option('smatch'),
    run_id: str | None = typer.Option(None),
) -> None:
    """Measure extraction self-consistency by repeated ingestion."""
    resolved = _require_capability(
        resolve_target(target), SupportsIngest, 'ingest'
    )
    report = asyncio.run(
        run_self_consistency(
            resolved,
            document_title=title or file.stem,
            content=file.read_text(encoding='utf-8'),
            n=n,
            aligner_name=aligner,
            experiment_run_id=run_id,
        )
    )
    _print_self_consistency(report)
    flush_traces()


def _print_self_consistency(report: SelfConsistencyReport) -> None:
    table = Table(
        title=(
            f'self-consistency: {report.document_title!r} ({report.runs} runs)'
        )
    )
    table.add_column('metric')
    table.add_column('mean', justify='right')
    table.add_column('std', justify='right')
    table.add_column('min', justify='right')
    for name, metric in sorted(report.metrics.items()):
        table.add_row(
            name,
            f'{metric.mean:.3f}',
            f'{metric.std:.3f}',
            f'{metric.minimum:.3f}',
        )
    console.print(table)
    console.print(
        'graph namespaces (for inspection/cleanup): '
        + ', '.join(report.group_ids)
    )


@app.command()
def compare(
    candidate: str = typer.Option(
        ..., help='group_id of the extracted (candidate) graph'
    ),
    gold: Path = typer.Option(
        ..., exists=True, dir_okay=False, help='gold-graph YAML path'
    ),
    aligner: str = typer.Option(
        'smatch', help='alignment backend: smatch or fgw'
    ),
    tau_node: float | None = typer.Option(
        None, help='node-similarity threshold override'
    ),
    tau_rel: float | None = typer.Option(
        None, help='relation-similarity threshold override'
    ),
    fgw_alpha: float | None = typer.Option(
        None, help='FGW structure/feature tradeoff override'
    ),
    adjudicate: bool = typer.Option(
        False,
        help='LLM-adjudicate borderline relation matches '
        '(requires the judge endpoint)',
    ),
    run_id: str | None = typer.Option(
        None, help='experiment run id stamped into Langfuse scores'
    ),
) -> None:
    """Score a candidate graph against a gold reference graph."""
    config = load_kgeval_config()
    overrides = {
        name: value
        for name, value in {
            'tau_node': tau_node,
            'tau_rel': tau_rel,
            'fgw_alpha': fgw_alpha,
        }.items()
        if value is not None
    }
    if overrides:
        config = config.model_copy(update=overrides)
    adjudicate_fn = None
    if adjudicate:
        from kgeval.scoring.adjudication import baml_adjudicator

        adjudicate_fn = baml_adjudicator()
    report = asyncio.run(
        run_comparison(
            candidate,
            gold,
            aligner,
            config=config,
            adjudicate_fn=adjudicate_fn,
            experiment_run_id=run_id,
        )
    )
    _print_comparison(report)
    flush_traces()


def _print_comparison(report: ComparisonReport) -> None:
    table = Table(
        title=(
            f'{report.candidate_graph_id} vs {report.gold_graph_id} '
            f'({report.aligner_name})'
        )
    )
    table.add_column('metric')
    table.add_column('precision', justify='right')
    table.add_column('recall', justify='right')
    table.add_column('f1', justify='right')
    for family in ('entity', 'relation', 'triple'):
        scores = getattr(report.scores, family)
        table.add_row(
            family,
            f'{scores.precision:.3f}',
            f'{scores.recall:.3f}',
            f'{scores.f1:.3f}',
        )
    console.print(table)
    console.print(
        f'nodes mapped {report.scores.mapped_nodes}'
        f'/{report.scores.candidate_nodes} candidate'
        f' ({report.scores.gold_nodes} gold); '
        f'edges mapped {report.scores.mapped_edges}'
        f'/{report.scores.candidate_edges} candidate'
        f' ({report.scores.gold_edges} gold)'
    )


@dataset_app.command(name='push')
def dataset_push(
    file: Path = typer.Option(
        ..., exists=True, dir_okay=False, help='dataset YAML path'
    ),
) -> None:
    """Push a dataset definition to Langfuse."""
    definition = load_dataset_definition(file)
    push_dataset(definition)
    console.print(
        f'pushed dataset {definition.name!r} ({len(definition.items)} items)'
    )


@dataset_app.command(name='list')
def dataset_list() -> None:
    """List datasets known to Langfuse."""
    client = require_langfuse_client()
    response = client.api.datasets.list(page=1, limit=50)
    for dataset in response.data:
        console.print(
            f'{dataset.name}  ({dataset.description or "no description"})'
        )


@app.command()
def ablate(
    target: str = typer.Option(
        ..., help='entry-point name or module:factory spec'
    ),
    dataset: str = typer.Option(..., help='Langfuse dataset name'),
    conditions: str = typer.Option(
        None,
        help='comma-separated condition names '
        '(default: all the target declares)',
    ),
    run_id: str = typer.Option(
        ..., help='experiment run id joining ablate and report'
    ),
) -> None:
    """Benchmark every condition of a target over a dataset."""
    resolved = _require_capability(resolve_target(target), SupportsRun, 'run')
    condition_names = (
        [name.strip() for name in conditions.split(',')]
        if conditions
        else list(resolved.conditions)
    )
    report = asyncio.run(
        run_ablation(resolved, dataset, condition_names, run_id)
    )
    _print_ablation(report)
    flush_traces()


def _print_ablation(report: AblationReport) -> None:
    metric_names = sorted(
        {
            name
            for condition in report.conditions
            for name in condition.mean_scores
        }
    )
    table = Table(
        title=(
            f'ablation {report.experiment_run_id!r} '
            f'on {report.dataset_name!r} (means)'
        )
    )
    table.add_column('metric')
    for condition in report.conditions:
        table.add_column(condition.condition, justify='right')
    if report.deltas:
        table.add_column('delta', justify='right')
    for name in metric_names:
        row = [name] + [
            f'{condition.mean_scores.get(name, float("nan")):.3f}'
            for condition in report.conditions
        ]
        if report.deltas:
            row.append(f'{report.deltas.get(name, float("nan")):+.3f}')
        table.add_row(*row)
    console.print(table)


@app.command()
def report(
    run_id: str = typer.Option(
        ..., help='experiment run id used in compare/perturb/ablate'
    ),
) -> None:
    """Correlate intrinsic and extrinsic scores for one run."""
    _print_run_report(build_run_report(run_id))


def _print_run_report(run_report: RunReport) -> None:
    for title, means in (
        ('intrinsic means', run_report.intrinsic_means),
        ('extrinsic means', run_report.extrinsic_means),
    ):
        if not means:
            console.print(f'{title}: (none)')
            continue
        table = Table(title=f'{title} ({run_report.experiment_run_id})')
        table.add_column('metric')
        table.add_column('mean', justify='right')
        for name, value in means.items():
            table.add_row(name, f'{value:.3f}')
        console.print(table)
    if not run_report.correlations:
        console.print(
            'no intrinsic/extrinsic pairs shared enough pair_keys '
            'to correlate (need 3+ joined observations)'
        )
        return
    table = Table(title='intrinsic vs extrinsic correlation')
    table.add_column('intrinsic')
    table.add_column('extrinsic')
    table.add_column('pearson', justify='right')
    table.add_column('spearman', justify='right')
    table.add_column('n', justify='right')
    for row in run_report.correlations:
        table.add_row(
            row.intrinsic_metric,
            row.extrinsic_metric,
            f'{row.pearson:+.3f}',
            f'{row.spearman:+.3f}',
            str(row.observations),
        )
    console.print(table)
