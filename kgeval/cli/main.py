"""kgeval CLI entrypoint.

Commands land incrementally with their subsystems: compare is live;
ingest, retrieve, perturb, dataset, ablate, and report follow.
"""

import asyncio
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

import kgeval
from kgeval.config import load_kgeval_config
from kgeval.experiments.compare import ComparisonReport, run_comparison
from kgeval.tracing import flush_traces

app = typer.Typer(
    name='kgeval',
    help='Evaluate KG-backed AI systems: graph fidelity and task '
    'performance, logged to Langfuse.',
    no_args_is_help=True,
)
console = Console()


@app.command()
def version() -> None:
    """Print the kgeval version."""
    typer.echo(kgeval.__version__)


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
