"""kgeval CLI entrypoint.

Commands are added incrementally as their subsystems land: compare,
perturb, ingest, retrieve, dataset, ablate, report, targets.
"""

import typer

import kgeval

app = typer.Typer(
    name='kgeval',
    help='Evaluate KG-backed AI systems: graph fidelity and task '
    'performance, logged to Langfuse.',
    no_args_is_help=True,
)


@app.command()
def version() -> None:
    """Print the kgeval version."""
    typer.echo(kgeval.__version__)
