"""ResumeBench CLI."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from resume_bench.settings import settings

app = typer.Typer(
    name="resume-bench",
    help="ResumeBench - benchmark for structured resume extraction",
    no_args_is_help=True,
)
console = Console()


@app.command()
def download(
    split: str = typer.Option("all", help="Split to download: mini, test, all"),
    revision: str = typer.Option("main", help="Dataset revision tag"),
):
    """Download the benchmark dataset from HuggingFace."""
    from resume_bench.dataset.loader import download_dataset

    console.print(f"Downloading split={split}, revision={revision}...")
    path = download_dataset(split=split, revision=revision)
    console.print(f"Dataset downloaded to {path}")


@app.command()
def status():
    """Show dataset status and counts."""
    from resume_bench.dataset.loader import get_dataset_status

    info = get_dataset_status()

    table = Table(title="Dataset Status")
    table.add_column("Split")
    table.add_column("Count", justify="right")
    table.add_column("Path")

    for split_name, split_info in info.items():
        table.add_row(split_name, str(split_info["count"]), str(split_info["path"]))

    console.print(table)


@app.command()
def providers():
    """List available pipelines and providers."""
    from resume_bench.providers.pipelines import PIPELINES

    table = Table(title="Available Pipelines")
    table.add_column("Pipeline")
    table.add_column("Provider")
    table.add_column("Input Mode")
    table.add_column("Notes")

    for spec in PIPELINES:
        table.add_row(
            spec.pipeline_name,
            spec.provider_name,
            spec.input_mode.value,
            spec.notes or "",
        )

    console.print(table)


@app.command()
def run(
    pipelines: list[str] = typer.Argument(..., help="Pipeline names to run"),
    split: str = typer.Option("test", help="Dataset split to run on"),
    limit: int | None = typer.Option(None, help="Max resumes to process"),
    concurrency: int = typer.Option(4, help="Max concurrent extractions"),
    no_cache: bool = typer.Option(False, "--no-cache", help="Ignore cached results"),
):
    """Run extraction pipelines on the dataset."""
    from resume_bench.runner.runner import run_pipelines

    console.print(f"Running {len(pipelines)} pipeline(s) on {split} split...")

    results = run_pipelines(
        pipeline_names=pipelines,
        split=split,
        limit=limit,
        concurrency=concurrency,
        use_cache=not no_cache,
    )

    for name, stats in results.items():
        console.print(f"  {name}: {stats['extracted']} extracted, {stats['cached']} cached, {stats['errors']} errors")


@app.command()
def grade(
    pipelines: list[str] = typer.Argument(..., help="Pipeline names to grade"),
    split: str = typer.Option("test", help="Dataset split"),
    gate: float = typer.Option(1.0, "--gate", help="Identity gate threshold"),
):
    """Grade extraction results against ground truth."""
    from resume_bench.grading.grader import grade_pipelines_strict

    console.print(f"Grading {len(pipelines)} pipeline(s) [gate={gate}]...")

    reports = grade_pipelines_strict(
        pipeline_names=pipelines,
        split=split,
        gate=gate,
    )

    for name, report in reports.items():
        console.print(f"\n[bold]{name}[/bold]")
        console.print(f"  Macro F1:  {report['macro_f1']:.4f}")
        console.print(
            f"  Units:     {report['total_units']['correct']}"
            f" / {report['total_units']['expected']} expected"
            f" / {report['total_units']['predicted']} predicted"
        )
        console.print(f"  Completed: {report['completed']} / {report['total_resumes']}")


@app.command()
def leaderboard(
    split: str = typer.Option("test", help="Dataset split"),
):
    """Show the ResumeBench leaderboard."""
    output_dir = settings.output_dir
    rows: list[tuple[str, float, int]] = []

    for pipeline_dir in sorted(output_dir.iterdir()):
        grades_dir = pipeline_dir / split / "grades"
        if not grades_dir.exists():
            continue

        f1s: list[float] = []
        for grade_path in grades_dir.glob("*.grade.json"):
            with open(grade_path) as f:
                data = json.load(f)
            f1s.append(data.get("f1", 0.0))

        if f1s:
            macro_f1 = sum(f1s) / len(f1s)
            rows.append((pipeline_dir.name, macro_f1, len(f1s)))

    if not rows:
        console.print("[yellow]No grades found. Run 'grade' first.[/yellow]")
        return

    rows.sort(key=lambda r: r[1], reverse=True)

    table = Table(title=f"ResumeBench Leaderboard ({split})")
    table.add_column("Rank", justify="right")
    table.add_column("Pipeline")
    table.add_column("Macro F1", justify="right")
    table.add_column("Resumes", justify="right")

    for i, (name, f1, count) in enumerate(rows, 1):
        table.add_row(str(i), name, f"{f1:.4f}", str(count))

    console.print(table)


@app.command()
def grade_file(
    predictions_path: Path = typer.Argument(..., help="JSONL file with predictions"),
    split: str = typer.Option("test", help="Dataset split for ground truth"),
    gate: float = typer.Option(1.0, "--gate", help="Identity gate threshold"),
):
    """Grade a predictions JSONL file against ground truth.

    Each line should be: {"resume_id": "...", "prediction": {...}}
    """
    from resume_bench.dataset.loader import load_split
    from resume_bench.grading.grader import _parse_output, check_label_version, grade_single_strict
    from resume_bench.schema.sections import SECTIONS

    cases = load_split(split)
    gt_by_id = {c.resume_id: c.ground_truth for c in cases}
    warning = check_label_version(cases)
    if warning:
        console.print(f"[yellow]Warning: {warning}[/yellow]")

    predictions = {}

    raw = Path(predictions_path).read_bytes()
    text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8")
    for line in text.split("\n"):  # only a newline ends a record (JSON strings may hold U+2028 / U+2029)
        line = line.strip().lstrip("\ufeff").strip()  # a byte-order mark is never JSON (also mid-file)
        if not line:
            continue

        try:
            record = json.loads(line)
        except ValueError:
            console.print("  [yellow]Skipping a line that is not JSON[/yellow]")
            continue
        if not isinstance(record, dict) or not isinstance(record.get("resume_id"), str):
            console.print("  [yellow]Skipping a line that is not an object with a text resume_id[/yellow]")
            continue
        rid = record["resume_id"]
        # a bare record: its sections (and layout) are the prediction, as an `output` object is in `grade`
        sections = {k: v for k, v in record.items() if k in {s.name for s in SECTIONS} | {"layout"}}
        if record.get("error"):  # a failed run: scored 0 and not graded, as in `grade`
            pred = None
        elif (
            record.get("prediction") is not None
            or record.get("output") is not None
            or record.get("raw_output") is not None
        ):
            # grade-file's own `prediction` when it parses to an object; otherwise the result record,
            # read exactly as `grade` reads it
            pred = record.get("prediction")  # an object as is (an empty one is an empty prediction)
            if isinstance(pred, str):
                try:
                    pred = json.loads(pred)
                except ValueError:
                    pred = None
            if not isinstance(pred, dict):
                pred = None
            if pred is None and (record.get("output") is not None or record.get("raw_output") is not None):
                pred = _parse_output(record)
        elif sections:  # a bare record: its sections are the prediction
            pred = sections
        else:  # only null wrappers: a failed run
            pred = None
        if rid in predictions:
            console.print(f"  [yellow]{rid} appears more than once: the last usable line is graded[/yellow]")
            if pred is None and predictions[rid] is not None:
                continue  # a later failed line does not replace a usable prediction
        predictions[rid] = pred  # None: malformed, scored 0 and not counted as graded

    if not set(predictions) & set(gt_by_id):
        console.print("[red]No predictions matched any ground truth resume IDs.[/red]")
        return

    results: list[dict] = []

    for rid, gt in gt_by_id.items():
        pred = predictions.get(rid)
        if pred is None:  # missing: scored 0 against the label and kept in the mean, as in `grade`
            console.print(f"  [yellow]Missing or malformed prediction for {rid} (scored 0)[/yellow]")
        result = grade_single_strict(gt, pred if pred is not None else {}, gate=gate)
        if pred is None:  # a failed run scores 0 even when the label has no scored units, as in `grade`
            for key in ("f1", "precision", "recall", "micro_f1", "micro_precision", "micro_recall"):
                result[key] = 0.0
        result["resume_id"] = rid
        result["completed"] = pred is not None
        results.append(result)

    if not results:
        console.print("[red]No ground truth resumes in this split.[/red]")
        return

    resume_f1s = [r["f1"] for r in results]
    macro_f1 = sum(resume_f1s) / len(resume_f1s)

    total_correct = sum(r["correct"] for r in results)
    total_expected = sum(r["expected"] for r in results)
    total_predicted = sum(r["predicted"] for r in results)

    table = Table(title=f"ResumeBench Results ({len(results)} resumes)")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")

    table.add_row("Macro F1", f"{macro_f1:.4f}")
    table.add_row("Units Correct", str(total_correct))
    table.add_row("Units Expected", str(total_expected))
    table.add_row("Units Predicted", str(total_predicted))
    table.add_row("Resumes Graded", f"{sum(1 for r in results if r['completed'])} / {len(gt_by_id)} (missing score 0)")

    console.print(table)


@app.command()
def report(
    split: str = typer.Option("test", help="Dataset split"),
    pipelines: list[str] | None = typer.Option(None, help="Filter to specific pipelines"),
):
    """Generate leaderboard report from graded results."""
    console.print("[yellow]Report generation uses 'leaderboard' command.[/yellow]")
    leaderboard(split=split)


@app.command()
def validate(
    dataset_path: Path = typer.Argument(..., help="Path to dataset JSONL file"),
):
    """Validate a dataset file against the resume schema."""
    from resume_bench.dataset.validate import validate_dataset

    errors = validate_dataset(dataset_path)

    if errors:
        console.print(f"[red]Validation failed with {len(errors)} errors:[/red]")
        for err in errors[:10]:
            console.print(f"  {err}")
    else:
        console.print("[green]Validation passed![/green]")


if __name__ == "__main__":
    app()
