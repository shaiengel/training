"""Upload WER results (per training step) to Weights & Biases.

Input is an .xlsx / .csv / .txt file made of blocks like:

    2000
    file_id    wer
    151849     0.2378
    ...
    total      0.1093
    total-il   0.0878

A block starts with a row holding only the training step. Rows of "<id> <wer>" follow
until the next step row. Blank rows and the "file_id wer" header are ignored.

Usage:
    python wer_to_wandb.py results.xlsx --project whisper-ivrit-talmud-large-v3-turbo_1 --name wer-results
"""

import argparse
import csv
import re
from pathlib import Path

import wandb

TOTAL_KEYS = ["total", "total-il", "total-non-il"]


def read_rows(path: Path) -> list[list[str]]:
    """Return rows as lists of non-empty cell strings, whatever the file format."""
    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xlsm"):
        from openpyxl import load_workbook

        ws = load_workbook(path, data_only=True).active
        raw = ws.iter_rows(values_only=True)
    elif suffix == ".csv":
        with open(path, newline="", encoding="utf-8-sig") as f:
            raw = list(csv.reader(f))
    else:
        with open(path, encoding="utf-8-sig") as f:
            raw = [re.split(r"[\t ,]+", line.strip()) for line in f]
    rows = []
    for row in raw:
        cells = [str(c).strip() for c in row if c is not None and str(c).strip() != ""]
        if cells:
            rows.append(cells)
    return rows


def parse_results(path: Path) -> dict[int, dict[str, float]]:
    """Return {step: {file_id_or_total_name: wer}}."""
    results: dict[int, dict[str, float]] = {}
    step = None
    for cells in read_rows(path):
        if len(cells) == 1 and re.fullmatch(r"\d+(\.0+)?", cells[0]):
            step = int(float(cells[0]))
            results[step] = {}
        elif len(cells) >= 2 and step is not None and cells[0].lower() != "file_id":
            try:
                results[step][cells[0]] = float(cells[1])
            except ValueError:
                pass  # not a data row
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file", type=Path, help="results file (.xlsx/.csv/.txt)")
    p.add_argument("--project", default="whisper-ivrit-talmud-large-v3-turbo_1")
    p.add_argument("--name", default="wer-results")
    p.add_argument("--entity", default=None, help="wandb entity/team (default: your default entity)")
    args = p.parse_args()

    results = parse_results(args.file)
    if not results:
        raise SystemExit(f"No results found in {args.file}")
    steps = sorted(results)

    # Keys: totals first (in fixed order), then every other id (sorted).
    all_keys = {k for r in results.values() for k in r}
    totals = [k for k in TOTAL_KEYS if k in all_keys]
    ids = sorted(all_keys - set(totals))

    run = wandb.init(project=args.project, name=args.name, entity=args.entity, job_type="wer-results")

    # All charts (totals and per-id) go in the "wer/" section.
    run.define_metric("step")
    run.define_metric("wer/*", step_metric="step")

    # One native wandb line chart per total and per id.
    for step in steps:
        run.log({"step": step, **{f"wer/{k}": results[step][k] for k in totals + ids if k in results[step]}})

    print(f"Logged {len(steps)} steps ({steps[0]}..{steps[-1]}), {len(totals)} totals, {len(ids)} ids")
    print(run.url)
    run.finish()


if __name__ == "__main__":
    main()
