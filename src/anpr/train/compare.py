"""Compare ablation runs with their baseline, from the metrics.json files.

The baseline's numbers come from the summary.json of the grid, which may have been
produced in another environment; if it is absent its row stays a TODO.

Usage: python -m anpr.train.compare --runs DIR/runs --base n640
           --grid-summary results/detector/summary.json --out DIR
"""

import argparse
import csv
import json
from pathlib import Path

from anpr.config import load_config
from anpr.train.plan import select

SPLITS = ["val", "val_tkm"]
METRICS = ["map50", "map50_95", "precision", "recall"]
ENVIRONMENT = ["gpu", "torch", "python"]


def load_results(runs: Path, names: list[str], summary: Path | None) -> dict[str, dict]:
    """Metrics of every name that has them. A run in `runs` wins over the summary."""
    found = {}
    if summary is not None and summary.exists():
        saved = json.loads(summary.read_text(encoding="utf-8"))["runs"]
        found = {name: saved[name] for name in names if name in saved}
    for name in names:
        path = runs / name / "metrics.json"
        if path.exists():
            found[name] = json.loads(path.read_text(encoding="utf-8"))
    return found


def compare(base: str, variants: list[str], results: dict[str, dict], selection: dict) -> dict:
    """One row per run, and the selected run if every run has a result."""
    metric = selection["metric"]
    reference = results[base]["metrics"]["val"][metric] if base in results else None
    rows = []
    for name in [base, *variants]:
        row: dict = {"run": name}
        if name in results:
            result = results[name]
            for split in SPLITS:
                for key in METRICS:
                    row[f"{split}_{key}"] = result["metrics"][split][key]
            if reference is not None:
                row["delta"] = result["metrics"]["val"][metric] - reference
            row.update({k: result["versions"].get(k) for k in ENVIRONMENT})
        rows.append(row)
    chosen = None
    names = [base, *variants]
    if all(name in results for name in names):
        scores = [(n, results[n]["metrics"]["val"][metric]) for n in names]
        chosen = select(scores, selection["margin"])
    return {"base": base, "selection": selection, "selected": chosen, "rows": rows}


def format_table(table: dict) -> str:
    columns = [f"{s}_{m}" for s in SPLITS for m in ("map50", "map50_95")] + ["delta"]
    lines = [f"{'run':16s}" + "".join(f"{c:>18s}" for c in columns)]
    for row in table["rows"]:
        cells = ""
        for column in columns:
            if column in row:
                sign = "+" if column == "delta" else ""
                cells += f"{row[column]:>{sign}18.3f}"
            else:
                cells += f"{'TODO':>18s}"
        lines.append(f"{row['run']:16s}{cells}")
    lines.append(f"delta: val {table['selection']['metric']} minus {table['base']}")
    for row in table["rows"]:
        if "gpu" in row:
            lines.append(f"{row['run']}: " + ", ".join(f"{k} {row[k]}" for k in ENVIRONMENT))
    lines.append(f"selected: {table['selected'] or 'TODO (a run or the baseline is missing)'}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--grid-summary", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = load_config("configs/detector.yaml")
    variants = [f"{args.base}_{v}" for v in config["ablation"]]
    results = load_results(args.runs, [args.base, *variants], args.grid_summary)
    table = compare(args.base, variants, results, config["selection"])

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "ablation.json").write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    fields = list(dict.fromkeys(key for row in table["rows"] for key in row))
    with (args.out / "ablation.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table["rows"])
    print(format_table(table))


if __name__ == "__main__":
    main()
