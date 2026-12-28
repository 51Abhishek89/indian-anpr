"""Compare ablation runs with a control trained in the same environment.

The control is the base configuration, rerun next to the variants. The grid's own
result for the base (summary.json, possibly another environment) is shown for
reference only: it gets no delta and takes no part in the selection.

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


def load_results(runs: Path, names: list[str]) -> dict[str, dict]:
    """metrics.json of every run in `runs` that finished."""
    paths = {name: runs / name / "metrics.json" for name in names}
    return {n: json.loads(p.read_text(encoding="utf-8")) for n, p in paths.items() if p.exists()}


def load_reference(summary: Path | None, base: str) -> dict | None:
    if summary is None or not summary.exists():
        return None
    return json.loads(summary.read_text(encoding="utf-8"))["runs"].get(base)


def _row(name: str, result: dict | None) -> dict:
    row: dict = {"run": name}
    if result is not None:
        for split in SPLITS:
            for key in METRICS:
                row[f"{split}_{key}"] = result["metrics"][split][key]
        row.update({k: result["versions"].get(k) for k in ENVIRONMENT})
    return row


def compare(
    control: str,
    variants: list[str],
    results: dict[str, dict],
    reference: tuple[str, dict | None],
    selection: dict,
) -> dict:
    """One row per run, and the selected run if the control and all variants finished."""
    metric = selection["metric"]
    scores = {name: result["metrics"]["val"][metric] for name, result in results.items()}
    rows = [_row(*reference)]
    for name in [control, *variants]:
        row = _row(name, results.get(name))
        if name in scores and control in scores:
            row["delta"] = scores[name] - scores[control]
        rows.append(row)
    chosen = None
    names = [control, *variants]
    if all(name in scores for name in names):
        chosen = select([(n, scores[n]) for n in names], selection["margin"])
    return {"control": control, "selection": selection, "selected": chosen, "rows": rows}


def format_table(table: dict) -> str:
    columns = [f"{s}_{m}" for s in SPLITS for m in ("map50", "map50_95")] + ["delta"]
    lines = [f"{'run':30s}" + "".join(f"{c:>18s}" for c in columns)]
    for row in table["rows"]:
        cells = ""
        reference = row is table["rows"][0]
        for column in columns:
            if column in row:
                sign = "+" if column == "delta" else ""
                cells += f"{row[column]:>{sign}18.3f}"
            else:
                cells += f"{'-' if reference and column == 'delta' else 'TODO':>18s}"
        lines.append(f"{row['run']:30s}{cells}")
    lines.append(f"delta: val {table['selection']['metric']} minus {table['control']}")
    for row in table["rows"]:
        if "gpu" in row:
            lines.append(f"{row['run']}: " + ", ".join(f"{k} {row[k]}" for k in ENVIRONMENT))
    lines.append(f"selected: {table['selected'] or 'TODO (the control or a variant is missing)'}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--grid-summary", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = load_config("configs/detector.yaml")
    control = f"{args.base}_control"
    variants = [f"{args.base}_{v}" for v in config["ablation"]]
    results = load_results(args.runs, [control, *variants])
    reference = (f"{args.base}_grid (reference)", load_reference(args.grid_summary, args.base))
    table = compare(control, variants, results, reference, config["selection"])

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
