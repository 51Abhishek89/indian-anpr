"""Train the YOLO detector runs of configs/detector.yaml. Meant for a Colab GPU.

Stages:
  trial     2 short epochs per grid entry, to estimate the full training time
  grid      nano and small at 640 and 960
  ablation  augmentation variants of the grid winner, or of --base
  report    comparison table and the selected model

Checkpoints are copied to --drive after every epoch. Running the same command
again after a disconnect skips finished runs and resumes the interrupted one.

Usage: python -m anpr.train.detector STAGE --data data/yolo --drive DIR
       python -m anpr.train.detector ablation ... --base n640 [--variant control|no_mosaic|...]
"""

import argparse
import json
import platform
import shutil
import time
from pathlib import Path

from anpr.config import load_config
from anpr.train.plan import estimate_hours, next_action, select

CFG = load_config("configs/detector.yaml")


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def copy_safely(source: Path, target: Path) -> None:
    """Copy through a temporary name so a disconnect cannot leave half a file."""
    if source.exists():
        temporary = target.with_name(target.name + ".part")
        shutil.copyfile(source, temporary)
        temporary.replace(target)


def checkpoint_epoch(path: Path) -> int | None:
    if not path.exists():
        return None
    import torch

    # Our own checkpoint, written by this script to the owner's Drive.
    return int(torch.load(path, map_location="cpu", weights_only=False)["epoch"])


def ultralytics_setup() -> None:
    import ultralytics

    if ultralytics.__version__ != CFG["ultralytics_version"]:
        raise SystemExit(f"need ultralytics=={CFG['ultralytics_version']}")
    # No usage reporting; MLflow logging is done by this script instead.
    ultralytics.settings.update({"sync": False, "mlflow": False})


def evaluate(best: Path, data: Path, imgsz: int) -> dict:
    """Ultralytics metrics of best.pt on both validation sets."""
    from ultralytics import YOLO

    result = {}
    for name, spec in [("val", "data.yaml"), ("val_tkm", "data_tkm.yaml")]:
        box = YOLO(best).val(data=str(data / spec), imgsz=imgsz, plots=False, verbose=False).box
        result[name] = {
            "map50": float(box.map50),
            "map50_95": float(box.map),
            "precision": float(box.mp),
            "recall": float(box.mr),
        }
    return result


def log_mlflow(drive: Path, name: str, params: dict, metrics: dict) -> None:
    import os

    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    import mlflow

    mlflow.set_tracking_uri((drive / "mlruns").resolve().as_uri())
    mlflow.set_experiment("phase2-detector")
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        for split, values in metrics.items():
            mlflow.log_metrics({f"{split}_{k}": v for k, v in values.items()})


def run(name: str, model: str, imgsz: int, extra: dict, data: Path, drive: Path) -> None:
    """Train one run to completion, or continue it, then record its val metrics."""
    import torch
    from ultralytics import YOLO

    saved = drive / "runs" / name
    saved.mkdir(parents=True, exist_ok=True)
    local = Path("runs").resolve() / name  # the same path on every new Colab VM
    weights = local / "weights"
    epochs = CFG["train"]["epochs"]
    action = next_action(saved, epochs, checkpoint_epoch(saved / "last.pt"))
    print(f"== {name}: {action}", flush=True)
    if action == "skip":
        return

    if action in ("train", "resume"):

        def keep(trainer) -> None:
            for file in ("last.pt", "best.pt"):
                copy_safely(Path(trainer.wdir) / file, saved / file)
            copy_safely(Path(trainer.save_dir) / "results.csv", saved / "results.csv")

        if action == "resume":
            weights.mkdir(parents=True, exist_ok=True)
            for file in ("last.pt", "best.pt"):
                copy_safely(saved / file, weights / file)
            copy_safely(saved / "results.csv", local / "results.csv")
            yolo = YOLO(weights / "last.pt")
        else:
            yolo = YOLO(model)
        yolo.add_callback("on_model_save", keep)
        if action == "resume":
            yolo.train(resume=True)
        else:
            yolo.train(
                data=str(data / "data.yaml"),
                imgsz=imgsz,
                seed=CFG["seed"],
                project=str(local.parent),
                name=name,
                exist_ok=True,
                **CFG["train"],
                **extra,
            )
        keep(yolo.trainer)  # the final files, with the optimiser stripped
        write_json(saved / "trained.json", {"finished": True})

    metrics = evaluate(saved / "best.pt", data, imgsz)
    params = {"model": model, "imgsz": imgsz, **CFG["train"], **extra}
    log_mlflow(drive, name, params, metrics)
    write_json(
        saved / "metrics.json",
        {
            "run": name,
            "model": model,
            "imgsz": imgsz,
            "changes": extra,
            "metrics": metrics,
            "versions": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "ultralytics": CFG["ultralytics_version"],
                "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "none",
            },
        },
    )


def trial(data: Path, drive: Path) -> None:
    """Time a short run of every grid entry."""
    from ultralytics import YOLO

    out = drive / "trial.json"
    done = json.loads(out.read_text()) if out.exists() else {}
    epochs, fraction = CFG["trial"]["epochs"], CFG["trial"]["fraction"]
    for entry in CFG["grid"]:
        if entry["name"] in done:
            continue
        times: dict[str, float] = {}
        yolo = YOLO(entry["model"])
        yolo.add_callback("on_train_epoch_start", lambda _, t=times: t.update(start=time.time()))
        yolo.add_callback(
            "on_train_epoch_end", lambda _, t=times: t.update(train=time.time() - t["start"])
        )
        # Also fires once after training (final validation); keep the epoch value.
        yolo.add_callback(
            "on_model_save", lambda _, t=times: t.update(total=time.time() - t["start"])
        )
        yolo.train(
            data=str(data / "data.yaml"),
            imgsz=entry["imgsz"],
            seed=CFG["seed"],
            project=str(Path("runs").resolve() / "trial"),
            name=entry["name"],
            exist_ok=True,
            fraction=fraction,
            plots=False,
            **{**CFG["train"], "epochs": epochs, "close_mosaic": 0},
        )
        done[entry["name"]] = {
            "train_seconds": times["train"],
            "epoch_seconds": times["total"],
            "max_hours": estimate_hours(
                times["train"], times["total"], fraction, CFG["train"]["epochs"]
            ),
        }
        write_json(out, done)

    hours = {name: value["max_hours"] for name, value in done.items()}
    print("\nHours per run if it uses every epoch (early stopping can shorten it):")
    for name, value in hours.items():
        print(f"  {name}: {value:.2f}")
    print(f"  grid total: {sum(hours.values()):.2f}")
    low, high = (f(hours.values()) * len(CFG["ablation"]) for f in (min, max))
    print(
        f"  ablation ({len(CFG['ablation'])} runs, depends on the winner): {low:.2f} to {high:.2f}"
    )


def results_of(drive: Path, name: str) -> dict:
    path = drive / "runs" / name / "metrics.json"
    if not path.exists():
        raise SystemExit(f"run '{name}' has not finished")
    return json.loads(path.read_text(encoding="utf-8"))


def score(drive: Path, name: str) -> float:
    return results_of(drive, name)["metrics"]["val"][CFG["selection"]["metric"]]


def grid_winner(drive: Path) -> dict:
    runs = [(e["name"], score(drive, e["name"])) for e in CFG["grid"]]
    chosen = select(runs, CFG["selection"]["margin"])
    return next(e for e in CFG["grid"] if e["name"] == chosen)


def report(drive: Path) -> None:
    """Write summary.json: every run's val metrics and the selected model."""
    winner = grid_winner(drive)
    names = [e["name"] for e in CFG["grid"]]
    variants = [f"{winner['name']}_{v}" for v in CFG["ablation"]]
    finished = [n for n in variants if (drive / "runs" / n / "metrics.json").exists()]
    candidates = [winner["name"], *finished]
    chosen = select([(n, score(drive, n)) for n in candidates], CFG["selection"]["margin"])
    summary = {
        "selection": CFG["selection"],
        "grid_winner": winner["name"],
        "ablation_complete": len(finished) == len(variants),
        "selected": {
            "run": chosen,
            "model": winner["model"],
            "imgsz": winner["imgsz"],
        },
        "runs": {n: results_of(drive, n) for n in [*names, *finished]},
    }
    write_json(drive / "summary.json", summary)
    for name, result in summary["runs"].items():
        line = "  ".join(
            f"{split}: mAP50 {m['map50']:.3f} mAP50-95 {m['map50_95']:.3f}"
            for split, m in result["metrics"].items()
        )
        print(f"{name:16s} {line}")
    print("selected:", chosen, "" if summary["ablation_complete"] else "(ablation not finished)")


def ablation(data: Path, drive: Path, base: str | None, only: str | None) -> None:
    """Augmentation variants of one grid entry.

    Without `base` the entry is the grid winner found in `drive`, and the summary is
    rewritten. With `base` no grid result is needed, so none is read or written, and
    a `control` run (the entry unchanged) comes first, as the baseline trained in the
    same environment as the variants.
    """
    entry = (
        grid_winner(drive) if base is None else next(e for e in CFG["grid"] if e["name"] == base)
    )
    variants = CFG["ablation"] if base is None else {"control": {}, **CFG["ablation"]}
    for variant, changes in variants.items():
        if only is None or variant == only:
            name = f"{entry['name']}_{variant}"
            run(name, entry["model"], entry["imgsz"], changes, data, drive)
    if base is None:
        report(drive)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["trial", "grid", "ablation", "report"])
    parser.add_argument("--data", type=Path, required=True, help="folder from export_yolo.py")
    parser.add_argument("--drive", type=Path, required=True, help="where checkpoints are kept")
    parser.add_argument(
        "--base",
        choices=[e["name"] for e in CFG["grid"]],
        help="ablation only: use this grid entry instead of reading the grid winner",
    )
    parser.add_argument(
        "--variant", choices=["control", *CFG["ablation"]], help="ablation only: one run"
    )
    args = parser.parse_args()
    if args.variant == "control" and args.base is None:
        parser.error("--variant control needs --base")
    args.drive.mkdir(parents=True, exist_ok=True)
    data = args.data.resolve()
    if args.stage == "report":
        report(args.drive)
        return
    ultralytics_setup()
    if args.stage == "trial":
        trial(data, args.drive)
    elif args.stage == "grid":
        for entry in CFG["grid"]:
            run(entry["name"], entry["model"], entry["imgsz"], {}, data, args.drive)
        report(args.drive)
    else:
        ablation(data, args.drive, args.base, args.variant)


if __name__ == "__main__":
    main()
