"""Decisions of the training runner that need no GPU: what to run, resume or pick."""

from pathlib import Path


def next_action(run_dir: Path, epochs: int, checkpoint_epoch: int | None) -> str:
    """What to do with a run, judged from the files saved on Drive.

    `checkpoint_epoch` is the zero-based epoch stored in last.pt, if it exists. A
    finished checkpoint has it set to -1 and cannot be resumed.
    """
    if (run_dir / "metrics.json").exists():
        return "skip"
    if (run_dir / "trained.json").exists():
        return "evaluate"
    if checkpoint_epoch is None:
        return "train"
    if checkpoint_epoch < 0 or checkpoint_epoch + 1 >= epochs:
        return "evaluate"
    return "resume"


def estimate_hours(train_s: float, total_s: float, fraction: float, epochs: int) -> float:
    """Full-run time from one trial epoch on a fraction of the training data.

    Training time scales with the data; validation time does not.
    """
    return (train_s / fraction + (total_s - train_s)) * epochs / 3600


def select(runs: list[tuple[str, float]], margin: float) -> str:
    """Pick from (name, score) pairs listed cheapest (or baseline) first.

    A later run replaces the current choice only if it is better by more than
    `margin`.
    """
    best_name, best_score = runs[0]
    for name, score in runs[1:]:
        if score > best_score + margin:
            best_name, best_score = name, score
    return best_name
