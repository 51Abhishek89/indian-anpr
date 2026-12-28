"""Train the CRNN. Meant for a Kaggle or Colab GPU; no val or test image is used.

Stages:
  trial  a few batches, to estimate the time of a full run
  train  one run of configs/ocr.yaml (`synth` or `synth_witvix`)

Weights are saved after every epoch (epoch_NN.pt) and last.pt holds what is needed
to resume. The epoch is chosen afterwards on val with scripts/select_crnn.py; the
synthetic validation score printed here is only for watching progress.

Usage: python -m anpr.ocr.train STAGE --out DIR [--run synth]
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from anpr.config import REPO_ROOT, load_config
from anpr.ocr import crnn
from anpr.ocr.ctc import encode
from anpr.ocr.data import SYNTH_VAL_OFFSET, PlateDataset, saisirishan_texts, witvix_crops
from anpr.ocr.scoring import edit_distance


def collate(batch: list) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    images = torch.from_numpy(np.stack([image for image, _ in batch]))[:, None]
    texts = [text for _, text in batch]
    targets = torch.tensor([label for text in texts for label in encode(text)])
    return images, targets, torch.tensor([len(t) for t in texts]), texts


def loader(dataset: PlateDataset, settings: dict) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=settings["batch"],
        shuffle=False,  # samples are already random; a fixed order makes resume exact
        num_workers=settings["workers"],
        collate_fn=collate,
        worker_init_fn=lambda _: __import__("cv2").setNumThreads(0),
    )


class Trainer:
    def __init__(self, config: dict, steps: int, device: str) -> None:
        settings = config["train"]
        torch.manual_seed(config["seed"])
        self.device, self.settings = device, settings
        self.model = crnn.CRNN().to(device)
        self.optimiser = torch.optim.AdamW(
            self.model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"]
        )
        self.schedule = torch.optim.lr_scheduler.OneCycleLR(
            self.optimiser, settings["lr"], total_steps=steps
        )
        self.scaler = torch.amp.GradScaler(enabled=device == "cuda")
        self.loss = torch.nn.CTCLoss(blank=0, zero_infinity=True)

    def step(self, images: torch.Tensor, targets: torch.Tensor, lengths: torch.Tensor) -> float:
        self.optimiser.zero_grad()
        with torch.autocast(self.device, enabled=self.device == "cuda"):
            logits = self.model(images.to(self.device))
        log_probs = logits.float().log_softmax(dim=2)
        inputs = torch.full((images.shape[0],), logits.shape[0], dtype=torch.long)
        value = self.loss(log_probs, targets.to(self.device), inputs, lengths)
        self.scaler.scale(value).backward()
        self.scaler.unscale_(self.optimiser)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.settings["clip"])
        self.scaler.step(self.optimiser)
        self.scaler.update()
        self.schedule.step()
        return float(value.detach())

    def state(self, epoch: int) -> dict:
        parts = ("model", "optimiser", "schedule", "scaler")
        return {name: getattr(self, name).state_dict() for name in parts} | {"epoch": epoch}

    def restore(self, path: Path) -> int:
        # Our own checkpoint, written by this script.
        state = torch.load(path, map_location=self.device, weights_only=False)
        for name in ("model", "optimiser", "schedule", "scaler"):
            getattr(self, name).load_state_dict(state[name])
        return state["epoch"] + 1


def save(value: object, path: Path) -> None:
    temporary = path.with_name(path.name + ".part")
    torch.save(value, temporary)
    temporary.replace(path)


@torch.inference_mode()
def synthetic_score(model: crnn.CRNN, data: DataLoader) -> tuple[float, float]:
    """(CER, exact match) on synthetic plates training never sees."""
    model.eval()
    errors = characters = exact = total = 0
    for images, _, _, texts in data:
        for truth, predicted in zip(texts, crnn.read(model, images[:, 0].numpy()), strict=True):
            errors += edit_distance(truth, predicted)
            characters += len(truth)
            exact += truth == predicted
            total += 1
    model.train()
    return errors / characters, exact / total


def datasets(config: dict, run: str) -> tuple[PlateDataset, PlateDataset]:
    raw = REPO_ROOT / load_config()["raw_dir"]
    settings = config["train"]
    forbidden = saisirishan_texts(raw)
    real = witvix_crops(raw, forbidden) if config["runs"][run]["real"] else None
    print(f"excluded texts: {len(forbidden)}, real crops: {len(real or [])}", flush=True)
    total = settings["epochs"] * settings["samples_per_epoch"]
    validation = range(SYNTH_VAL_OFFSET, SYNTH_VAL_OFFSET + settings["synth_val"])
    return (
        PlateDataset(config, forbidden, range(total), real),
        PlateDataset(config, forbidden, validation),
    )


def trial(config: dict, out: Path, device: str) -> None:
    settings = config["train"]
    data, _ = datasets(config, "synth_witvix")
    count, warm = settings["trial_batches"], 10
    data.indices = range((count + warm) * settings["batch"])
    trainer = Trainer(config, count + warm, device)
    start, losses = None, []
    for step, (images, targets, lengths, _) in enumerate(loader(data, settings)):
        losses.append(trainer.step(images, targets, lengths))
        if step + 1 == warm:
            start = time.time()
    seconds = (time.time() - start) / count
    steps = settings["epochs"] * settings["samples_per_epoch"] // settings["batch"]
    estimate = {
        "seconds_per_batch": seconds,
        "hours_per_run": seconds * steps / 3600,
        "hours_all_runs": seconds * steps * len(config["runs"]) / 3600,
        "first_loss": losses[0],
        "last_loss": losses[-1],
    }
    (out / "trial.json").write_text(json.dumps(estimate, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(estimate, indent=2))


def train(config: dict, run: str, out: Path, device: str) -> None:
    settings = config["train"]
    folder = out / run
    folder.mkdir(parents=True, exist_ok=True)
    data, validation = datasets(config, run)
    per_epoch = settings["samples_per_epoch"] // settings["batch"]
    trainer = Trainer(config, per_epoch * settings["epochs"], device)
    last = folder / "last.pt"
    first = trainer.restore(last) if last.exists() else 0
    all_indices = data.indices
    for epoch in range(first, settings["epochs"]):
        size = settings["samples_per_epoch"]
        data.indices = all_indices[epoch * size : (epoch + 1) * size]
        start = time.time()
        losses = [trainer.step(i, t, n) for i, t, n, _ in loader(data, settings)]
        cer, exact = synthetic_score(trainer.model, loader(validation, settings))
        weights = {  # half precision keeps 60 of these downloadable
            name: value.half() if value.is_floating_point() else value
            for name, value in trainer.model.state_dict().items()
        }
        save(weights, folder / f"epoch_{epoch:02d}.pt")
        save(trainer.state(epoch), last)
        row = {
            "epoch": epoch,
            "loss": float(np.mean(losses)),
            "synth_cer": cer,
            "synth_exact": exact,
            "seconds": time.time() - start,
        }
        history = folder / "history.csv"
        new = not history.exists()
        with history.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if new:
                writer.writeheader()
            writer.writerow(row)
        print(" ".join(f"{k}={v:.4g}" for k, v in row.items()), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["trial", "train"])
    parser.add_argument("--out", type=Path, required=True)
    config = load_config("configs/ocr.yaml")
    parser.add_argument("--run", choices=list(config["runs"]))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        raise SystemExit("no GPU: train on Kaggle or Colab")
    if args.stage == "trial":
        trial(config, args.out, device)
    elif args.run:
        train(config, args.run, args.out, device)
    else:
        parser.error("train needs --run")


if __name__ == "__main__":
    main()
