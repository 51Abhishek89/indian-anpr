"""A small CRNN for CTC: convolutions reduce the image to one row of features,
a two-layer BiLSTM reads it left to right."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from anpr.ocr.ctc import CLASSES, greedy_decode


def _conv(inputs: int, outputs: int, kernel=3, padding=1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, padding=padding, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
    )


class CRNN(nn.Module):
    """Input (N, 1, 32, W). Output (W / 4, N, classes) logits."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _conv(1, 64),
            nn.MaxPool2d(2),
            _conv(64, 128),
            nn.MaxPool2d(2),
            _conv(128, 256),
            _conv(256, 256),
            nn.MaxPool2d((2, 1)),
            _conv(256, 384),
            _conv(384, 384),
            nn.MaxPool2d((2, 1)),
            _conv(384, 384, kernel=(2, 1), padding=0),
        )
        self.lstm = nn.LSTM(384, 256, num_layers=2, bidirectional=True, dropout=0.2)
        self.head = nn.Linear(512, CLASSES)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        columns = self.features(images).squeeze(2).permute(2, 0, 1)
        return self.head(self.lstm(columns)[0])


def load(weights: Path) -> CRNN:
    model = CRNN()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval()


@torch.inference_mode()
def read(model: CRNN, images: np.ndarray) -> list[str]:
    """Texts for a batch of prepared inputs (N, H, W)."""
    device = next(model.parameters()).device
    logits = model(torch.from_numpy(images)[:, None].to(device))
    return [greedy_decode(column) for column in logits.argmax(dim=2).T.tolist()]
