"""Render synthetic Indian number plates and degrade them like camera crops."""

import random
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@lru_cache(maxsize=64)
def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def plate_lines(rng: random.Random, parts: list[str], two_line: bool) -> list[str]:
    separator = rng.choice([" ", " ", " ", "", "-", "·"])
    if not two_line:
        return [separator.join(parts)]
    cut = 2 if len(parts) < 4 else rng.choice([2, 3])
    return [separator.join(parts[:cut]), separator.join(parts[cut:])]


def pick_colour(rng: random.Random, colours: dict) -> str:
    return rng.choices(list(colours), weights=[c[0] for c in colours.values()])[0]


def render(
    rng: random.Random, lines: list[str], font_path: Path, background: list, ink: list
) -> np.ndarray:
    """A flat, clean plate as an RGB array."""
    size = 96
    font = _font(str(font_path), size)
    boxes = [font.getbbox(line) for line in lines]
    widths = [box[2] - box[0] for box in boxes]
    line_height = max(box[3] - box[1] for box in [font.getbbox("H0")])
    pad_x = rng.randint(10, 36)
    pad_y = rng.randint(8, 26)
    gap = rng.randint(8, 24)
    strip = 44 if rng.random() < 0.5 else 0  # the blue IND band
    width = max(widths) + 2 * pad_x + strip
    height = len(lines) * line_height + (len(lines) - 1) * gap + 2 * pad_y
    image = Image.new("RGB", (width, height), tuple(background))
    draw = ImageDraw.Draw(image)
    for row, (line, box, text_width) in enumerate(zip(lines, boxes, widths, strict=True)):
        x = strip + (width - strip - text_width) // 2 - box[0]
        y = pad_y + row * (line_height + gap) - font.getbbox("H0")[1]
        draw.text((x, y), line, font=font, fill=tuple(ink))
    if strip:
        draw.rectangle([4, 4, strip - 4, height - 4], fill=(30, 60, 170))
        draw.text((7, height - 30), "IND", font=_font(str(font_path), 18), fill=(235, 235, 235))
        draw.ellipse([12, 12, strip - 12, strip - 12], outline=(190, 200, 215), width=3)
    if rng.random() < 0.7:
        draw.rounded_rectangle(
            [1, 1, width - 2, height - 2], radius=10, outline=tuple(ink), width=rng.randint(2, 5)
        )
    stretched = max(int(width * rng.uniform(0.8, 1.2)), 1)
    return np.asarray(image.resize((stretched, height), Image.BILINEAR))


def _tilt(rng: random.Random, plate: np.ndarray) -> np.ndarray:
    """Rotation, perspective and a loose or tight crop, as a detector box would give."""
    height, width = plate.shape[:2]
    surround = [rng.randint(0, 200)] * 3
    source = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    centre = source.mean(axis=0)
    angle = np.radians(rng.gauss(0, 3.5))
    turn = np.float32([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    jitter = np.float32([[rng.uniform(-1, 1), rng.uniform(-1, 1)] for _ in range(4)])
    target = (source - centre) @ turn.T + centre + jitter * height * 0.07
    low, high = target.min(axis=0), target.max(axis=0)
    margin = np.float32([rng.uniform(-0.02, 0.1) for _ in range(4)]) * height
    low -= margin[:2]
    size = np.maximum(high + margin[2:] - low, 8).astype(int)
    matrix = cv2.getPerspectiveTransform(source, np.float32(target - low))
    return cv2.warpPerspective(
        plate,
        matrix,
        (int(size[0]), int(size[1])),
        borderValue=surround,
        flags=cv2.INTER_LINEAR,
    )


def _shadow(rng: random.Random, image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    mask = np.zeros((height, width), np.float32)
    x1, x2 = rng.uniform(0, width), rng.uniform(0, width)
    side = rng.choice([0, width])
    corners = np.int32([[x1, 0], [x2, height], [side, height], [side, 0]])
    cv2.fillPoly(mask, [corners], 1.0)
    mask = cv2.GaussianBlur(mask, (0, 0), height / 12)
    factor = 1 - mask * rng.uniform(0.25, 0.65)
    return (image * factor[..., None]).astype(np.uint8)


def degrade(rng: random.Random, plate: np.ndarray) -> np.ndarray:
    """Tilt, shadow, lighting, blur, low resolution, noise and JPEG artefacts."""
    image = _tilt(rng, plate)
    if rng.random() < 0.4:
        image = _shadow(rng, image)
    gain, offset = rng.uniform(0.5, 1.2), rng.uniform(-25, 35)
    image = np.clip(image.astype(np.float32) * gain + offset, 0, 255).astype(np.uint8)
    height, width = image.shape[:2]
    # Two lines need more pixels than one to stay readable.
    small = rng.randint(22, 72) if width / height >= 2.7 else rng.randint(32, 96)
    size = (max(int(width * small / height), 8), small)
    image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    if rng.random() < 0.3:  # motion blur
        length = rng.choice([3, 3, 5])
        kernel = np.zeros((length, length), np.float32)
        kernel[length // 2] = 1.0 / length
        turn = cv2.getRotationMatrix2D((length / 2, length / 2), rng.uniform(0, 180), 1)
        kernel = cv2.warpAffine(kernel, turn, (length, length))
        image = cv2.filter2D(image, -1, kernel / max(kernel.sum(), 1e-6))
    if rng.random() < 0.5:
        image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.3, 1.0))
    noise = np.random.default_rng(rng.getrandbits(32)).normal(0, rng.uniform(0, 9), image.shape)
    image = np.clip(image + noise, 0, 255).astype(np.uint8)
    quality = [cv2.IMWRITE_JPEG_QUALITY, rng.randint(35, 95)]
    return cv2.imdecode(cv2.imencode(".jpg", image, quality)[1], cv2.IMREAD_COLOR)


def synthesise(
    seed: int, index: int, parts: list[str], fonts: list[Path], settings: dict
) -> tuple[np.ndarray, dict]:
    """(RGB image, description) of sample `index`."""
    rng = random.Random(f"{seed}:{index}:image")
    two_line = rng.random() < settings["two_line_share"]
    colour = pick_colour(rng, settings["colours"])
    _, background, ink = settings["colours"][colour]
    plate = render(rng, plate_lines(rng, parts, two_line), rng.choice(fonts), background, ink)
    info = {"text": "".join(parts), "two_line": two_line, "colour": colour}
    return degrade(rng, plate), info
