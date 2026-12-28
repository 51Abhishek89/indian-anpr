from pathlib import Path

import matplotlib
import numpy as np
import pytest

from anpr.config import load_config
from anpr.ocr.ctc import encode, greedy_decode
from anpr.ocr.preprocess import prepare, split_two_line, to_input
from anpr.ocr.scoring import align, confusions, edit_distance, score
from anpr.ocr.select import best_setting, variant_settings
from anpr.ocr.synth import synthesise
from anpr.ocr.text import correct_format, sample_parts
from anpr.plates import is_indian_format

CONFIG = load_config("configs/ocr.yaml")


def test_sampled_plates_are_valid_and_never_forbidden() -> None:
    plates = ["".join(sample_parts(1, i, set())) for i in range(500)]
    assert all(is_indian_format(p) for p in plates)
    assert any("BH" in p for p in plates)
    again = ["".join(sample_parts(1, i, set(plates[:1]))) for i in range(3)]
    assert plates[0] not in again and again[1:] == plates[1:3]


@pytest.mark.parametrize(
    ("read", "fixed"),
    [
        ("MH12AB1234", "MH12AB1234"),
        ("MHI2AB12E4", "MHI2AB12E4"),  # E has no look-alike digit: leave it
        ("MHI2ABI234", "MH12AB1234"),
        ("0D02B5678", "OD02B5678"),
        ("22BHI234AA", "22BH1234AA"),
        ("ABC", "ABC"),
    ],
)
def test_correct_format(read: str, fixed: str) -> None:
    assert correct_format(read) == fixed


def test_greedy_decode_keeps_doubles_separated_by_blank() -> None:
    one = encode("1")[0]
    assert greedy_decode([one, one, 0, one, 0]) == "11"


def test_alignment_and_scores() -> None:
    assert edit_distance("KA01", "KA1") == 1
    assert align("AB", "AXB") == [("A", "A"), ("-", "X"), ("B", "B")]
    assert confusions(["O0"], ["00"]) == [["O", "0", 1]]
    result = score(["AB12", "CD34"], ["AB12", "CD35"], [1, 2], samples=100)
    assert result["exact_match"]["value"] == 0.5
    assert result["cer"]["value"] == 0.125


def test_split_two_line_puts_halves_side_by_side() -> None:
    plate = np.full((40, 60), 255, np.uint8)
    plate[5:15, 10:50:4] = plate[25:35, 10:50:4] = 0
    wide = split_two_line(plate, 2.7)
    assert wide.shape[1] > 2 * 60 - 1 and wide.shape[0] < 40
    assert split_two_line(plate, 1.0) is plate


def test_to_input_has_fixed_size_and_range() -> None:
    for width in (20, 2000):
        image = to_input(np.full((32, width), 255, np.uint8), 32, 192)
        assert image.shape == (32, 192) and image.max() == 1.0


def test_synthesis_is_reproducible_and_prepares() -> None:
    fonts = [Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf"]
    parts = sample_parts(1, 0, set())
    first, info = synthesise(1, 0, parts, fonts, CONFIG["synth"])
    again, _ = synthesise(1, 0, parts, fonts, CONFIG["synth"])
    assert np.array_equal(first, again) and info["text"] == "".join(parts)
    for settings in variant_settings(CONFIG["evaluate"], "tesseract").values():
        assert prepare(first, settings).ndim == 2


def test_best_setting_prefers_exact_then_cer_then_order() -> None:
    def run(name: str, exact: float, cer: float) -> dict:
        return {
            "variant": name,
            "correction": False,
            "exact_match": {"value": exact},
            "cer": {"value": cer},
        }

    runs = [run("a", 0.5, 0.2), run("b", 0.5, 0.1), run("c", 0.5, 0.1)]
    assert best_setting(runs)["variant"] == "b"


def test_crnn_output_is_long_enough_for_a_plate() -> None:
    torch = pytest.importorskip("torch")
    from anpr.ocr.crnn import CRNN

    shape = CONFIG["input"]
    logits = CRNN().eval()(torch.zeros(2, 1, shape["height"], shape["width"]))
    assert logits.shape == (shape["width"] // 4, 2, 37)
