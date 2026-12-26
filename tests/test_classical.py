import cv2
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from anpr.detection.classical import ClassicalDetector, hog_features, make_hog
from anpr.detection.fast_svm import faster
from anpr.detection.localise import Limits, Params, candidates, limits_from_boxes, shrink
from anpr.detection.rectify import find_quad, warp
from anpr.metrics import iou_matrix

LIMITS = Limits(aspect=(1.5, 6.0), area=(0.005, 0.2))
TRUTH = [200, 150, 440, 210]


def synthetic_plate() -> np.ndarray:
    image = np.full((360, 640), 60, np.uint8)
    cv2.rectangle(image, (200, 150), (440, 210), 230, -1)
    cv2.putText(image, "XX09YZ0000", (208, 192), cv2.FONT_HERSHEY_SIMPLEX, 1.15, 20, 3)
    return image


def test_candidates_include_the_plate() -> None:
    boxes, scores = candidates(synthetic_plate(), LIMITS, Params())
    assert len(boxes) == len(scores) > 0
    assert iou_matrix([TRUTH], boxes).max() > 0.7


def test_candidates_on_blank_image() -> None:
    boxes, _ = candidates(np.zeros((100, 200), np.uint8), LIMITS, Params())
    assert boxes.shape == (0, 4)


def test_baseline_detector_returns_original_coordinates() -> None:
    large = cv2.resize(synthetic_plate(), None, fx=2, fy=2)
    model = ClassicalDetector(LIMITS, Params(), 640, 300, (128, 32), top_k=3)
    boxes, _ = model.detect(large)
    assert len(boxes) <= 3
    assert iou_matrix([[2 * v for v in TRUTH]], boxes).max() > 0.5


def test_shrink_never_enlarges() -> None:
    image = np.zeros((100, 200), np.uint8)
    assert shrink(image, 1000)[1] == 1.0
    small, scale = shrink(image, 100)
    assert small.shape == (50, 100) and scale == 2.0


def test_limits_ignore_empty_boxes() -> None:
    boxes = np.array([[0, 0, 40, 10], [0, 0, 20, 10], [0, 0, 0, 0]], dtype=float)
    limits = limits_from_boxes(boxes, np.full(3, 4000.0), (0.0, 1.0))
    assert limits.aspect == (2.0, 4.0)
    assert limits.area == (0.05, 0.1)


def test_hog_features_shape_and_bad_box() -> None:
    hog = make_hog((128, 32))
    features = hog_features(synthetic_plate(), np.array([TRUTH, [5, 5, 5, 5]]), hog)
    assert features.shape == (2, 1620)
    assert features[0].any() and not features[1].any()


def test_rectify_straightens_a_tilted_plate() -> None:
    image = np.zeros((200, 300), np.uint8)
    corners = np.array([[50, 60], [250, 80], [245, 140], [45, 120]])
    cv2.fillPoly(image, [corners], 255)
    quad = find_quad(image, min_share=0.1)
    assert quad is not None
    flat = warp(image, quad)
    assert abs(flat.shape[1] - 201) < 8 and abs(flat.shape[0] - 60) < 8
    assert flat.mean() > 230


def test_fast_rbf_matches_sklearn() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(120, 20)).astype(np.float32)
    y = (x[:, 0] + x[:, 1] ** 2 > 1).astype(int)
    model = Pipeline([("scale", StandardScaler()), ("svm", SVC(C=10.0))]).fit(x, y)
    fast = faster(model)
    assert fast is not model
    np.testing.assert_allclose(fast.decision_function(x), model.decision_function(x), atol=1e-4)
