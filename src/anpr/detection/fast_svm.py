"""A faster way to evaluate a fitted StandardScaler + RBF SVC pipeline.

scikit-learn computes the kernel one support vector at a time. Expanding
||x - s||^2 = ||x||^2 + ||s||^2 - 2 x.s turns all of it into one matrix
multiplication, with the same decision function.
"""

from typing import Any

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC


class FastRBF:
    def __init__(self, pipeline: Pipeline) -> None:
        scaler, svm = pipeline["scale"], pipeline["svm"]
        self.mean = scaler.mean_.astype(np.float32)
        self.scale = scaler.scale_.astype(np.float32)
        self.support = np.ascontiguousarray(svm.support_vectors_, dtype=np.float32)
        self.support_norms = (self.support**2).sum(axis=1)
        self.weights = svm.dual_coef_[0].astype(np.float32)
        self.gamma = np.float32(svm._gamma)
        self.intercept = float(svm.intercept_[0])

    def decision_function(self, features: np.ndarray) -> np.ndarray:
        x = (features.astype(np.float32) - self.mean) / self.scale
        squared = (x**2).sum(axis=1)[:, None] + self.support_norms - 2 * (x @ self.support.T)
        return np.exp(-self.gamma * squared) @ self.weights + self.intercept


def faster(model: Any) -> Any:
    """The fast version for an RBF pipeline, otherwise the model unchanged."""
    is_rbf = (
        isinstance(model, Pipeline) and isinstance(model[-1], SVC) and model[-1].kernel == "rbf"
    )
    return FastRBF(model) if is_rbf else model
