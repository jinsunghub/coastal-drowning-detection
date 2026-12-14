"""Detector interface for source-frame coordinates."""
from abc import ABC, abstractmethod
import numpy as np


class BaseDetectorBackend(ABC):
    @property
    @abstractmethod
    def class_names(self) -> tuple[str, ...]:
        """Class names in the original checkpoint order."""

    @abstractmethod
    def predict_frame(self, frame_bgr: np.ndarray) -> list[dict]:
        """Return scored detections in the original pixel coordinates."""
