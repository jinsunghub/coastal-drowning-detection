"""Optional temporal classifier for C1 candidate clips. No weights or network required."""
from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from math import isfinite
from numbers import Real
from pathlib import Path
from typing import Callable, Protocol


@dataclass(frozen=True)
class ActionSample:
    """One track's chronological ROI clip and frame/crop metadata."""
    clip: Path
    roi_meta: Path
    track_id: int
    alert_frame: int


class ActionScorer(Protocol):
    def score(self, sample: ActionSample) -> float | None:
        """Return distress probability in [0, 1], or None to defer to C1."""
        ...


class NoOpActionScorer:
    def score(self, sample: ActionSample) -> None:
        return None


@dataclass(frozen=True)
class TwoDSeqTinyAdapter:
    """Inject the trained model's clip decoder, preprocessing and inference as one callable."""
    predict: Callable[[ActionSample], float | None]

    def score(self, sample: ActionSample) -> float | None:
        return self.predict(sample)


@dataclass(frozen=True)
class MockActionScorer:
    """Constant score for offline tests, never a trained model."""
    value: float | None

    def score(self, sample: ActionSample) -> float | None:
        return self.value


def probability(value: Real) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Expected a finite probability in [0, 1]")
    return float(value)


@dataclass(frozen=True)
class ActionGate:
    scorer: ActionScorer
    threshold: float = 0.5

    def __post_init__(self):
        if not callable(getattr(self.scorer, "score", None)):
            raise TypeError("ActionScorer must implement score(sample)")
        probability(self.threshold)

    def assess(self, sample: ActionSample) -> dict:
        # Unavailable evidence must never veto an existing C1 candidate.
        try:
            result = self.scorer.score(sample)
            if result is None:
                return {"status": "deferred"}
            score = probability(result)
        except Exception as exc:
            return {"status": "error", "error": type(exc).__name__}
        return {"status": "pass" if score >= self.threshold else "filtered",
                "score": score, "threshold": float(self.threshold)}


def load_scorer(spec: str) -> ActionScorer:
    """Import one explicitly requested, trusted local factory per run."""
    module, sep, factory = spec.partition(":")
    if not sep or not factory.isidentifier() or not all(p.isidentifier() for p in module.split(".")):
        raise ValueError("Expected --action-scorer module:factory")
    return getattr(import_module(module), factory)()
