"""Shared policy interface and validation wrapper."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray

from adapt_mkt.simulator.constraints import validate_action
from adapt_mkt.simulator.schema import ObservableState, StepObservation

FloatArray = NDArray[np.float64]


class Policy(ABC):
    """All policies receive the identical truth-free observable-state contract."""

    name: str

    def action(self, state: ObservableState, rng: np.random.Generator) -> FloatArray:
        result = np.asarray(self._action(state, rng), dtype=np.float64)
        validate_action(result, state.constraints)
        return result

    @abstractmethod
    def _action(self, state: ObservableState, rng: np.random.Generator) -> FloatArray: ...

    def observe(
        self, state: ObservableState, action: FloatArray, observation: StepObservation
    ) -> None:
        """Receive batched period feedback; stateless policies need no update."""
        return None

    def reset(self) -> None:
        """Reset policy-local state before a new world replay."""
        return None
