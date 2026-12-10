"""Time-dependent strength schedules compatible with Boltz-2 ParameterSchedule.

Convention:
``steering_t = 1.0 - step_idx / num_sampling_steps`` decreases monotonically
from ``1.0`` (high noise, ``step_idx = 0``) toward ``0.0`` (low noise,
``step_idx = num_sampling_steps - 1``).
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Sequence, Union

from engine.config import ScheduleSpec


class Schedule(ABC):
    """Base schedule returning a scalar value for ``steering_t`` in [0, 1]."""

    @abstractmethod
    def compute(self, steering_t: float) -> float:
        """Evaluate schedule at normalized reverse time ``steering_t`` in [0, 1]."""

    def __call__(self, steering_t: float) -> float:
        return self.compute(steering_t)


class ConstantSchedule(Schedule):
    """Constant scalar value across all sampling steps."""

    def __init__(self, value: float = 1.0) -> None:
        self.value = float(value)

    def compute(self, steering_t: float) -> float:  # noqa: ARG002
        return self.value


class LinearSchedule(Schedule):
    """Linearly interpolates from ``start`` (at t=1.0) to ``end`` (at t=0.0)."""

    def __init__(self, start: float = 1.0, end: float = 0.0) -> None:
        self.start = float(start)
        self.end = float(end)

    def compute(self, steering_t: float) -> float:
        t = min(max(float(steering_t), 0.0), 1.0)
        # t=1 -> start, t=0 -> end
        return self.end + t * (self.start - self.end)


class CosineLogSchedule(Schedule):
    """Smooth cosine-in-log-space schedule peaking near mid-to-late denoising.

    At ``steering_t = 1.0`` returns ``start``; anneals smoothly to ``end``
    at ``steering_t = 0.0`` via log-cosine interpolation, keeping strictly
    positive values bounded below by ``min_value``.
    """

    def __init__(
        self,
        start: float = 1.0,
        end: float = 0.1,
        min_value: float = 1e-4,
    ) -> None:
        self.start = float(start)
        self.end = float(end)
        self.min_value = float(min_value)

    def compute(self, steering_t: float) -> float:
        t = min(max(float(steering_t), 0.0), 1.0)
        if self.start <= 0.0 and self.end <= 0.0:
            return 0.0
        s = max(self.start, self.min_value)
        e = max(self.end, self.min_value)
        w = 0.5 * (1.0 - math.cos(math.pi * t))  # 1 at t=1, 0 at t=0
        return math.exp(math.log(e) + w * (math.log(s) - math.log(e)))


class PiecewiseSchedule(Schedule):
    """Piecewise-constant step schedule aligned with Boltz-2 PiecewiseStepFunction.

    ``thresholds`` must be sorted in ascending order and ``len(values) == len(thresholds) + 1``.
    Returns ``values[i]`` for the first threshold strictly greater than ``steering_t``,
    otherwise ``values[-1]``.
    """

    def __init__(
        self,
        thresholds: Sequence[float],
        values: Sequence[float],
    ) -> None:
        if len(values) != len(thresholds) + 1:
            msg = (
                f"PiecewiseSchedule requires len(values) == len(thresholds) + 1, "
                f"got {len(values)} and {len(thresholds)}."
            )
            raise ValueError(msg)
        if list(thresholds) != sorted(thresholds):
            msg = f"thresholds must be sorted ascending, got {list(thresholds)}"
            raise ValueError(msg)
        self.thresholds = [float(x) for x in thresholds]
        self.values = [float(x) for x in values]

    def compute(self, steering_t: float) -> float:
        t = float(steering_t)
        for thresh, val in zip(self.thresholds, self.values):
            if t < thresh:
                return val
        return self.values[-1]


ScheduleLike = Union[float, int, Schedule, ScheduleSpec, str]


def build_schedule(
    spec: ScheduleLike,
    scale: float = 1.0,
) -> Schedule:
    """Build a ``Schedule`` from a float, string preset, ``ScheduleSpec``, or ``Schedule``."""
    if isinstance(spec, Schedule):
        return spec
    if isinstance(spec, (int, float)):
        return ConstantSchedule(float(spec) * scale)
    if isinstance(spec, str):
        if spec == "constant":
            return ConstantSchedule(scale)
        if spec == "linear":
            return LinearSchedule(start=scale, end=0.0)
        if spec == "cosine_log":
            return CosineLogSchedule(start=scale, end=max(scale * 0.1, 1e-4))
        msg = f"Unknown schedule preset: {spec}"
        raise ValueError(msg)
    if isinstance(spec, ScheduleSpec):
        if spec.kind == "constant":
            return ConstantSchedule(spec.value * scale)
        if spec.kind == "linear":
            return LinearSchedule(start=spec.start * scale, end=spec.end * scale)
        if spec.kind == "cosine_log":
            return CosineLogSchedule(
                start=spec.start * scale,
                end=spec.end * scale,
                min_value=spec.min_value,
            )
        if spec.kind == "piecewise":
            return PiecewiseSchedule(
                thresholds=spec.thresholds,
                values=[v * scale for v in spec.values],
            )
        msg = f"Unknown ScheduleSpec.kind: {spec.kind}"
        raise ValueError(msg)
    msg = f"Unsupported schedule specification type: {type(spec)}"
    raise TypeError(msg)
