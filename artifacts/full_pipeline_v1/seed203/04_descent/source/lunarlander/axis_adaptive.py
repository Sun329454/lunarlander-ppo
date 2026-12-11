"""Independent force/moment observer settings; adaptive-v1 remains unchanged."""
from dataclasses import asdict, dataclass
import numpy as np

from .adaptive import CompensationConfig, OnlineCompensator


@dataclass(frozen=True)
class AxisConfig:
    torque_alpha: float = .1
    torque_gain: float = 1.

    def __post_init__(self):
        if (not np.isfinite([self.torque_alpha, self.torque_gain]).all()
                or not 0 < self.torque_alpha <= 1 or self.torque_gain < 0):
            raise ValueError('Require finite 0 < torque_alpha <= 1 and torque_gain >= 0')

    def to_dict(self):
        return asdict(self)


class AxisCompensator(OnlineCompensator):
    """Same force channel and contact lockout, independently filtered moment.

    torque_gain scales both estimated moment and angular tracking feedback.
    No access to the environment, wind labels or future states is required.
    Identity settings reproduce the locked adaptive-v1 controller exactly.
    """
    def __init__(self, calibration, base_config, axis_config=AxisConfig()):
        self.axis_config = axis_config
        super().__init__(calibration, CompensationConfig(**base_config))

    def update(self, before, action, after, *, terminated=False, truncated=False):
        previous, count = self.estimate[1], self.samples
        super().update(before, action, after, terminated=terminated, truncated=truncated)
        if self.samples > count and self.axis_config.torque_alpha != self.config.alpha:
            self.estimate[1] = np.clip(previous + self.axis_config.torque_alpha *
                                       (self.last_measurement[1] - previous), -1., 1.)

    def observation(self, observation):
        result = super().observation(observation)
        if self.axis_config.torque_gain != 1. and self.valid(result):
            result[5] = observation[5] + self.axis_config.torque_gain * (result[5] - observation[5])
        return result
