"""Observation-only online disturbance compensation for frozen discrete PPO.

The calibration maps velocity residuals to normalized force/moment estimates.
It is an approximate learned dynamics model, not a wind sensor. No simulator
wind state, force label, or future observation enters this module.
"""
from dataclasses import asdict, dataclass
import numpy as np


@dataclass(frozen=True)
class CompensationConfig:
    gain: float = 1.0
    alpha: float = 0.15
    tracking_gain: float = 0.25
    warmup: int = 3
    fade_height: float = 0.15

    def __post_init__(self):
        values = (self.gain, self.alpha, self.tracking_gain, self.fade_height)
        if not np.isfinite(values).all():
            raise ValueError("Compensation parameters must be finite")
        if self.gain < 0 or not 0 < self.alpha <= 1 or self.tracking_gain < 0:
            raise ValueError("Require gain >= 0, 0 < alpha <= 1, tracking_gain >= 0")
        if not isinstance(self.warmup, int) or self.warmup < 1 or self.fade_height < 0:
            raise ValueError("Require positive integer warmup and nonnegative fade height")

    def to_dict(self):
        return asdict(self)


class ResidualCalibration:
    def __init__(self, calibration):
        self.dynamics = np.asarray(calibration["dynamics"], dtype=float).copy()
        self.scale = np.asarray(calibration["scale"], dtype=float).copy()
        if self.dynamics.shape != (24, 2) or self.scale.shape != (3, 2):
            raise ValueError("Expected dynamics (24,2) and scale (3,2)")
        if not (np.isfinite(self.dynamics).all() and np.isfinite(self.scale).all()):
            raise ValueError("Calibration must be finite")
        self.dynamics = self.dynamics.reshape(4, 6, 2)

    def measure(self, before, action, after):
        if not isinstance(action, (int, np.integer)) or not 0 <= action < 4:
            raise ValueError("Compensator supports four discrete actions")
        basis = np.array([1., before[2], before[3], before[5],
                          np.sin(before[4]), np.cos(before[4])])
        residual = after[[2, 5]] - before[[2, 5]] - basis @ self.dynamics[action]
        return np.clip((np.r_[1., residual] @ self.scale) / [20., 2.], -2., 2.)


class OnlineCompensator:
    """Bounded causal EMA observer, with tracking feedback kept separate.

    Call update only AFTER the chosen action has executed. command for the next
    action uses completed transitions. First contact/termination latches off
    until reset, even when the lander bounces. Input observations are copied.
    """
    def __init__(self, calibration, config=CompensationConfig()):
        self.calibration = ResidualCalibration(calibration)
        self.config = config
        self.reset()

    def reset(self):
        self.estimate = np.zeros(2)
        self.feedback = np.zeros(2)
        self.samples = 0
        self.closed = False
        self.last_measurement = np.zeros(2)

    @staticmethod
    def valid(observation):
        a = np.asarray(observation)
        return a.ndim == 1 and len(a) >= 8 and np.isfinite(a).all()

    def update(self, before, action, after, *, terminated=False, truncated=False):
        if self.closed:
            return
        if not self.valid(before) or not self.valid(after):
            self.closed = True
            self.estimate[:] = 0
            return
        if terminated or truncated or any(before[6:8]) or any(after[6:8]):
            self.closed = True
            self.estimate[:] = 0
            return
        self.last_measurement = self.calibration.measure(np.asarray(before), action, np.asarray(after))
        self.estimate += self.config.alpha * (self.last_measurement - self.estimate)
        self.estimate = np.clip(self.estimate, -1., 1.)
        self.feedback = np.clip([after[2] + .8*after[0], after[5] + .8*after[4]], -1., 1.)
        self.samples += 1

    def observation(self, observation):
        target = np.array(observation, copy=True)
        if (self.closed or not self.valid(target) or any(target[6:8]) or
                self.samples < self.config.warmup or self.config.gain == 0):
            return target
        correction = self.config.gain * np.clip(
            self.estimate + self.config.tracking_gain*self.feedback, -1., 1.)
        force, torque = correction
        fade = min(1., max(0., float(target[1])) / self.config.fade_height) if self.config.fade_height else 1.
        target[4] -= .25 * force * fade
        target[5] += .30 * torque
        target[2] += .15 * force
        return target

    def command(self, observation, policy):
        return policy(self.observation(observation))


class ConstantCompensator:
    """Dependency-free reproduction of neural_fly_v1's constant-basis arm.

    Kept unchanged as a comparator: this historical update mixes tracking error
    into its coefficient and should not be presented as a pure force estimate.
    """
    def __init__(self, calibration, gain=1.):
        self.calibration = ResidualCalibration(calibration)
        self.gain = gain
        self.coefficient = np.zeros(2)
        self.covariance = .15
        self.disturbance = np.zeros(2)
        self.closed = False

    def update(self, before, action, after, *, terminated=False, truncated=False):
        if self.closed:
            return
        if terminated or truncated or any(before[6:8]) or any(after[6:8]):
            self.closed = True
            return
        measurement = self.calibration.measure(before, action, after)
        p = self.covariance/.985 + .0008
        k = p/(.22+p)
        self.covariance = p-k*p
        tracking = np.clip([after[2]+.8*after[0], after[5]+.8*after[4]], -1., 1.)
        self.coefficient = .999*self.coefficient + k*(measurement-self.coefficient+.25*tracking)
        self.disturbance = np.clip(self.coefficient, -1., 1.)

    def command(self, observation, policy):
        target = observation.copy()
        if not self.closed and not any(target[6:8]):
            force, torque = self.gain*self.disturbance
            target[4] -= .25*force
            target[5] += .30*torque
            target[2] += .15*force
        return policy(target)
