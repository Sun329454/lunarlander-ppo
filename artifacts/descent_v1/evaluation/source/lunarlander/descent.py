"""Observation-only descent guidance; never changes actions or dynamics.

All coordinates/velocities below use Gymnasium's normalized observation units.
This is a training objective, not an inference-time flight controller. The
smooth gate has no hidden phase, dwell timer, wind sensor or evaluation oracle.
"""
import numpy as np


DESCENT_CONFIG = dict(
    x_tolerance=.12, vx_tolerance=.12, omega_tolerance=.15,
    stabilization_height=.18, offset_height_gain=.55, drift_height_gain=.35,
    maximum_target_height=.55, vertical_gain=.9,
    maximum_descent_speed=.35, maximum_climb_speed=.12,
    velocity_cost=.4, velocity_scale=.35, clearance_cost=.15,
    clearance_scale=.2, squared_error_cap=4.,
    angle_relief=60., angle_relief_cap=.4, angle_relief_height=.3,
)


def descent_reference(observation):
    x,y,vx,vy,angle,omega,left,right = map(float, observation)
    c = DESCENT_CONFIG
    error = max(abs(x)/c['x_tolerance'], abs(vx)/c['vx_tolerance'],
                abs(omega)/c['omega_tolerance'])
    ready = float(np.clip(2.-error, 0., 1.))
    height = min(c['maximum_target_height'],
        c['stabilization_height']*(1.-ready)
        + c['offset_height_gain']*abs(x) + c['drift_height_gain']*abs(vx))
    vertical = float(np.clip(c['vertical_gain']*(height-y),
                            -c['maximum_descent_speed'], c['maximum_climb_speed']))
    contact = bool(left or right)
    phase = ('contact' if contact else 'align' if ready < 1. else 'descend')
    return dict(readiness=ready, target_height=height, target_vy=vertical,
                guidance_phase=phase, airborne=not contact)


def descent_cost(observation):
    """Bounded nonnegative cost: excessive descent/climb and low clearance."""
    ref = descent_reference(observation)
    if not ref['airborne']:
        return 0.
    c = DESCENT_CONFIG
    velocity_error = (float(observation[3])-ref['target_vy'])/c['velocity_scale']
    low_clearance = max(0., ref['target_height']-float(observation[1]))/c['clearance_scale']
    return (c['velocity_cost']*min(velocity_error**2, c['squared_error_cap'])
            + c['clearance_cost']*min(low_clearance**2, c['squared_error_cap']))


def angle_relief_potential(observation):
    """Partially relax upright shaping aloft; keep full weight near the ground.

Applied as a difference between successive states, not a reward for spending
time tilted. This changes dense shaping, with no policy-invariance claim.
"""
    if observation[6] or observation[7]:
        return 0.
    c = DESCENT_CONFIG
    altitude = float(np.clip(float(observation[1])/c['angle_relief_height'], 0., 1.))
    return c['angle_relief']*altitude*min(abs(float(observation[4])), c['angle_relief_cap'])
