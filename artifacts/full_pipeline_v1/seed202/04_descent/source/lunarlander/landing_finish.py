"""Optional causal lookahead and reversible engine-off gate for frozen PPO.

Neither option changes physics, reward, termination or PPO weights. The gate
does not put Box2D bodies to sleep; only the normal environment can terminate.
"""
from dataclasses import asdict,dataclass
import numpy as np
from .axis_adaptive import AxisCompensator,AxisConfig


@dataclass(frozen=True)
class FinishConfig:
    lookahead: float = 0.
    settle: bool = False
    speed: float = .02
    omega: float = .03
    angle: float = .20
    dwell: int = 5
    margin: float = .02

    def __post_init__(self):
        vals=[self.lookahead,self.speed,self.omega,self.angle,self.margin]
        if not np.isfinite(vals).all() or not 0<=self.lookahead<=.2:
            raise ValueError('Finite parameters and lookahead in [0,.2] seconds required')
        if min(self.speed,self.omega,self.angle)<=0 or self.margin<0:
            raise ValueError('Positive motion limits and nonnegative margin required')
        if not isinstance(self.settle,bool) or not isinstance(self.dwell,int) or isinstance(self.dwell,bool) or self.dwell<1:
            raise ValueError('Boolean settle and positive integer dwell required')

    def to_dict(self):return asdict(self)


def predict_observation(corrected,measured,horizon):
    """Bounded kinematic extrapolation, not a simulation or a future sensor.

    Gymnasium normalized derivatives: dx/dt=.5*vx, dy/dt=1.125*vy,
    dtheta/dt=2.5*omega. Fade in below y=.30, fully active below .15.
    Higher-dimensional stage/history channels are preserved.
    """
    target=np.array(corrected,copy=True)
    if horizon==0 or any(measured[6:8]) or measured[3]>=0:return target
    duration=horizon*min(1.,max(0.,(.30-float(measured[1]))/.15))
    target[0]+=np.clip(.5*duration*measured[2],-.05,.05)
    target[1]+=np.clip(1.125*duration*measured[3],-.05,.05)
    target[4]+=np.clip(2.5*duration*measured[5],-.10,.10)
    return target


class SettleGate:
    def __init__(self,config,bounds):
        self.config=config;self.bounds=tuple(bounds)
        if len(self.bounds)!=2 or not np.isfinite(self.bounds).all() or self.bounds[1]-self.bounds[0]<=2*config.margin:
            raise ValueError('Invalid pad bounds or excessive margin')
        self.reset()

    def reset(self):
        self.streak=0;self.holding=False;self.entries=0;self.releases=0

    def command_off(self,obs):
        c=self.config;lo,hi=self.bounds
        valid=len(obs)>=8 and np.isfinite(obs).all()
        contact=valid and bool(obs[6]) and bool(obs[7])
        if self.holding:
            safe=(contact and lo<obs[0]<hi and abs(obs[2])<=2*c.speed and abs(obs[3])<=2*c.speed
                  and abs(obs[5])<=2*c.omega and abs(obs[4])<=min(.4,1.5*c.angle))
            if safe:return True
            self.holding=False;self.streak=0;self.releases+=1
            return False
        eligible=(c.settle and contact and lo+c.margin<obs[0]<hi-c.margin
                  and abs(obs[2])<=c.speed and abs(obs[3])<=c.speed
                  and abs(obs[5])<=c.omega and abs(obs[4])<=c.angle)
        self.streak=self.streak+1 if eligible else 0
        if self.streak>=c.dwell:
            self.holding=True;self.entries+=1
        return self.holding


class LandingFinish:
    def __init__(self,calibration,base_config,config,bounds):
        self.config=config
        self.compensator=AxisCompensator(calibration,base_config,AxisConfig(torque_gain=0.))
        self.gate=SettleGate(config,bounds)
        self.contacted=False;self.mode='ppo';self.core_action=None

    def command(self,obs,policy,*,active=True):
        self.contacted |= bool(any(obs[6:8]))
        corrected=self.compensator.observation(obs) if active and not self.contacted else np.array(obs,copy=True)
        self.core_action=policy(corrected)
        if self.gate.command_off(obs):
            self.mode='settle';return 0
        if active and not self.contacted and self.config.lookahead:
            projected=predict_observation(corrected,obs,self.config.lookahead)
            self.mode='predict' if not np.array_equal(projected,corrected) else 'ppo'
            return policy(projected)
        self.mode='ppo';return self.core_action

    def update(self,before,action,after,*,active=True,terminated=False,truncated=False):
        if active and not self.contacted:
            self.compensator.update(before,action,after,terminated=terminated,truncated=truncated)
        self.contacted |= bool(any(after[6:8]))
