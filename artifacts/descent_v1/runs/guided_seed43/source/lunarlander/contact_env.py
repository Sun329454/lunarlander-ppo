"""Versioned contact-state repair without patching installed Gymnasium."""
import gymnasium as gym
from gymnasium.envs.box2d.lunar_lander import LunarLander,ContactDetector

CONTACT_ENV_ID='LunarLanderContact-v1'
FRICTION_ENV_ID='LunarLanderFriction-v1'
DEFAULT_ENVIRONMENT='friction-v1'
ENVIRONMENT_VERSIONS=('legacy-v3','contact-v1','friction-v1')
ALIGNED_ENVIRONMENTS=('contact-v1','friction-v1')
ENVIRONMENT_IDS={'legacy-v3':'LunarLander-v3','contact-v1':CONTACT_ENV_ID,'friction-v1':FRICTION_ENV_ID}
LANDING_FRICTION=2.0


def contact_parameters(version):
    if version not in ENVIRONMENT_VERSIONS:
        raise ValueError(f'Unknown environment version: {version}')
    return dict(terrain_friction=LANDING_FRICTION if version=='friction-v1' else .1,
                leg_friction=LANDING_FRICTION if version=='friction-v1' else .2,
                leg_restitution=0.,contact_mode='finite Coulomb friction; no position lock')


class CountedContactDetector(ContactDetector):
    """A leg remains grounded until its last ground contact ends."""
    def __init__(self,env):
        super().__init__(env)
        self.active_contacts=[set(),set()]

    def _indices(self,contact):
        bodies=[contact.fixtureA.body,contact.fixtureB.body]
        if self.env.moon not in bodies:
            return []
        return [i for i,leg in enumerate(self.env.legs) if leg in bodies]

    def _sync_flags(self):
        for i,leg in enumerate(self.env.legs):
            leg.ground_contact=bool(self.active_contacts[i])

    def BeginContact(self,contact):
        # Preserve upstream body collision/game_over behavior.
        super().BeginContact(contact)
        for i in self._indices(contact):
            self.active_contacts[i].add(int(contact.this))
        self._sync_flags()

    def EndContact(self,contact):
        super().EndContact(contact)
        for i in self._indices(contact):
            self.active_contacts[i].discard(int(contact.this))
        self._sync_flags()


class ContactLunarLander(LunarLander):
    environment_version='contact-v1'

    def reset(self,*,seed=None,options=None):
        obs,info=super().reset(seed=seed,options=options)
        return obs,{**info,'environment_version':self.environment_version}

    def step(self,action):
        assert self.lander is not None,'Call reset before step'
        # Upstream reset creates a fresh world/listener, then dispatches self.step.
        # Install here BEFORE that first world.Step, not after reset has returned.
        if not isinstance(self.world.contactListener_keepref,CountedContactDetector):
            detector=CountedContactDetector(self)
            self.world.contactListener_keepref=detector
            self.world.contactListener=detector
        obs,reward,terminated,truncated,info=super().step(action)
        counts=[len(s) for s in self.world.contactListener_keepref.active_contacts]
        return obs,reward,terminated,truncated,{**info,
            'environment_version':self.environment_version,
            'left_contact_count':counts[0],'right_contact_count':counts[1]}


if CONTACT_ENV_ID not in gym.registry:
    gym.register(id=CONTACT_ENV_ID,entry_point='lunarlander.contact_env:ContactLunarLander',
                 max_episode_steps=1000,reward_threshold=200)


class FrictionLunarLander(ContactLunarLander):
    """Increase foot/ground friction before the first physics step of each reset.

    Engines, leg joints, terrain, collision failure and wind gating are unchanged.
    Finite friction permits impacts, pivoting and liftoff; it never welds a leg.
    """
    environment_version='friction-v1'

    def step(self, action):
        if getattr(self,'_friction_world',None) is not self.world:
            for body in (self.moon,*self.legs):
                for fixture in body.fixtures:
                    fixture.friction=LANDING_FRICTION
            self._friction_world=self.world
        observation,reward,terminated,truncated,info=super().step(action)
        return observation,reward,terminated,truncated,{**info,'contact_parameters':contact_parameters(self.environment_version)}


if FRICTION_ENV_ID not in gym.registry:
    gym.register(id=FRICTION_ENV_ID,entry_point='lunarlander.contact_env:FrictionLunarLander',
                 max_episode_steps=1000,reward_threshold=200)
