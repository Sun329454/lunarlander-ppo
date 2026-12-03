"""Versioned contact-state repair without patching installed Gymnasium."""
import gymnasium as gym
from gymnasium.envs.box2d.lunar_lander import LunarLander,ContactDetector

CONTACT_ENV_ID='LunarLanderContact-v1'
ENVIRONMENT_VERSIONS=('legacy-v3','contact-v1')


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
