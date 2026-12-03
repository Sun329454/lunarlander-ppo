"""Version-2 read-only landing metrics; legacy flags/rewards are unchanged."""
from .common import episode, make_env
from .landing import landing_state


def measured_episode(policy,seed,scenario='nominal',trace=False,env=None,on_step=None):
    own_env=env is None
    env=make_env(scenario) if own_env else env
    try:
        result,rows=episode(policy,seed,scenario,trace=trace,env=env,on_step=on_step)
        raw=env.unwrapped
        state=landing_state(raw, [result['final_x']], bool(result['success']), bool(result['timeout']))
        center=bool(state['center_in_pad']); physical=bool(state['physical_pad_success'])
        result.update(**{k:v for k,v in state.items() if k not in ('success','crashed','out_of_bounds')},
            physical_outcome='physical_pad_landing' if physical else
                'stable_center_outside' if result['success'] and not center else
                'stable_center_inside_missing_physical_contact' if result['success'] else result['outcome'])
        return result,rows
    finally:
        if own_env:
            env.close()
