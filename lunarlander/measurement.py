"""Version-2 read-only landing metrics; legacy flags/rewards are unchanged."""
from .common import episode, make_env
from .audit_contacts import ground_contacts


def measured_episode(policy,seed,scenario='nominal',trace=False,env=None,on_step=None):
    own_env=env is None
    env=make_env(scenario) if own_env else env
    try:
        result,rows=episode(policy,seed,scenario,trace=trace,env=env,on_step=on_step)
        raw=env.unwrapped
        center=bool(raw.helipad_x1<=raw.lander.position.x<=raw.helipad_x2)
        left,right=[ground_contacts(leg,raw.moon) for leg in raw.legs]
        physical=bool(result['success'] and center and left>0 and right>0)
        result.update(center_in_pad=int(center),physical_left_contacts=left,physical_right_contacts=right,
            physical_pad_success=int(physical),stable_center_outside=int(result['success'] and not center),
            physical_outcome='physical_pad_landing' if physical else
                'stable_center_outside' if result['success'] and not center else
                'stable_center_inside_missing_physical_contact' if result['success'] else result['outcome'])
        return result,rows
    finally:
        if own_env:
            env.close()
