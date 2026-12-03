"""Read-only foot/terrain contact telemetry in Box2D world units."""
import math
from gymnasium.envs.box2d.lunar_lander import FPS
from .measurement import measured_episode


def contact_sample(raw):
    speeds,points,coefficients=[],[],[]
    for leg in raw.legs:
        for edge in leg.contacts:
            contact=edge.contact
            if edge.other!=raw.moon or not contact.touching:
                continue
            manifold=contact.worldManifold
            nx,ny=manifold.normal
            coefficients.append(float(contact.friction))
            for point in manifold.points[:contact.manifold.pointCount]:
                velocity=leg.GetLinearVelocityFromWorldPoint(point)-raw.moon.GetLinearVelocityFromWorldPoint(point)
                speeds.append(abs(-ny*velocity.x+nx*velocity.y))
                points.append(tuple(float(v) for v in point))
    return dict(slip_speed=max(speeds,default=0.),points=points,friction=coefficients)


def contact_episode(policy,seed,scenario,env,on_step=None):
    stats=dict(first_contact_center_x_m=None,first_contact_points_in_pad=None,
        first_contact_center_in_pad=None,contact_frames=0,contact_slip_estimate_m=0.,
        peak_contact_slip_speed_m_s=0.,post_contact_center_path_m=0.,liftoff_events=0,
        airborne_steps_after_contact=0,max_abs_angle_after_contact=0.)
    prior_x=None; had_contact=False; was_contact=False
    def sample(environment,row):
        nonlocal prior_x,had_contact,was_contact
        raw=environment.unwrapped; current=contact_sample(raw)
        touching=bool(current['points']); x=float(raw.lander.position.x)
        if touching and not had_contact:
            stats['first_contact_center_x_m']=x
            stats['first_contact_center_in_pad']=int(raw.helipad_x1<=x<=raw.helipad_x2)
            stats['first_contact_points_in_pad']=int(all(raw.helipad_x1<=p[0]<=raw.helipad_x2 for p in current['points']))
            had_contact=True
        if had_contact:
            if prior_x is not None: stats['post_contact_center_path_m']+=abs(x-prior_x)
            stats['max_abs_angle_after_contact']=max(stats['max_abs_angle_after_contact'],abs(float(raw.lander.angle)))
            stats['airborne_steps_after_contact']+=int(not touching)
            stats['liftoff_events']+=int(was_contact and not touching)
            prior_x=x
        if touching:
            stats['contact_frames']+=1
            stats['contact_slip_estimate_m']+=current['slip_speed']/FPS
            stats['peak_contact_slip_speed_m_s']=max(stats['peak_contact_slip_speed_m_s'],current['slip_speed'])
        was_contact=touching
        if on_step is not None:
            on_step(environment,row)
    result,_=measured_episode(policy,seed,scenario,env=env,on_step=sample)
    result.update(stats)
    result['first_contact_outside_then_pad']=int(result['physical_pad_success'] and stats['first_contact_points_in_pad']==0)
    result['center_outside_then_pad']=int(result['physical_pad_success'] and stats['first_contact_center_in_pad']==0)
    return result
