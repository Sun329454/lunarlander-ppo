"""One physical landing definition shared by reward and evaluation."""


def ground_contacts(leg, ground):
    return sum(bool(edge.contact.touching) and edge.other == ground for edge in leg.contacts)


def landing_state(raw, observation, terminated, truncated=False):
    """Center-in-pad and real ground contacts; does not imply a soft first impact.

    A TimeLimit truncation alone is not success. A natural termination occurring
    on the time-limit step still counts if the physical success conditions hold.
    """
    crashed = bool(raw.game_over)
    out = abs(float(observation[0])) >= 1.
    stable = bool(terminated and not raw.lander.awake and not crashed and not out)
    center = bool(raw.helipad_x1 <= raw.lander.position.x <= raw.helipad_x2)
    left, right = [ground_contacts(leg, raw.moon) for leg in raw.legs]
    physical = bool(stable and center and left > 0 and right > 0)
    return dict(success=int(stable), crashed=int(crashed), out_of_bounds=int(out),
                center_in_pad=int(center), physical_left_contacts=left, physical_right_contacts=right,
                physical_pad_success=int(physical), stable_center_outside=int(stable and not center))
