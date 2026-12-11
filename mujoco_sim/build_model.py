"""Build the MuJoCo model from its XML template and user parameters."""
from dataclasses import fields
import math
from pathlib import Path
from string import Template

import mujoco

from robot_parameters import RobotParameters


TEMPLATE_PATH = Path(__file__).with_name("robot.xml")


def build_model(params: RobotParameters) -> mujoco.MjModel:
    for field in fields(params):
        value = getattr(params, field.name)
        if isinstance(value, tuple):
            if len(value) != 2 or not all(math.isfinite(x) for x in value) or value[0] >= value[1]:
                raise ValueError(f"{field.name} must be a finite, increasing (min, max) pair")
        elif not math.isfinite(value):
            raise ValueError(f"{field.name} must be finite")
        elif field.name not in ("body_com_above_hip", "hip_pitch_motor_lateral_offset",
                                 "joint_damping", "sliding_friction", "torsional_friction",
                                 "rolling_friction") and not field.name.endswith(
                                     ("_rotor_inertia", "_frictionloss")) and value <= 0:
            raise ValueError(f"{field.name} must be positive")
        elif (field.name in ("hip_pitch_motor_lateral_offset", "joint_damping", "sliding_friction",
                             "torsional_friction", "rolling_friction")
              or field.name.endswith(("_rotor_inertia", "_frictionloss"))) and value < 0:
            raise ValueError(f"{field.name} must be non-negative")

    upper, lower, height = params.upper_leg_length, params.lower_leg_length, params.starting_hip_height
    if not abs(upper - lower) < height < upper + lower:
        raise ValueError("starting_hip_height must be strictly between the difference and sum of leg lengths")
    hip = math.acos((upper**2 + height**2 - lower**2) / (2 * upper * height))
    knee = -math.acos((height**2 - upper**2 - lower**2) / (2 * upper * lower))
    if not (params.hip_roll_range[0] <= 0 <= params.hip_roll_range[1]
            and params.hip_pitch_range[0] <= hip <= params.hip_pitch_range[1]
            and params.knee_range[0] <= knee <= params.knee_range[1]):
        raise ValueError("starting pose is outside the configured joint ranges")

    values = {field.name: getattr(params, field.name) for field in fields(params)}
    for name in ("hip_roll_range", "hip_pitch_range", "knee_range"):
        values[name] = " ".join(str(x) for x in values[name])
    values.update(
        half_track=params.track_width / 2,
        negative_half_track=-params.track_width / 2,
        negative_pitch_offset=-params.hip_pitch_motor_lateral_offset,
        negative_upper_length=-upper,
        negative_lower_length=-lower,
        upper_link_mass=upper * params.link_mass_per_meter,
        lower_link_mass=lower * params.link_mass_per_meter,
        wheel_half_width=params.wheel_width / 2,
        wheel_motor_half_width=params.wheel_motor_width / 2,
        root_height=height + params.wheel_radius,
        start_hip_pitch=hip,
        start_knee=knee,
    )
    for joint in ("hip_roll", "hip_pitch", "knee", "wheel"):
        values[f"{joint}_armature"] = (getattr(params, f"{joint}_rotor_inertia")
                                        * getattr(params, f"{joint}_gear_ratio")**2)
    xml = Template(TEMPLATE_PATH.read_text(encoding="utf-8")).substitute(values)
    return mujoco.MjModel.from_xml_string(xml)
