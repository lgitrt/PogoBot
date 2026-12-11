"""Build the MuJoCo model from its XML template and user parameters."""
from dataclasses import fields
import math
from pathlib import Path
from string import Template

import mujoco

from robot_parameters import RobotParameters
from motor_limits import EDULITE, L7015, MOTOR_CALLBACK_LOCK, RS05, install_motor_gain, motor_gain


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
                                 "link_wall_thickness", "link_infill_fraction",
                                 "joint_damping", "sliding_friction", "torsional_friction",
                                 "rolling_friction") and not field.name.endswith(
                                     ("_rotor_inertia", "_frictionloss")) and value <= 0:
            raise ValueError(f"{field.name} must be positive")
        elif (field.name in ("hip_pitch_motor_lateral_offset", "link_wall_thickness", "link_infill_fraction",
                             "joint_damping", "sliding_friction",
                             "torsional_friction", "rolling_friction")
              or field.name.endswith(("_rotor_inertia", "_frictionloss"))) and value < 0:
            raise ValueError(f"{field.name} must be non-negative")

    if not 0 <= params.link_infill_fraction <= 1:
        raise ValueError("link_infill_fraction must be between 0 and 1")
    if params.link_wall_thickness > params.link_radius:
        raise ValueError("link_wall_thickness must not exceed link_radius")
    if params.link_wall_thickness == 0 and params.link_infill_fraction == 0:
        raise ValueError("a printed link must have nonzero wall thickness or infill")
    if not 15 <= params.supply_voltage <= 24:
        raise ValueError("fixed supply_voltage must be 15-24 V for the selected RobStride and L-7015 motors")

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
    inner_radius = params.link_radius - params.link_wall_thickness
    link_mass_per_meter = (params.link_material_density * math.pi
                           * (params.link_radius**2 - (1 - params.link_infill_fraction) * inner_radius**2))
    values.update(
        half_track=params.track_width / 2,
        negative_half_track=-params.track_width / 2,
        negative_pitch_offset=-params.hip_pitch_motor_lateral_offset,
        negative_upper_length=-upper,
        negative_lower_length=-lower,
        upper_link_mass=upper * link_mass_per_meter,
        lower_link_mass=lower * link_mass_per_meter,
        hip_motor_half_length=params.hip_motor_length / 2,
        knee_motor_half_length=params.knee_motor_length / 2,
        wheel_half_width=params.wheel_width / 2,
        wheel_motor_half_width=params.wheel_motor_width / 2,
        root_height=height + params.wheel_radius,
        start_hip_pitch=hip,
        start_knee=knee,
    )
    for joint in ("hip_roll", "hip_pitch", "knee", "wheel"):
        values[f"{joint}_armature"] = (getattr(params, f"{joint}_rotor_inertia")
                                        * getattr(params, f"{joint}_gear_ratio")**2)
    for joint, motor_id, motor in (("hip_roll", 0, EDULITE), ("hip_pitch", 1, RS05),
                                   ("knee", 1, RS05), ("wheel", 2, L7015)):
        values[f"{joint}_motor_id"] = motor_id
        values[f"{joint}_peak_torque"] = motor.peak_torque
    xml = Template(TEMPLATE_PATH.read_text(encoding="utf-8")).substitute(values)
    with MOTOR_CALLBACK_LOCK:
        existing = mujoco.get_mjcb_act_gain()
        if existing is not None and existing is not motor_gain:
            raise RuntimeError("Cannot install PogoBot motor limits: another MuJoCo actuator-gain callback is active")
        # MuJoCo XML compilation invokes callbacks before Python model wrappers exist.
        if existing is motor_gain:
            mujoco.set_mjcb_act_gain(None)
        try:
            model = mujoco.MjModel.from_xml_string(xml)
        finally:
            if existing is motor_gain:
                mujoco.set_mjcb_act_gain(motor_gain)
        install_motor_gain()
    return model
