"""Editable parameters for the schematic robot. SI units unless otherwise noted."""
from dataclasses import dataclass


@dataclass(frozen=True)
class RobotParameters:
    # Geometry: symmetric legs, distances in meters.
    upper_leg_length: float = 0.15
    lower_leg_length: float = 0.15
    track_width: float = 0.15
    wheel_radius: float = 0.05
    wheel_width: float = 0.024
    starting_hip_height: float = 0.27  # hip to wheel axle, not ground

    # Body box dimensions are half-sizes; its center is also its assumed CoM.
    body_half_length: float = 0.065
    body_half_width: float = 0.055
    body_half_height: float = 0.04
    body_com_above_hip: float = 0.03
    link_radius: float = 0.008
    link_wall_thickness: float = 0.0012    # [m] assumed printed perimeter thickness
    link_infill_fraction: float = 0.40     # fraction of the inner cross-section
    link_material_density: float = 1220.0  # [kg/m^3] Bambu Studio PLA-CF profile
    hip_motor_radius: float = 0.023
    hip_motor_length: float = 0.044
    hip_pitch_motor_lateral_offset: float = 0.025
    knee_motor_radius: float = 0.023
    knee_motor_length: float = 0.044
    wheel_motor_radius: float = 0.0345
    wheel_motor_width: float = 0.0339

    # Masses in kg: body includes frame, battery and electronics, but not motors.
    body_mass: float = 0.6
    wheel_mass: float = 0.1  # tire and rim, not motor
    hip_roll_motor_mass: float = 0.242
    hip_pitch_motor_mass: float = 0.191
    knee_motor_mass: float = 0.191
    wheel_motor_mass: float = 0.36

    # Motor-side rotor inertia [kg m^2] and built-in reduction ratio.
    # RobStride values are estimates, not published measurements; L-7015 value is from its datasheet.
    hip_roll_rotor_inertia: float = 2.6641057505e-5   # EduLite
    hip_roll_gear_ratio: float = 9.0
    hip_pitch_rotor_inertia: float = 1.7957593185e-5  # RS05
    hip_pitch_gear_ratio: float = 7.75
    knee_rotor_inertia: float = 1.7957593185e-5       # RS05
    knee_gear_ratio: float = 7.75
    wheel_rotor_inertia: float = 9.33e-5             # L-7015, direct drive
    wheel_gear_ratio: float = 1.0

    supply_voltage: float = 22.2  # [V] fixed ideal supply, NOT a modeled 6S battery

    # Approximate simulation settings, not measured hardware limits.
    timestep: float = 0.002
    gravity: float = 9.81
    joint_damping: float = 0.02        # [N m s/rad], assumed for every joint
    # Output-side friction losses [N m]; zero means unknown/unmodeled, not frictionless hardware.
    hip_roll_frictionloss: float = 0.0
    hip_pitch_frictionloss: float = 0.0
    knee_frictionloss: float = 0.0
    wheel_frictionloss: float = 0.0
    sliding_friction: float = 0.8
    torsional_friction: float = 0.01
    rolling_friction: float = 0.001
    hip_roll_range: tuple[float, float] = (-0.8, 0.8)  # radians
    hip_pitch_range: tuple[float, float] = (-2.0, 2.0)
    knee_range: tuple[float, float] = (-2.6, 0.1)


@dataclass(frozen=True)
class ScenarioParameters:
    """Targets for the experimental, torque-limited scenario controller."""

    driving_speed: float = 1.0             # [m/s], also used for crouched driving
    turning_radius: float = 1.0            # [m], left turn
    crouching_hip_height: float = 0.18     # [m] nominal hip-to-wheel-axle height
    walking_speeds: tuple[float, float] = (0.1, 0.2)  # [m/s]
    walking_swing_clearance: float = 0.05  # [m] tire bottom above flat ground
    jump_wheel_clearance: float = 0.10      # [m] both tire bottoms, simultaneously
    scenario_duration: float = 8.0         # [s]
    walking_period: float = 1.0            # [s] full alternating-leg cycle
