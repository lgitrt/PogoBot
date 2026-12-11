"""Approximate motor output torque envelopes for the MuJoCo torque actuators."""
from dataclasses import dataclass
import math
import threading

import mujoco
import numpy as np


@dataclass(frozen=True)
class MotorEnvelope:
    name: str
    peak_torque: float
    reference_voltage: float
    # Hand-digitized output-shaft motoring envelope: (speed rpm, torque Nm).
    curve: tuple[tuple[float, float], ...]


RS05 = MotorEnvelope(
    "RobStride 05", 5.5, 48.0,
    ((0, 5.5), (70, 5.5), (150, 5), (250, 4.2), (300, 3.7),
     (350, 2.9), (420, 2.2), (460, 1.5), (475, 0.5), (480, 0)),
)
EDULITE = MotorEnvelope(
    "RobStride 05 EduLite", 6.0, 48.0,
    ((0, 6), (30, 6), (100, 5.6), (200, 4.9), (270, 4),
     (300, 3.2), (370, 2), (400, 1), (430, 0)),
)
L7015 = MotorEnvelope("MyActuator RMD-L-7015", 3.8, 24.0, ())
MOTORS = (EDULITE, RS05, L7015)
# MuJoCo callbacks are process-global. The viewer holds this lock while stepping.
MOTOR_CALLBACK_LOCK = threading.RLock()


def motoring_torque_limit(motor: MotorEnvelope, voltage: float, speed_rad_s: float) -> float:
    """Approximate available output torque while torque and motion have the same sign."""
    rpm = abs(speed_rad_s) * 60 / (2 * math.pi)
    if motor is L7015:
        # Linear fit to 24 V no-load (805 rpm) and rated (580 rpm, 1 Nm) data.
        return min(motor.peak_torque, max(0.0, (805 * voltage / 24 - rpm) / 225))
    speeds, torques = zip(*motor.curve)
    speed_at_reference = rpm * motor.reference_voltage / voltage
    return float(np.interp(speed_at_reference, speeds, torques, left=motor.peak_torque, right=0.0))


def motor_gain(model: mujoco.MjModel, data: mujoco.MjData, actuator: int) -> float:
    motor = MOTORS[int(model.actuator_user[actuator, 0])]
    voltage = float(model.actuator_user[actuator, 1])
    requested = float(np.clip(data.ctrl[actuator], -motor.peak_torque, motor.peak_torque))
    speed = float(data.actuator_velocity[actuator])
    if requested == 0:
        return 1.0
    limit = (motor.peak_torque if requested * speed < 0
             else motoring_torque_limit(motor, voltage, speed))
    return min(1.0, limit / abs(requested))


def install_motor_gain() -> None:
    existing = mujoco.get_mjcb_act_gain()
    if existing is not None and existing is not motor_gain:
        raise RuntimeError("Cannot install PogoBot motor limits: another MuJoCo actuator-gain callback is active")
    mujoco.set_mjcb_act_gain(motor_gain)
