"""Experimental, torque-limited task scenarios and motor-load reporting."""
import argparse
import csv
from dataclasses import dataclass, replace
import math
from pathlib import Path
import threading
import time

import mujoco
import numpy as np

from motor_limits import MOTOR_CALLBACK_LOCK
from robot_parameters import RobotParameters, ScenarioParameters
from view_start import load_start


SCENARIOS = ("turn", "crouch", "walk_slow", "walk_fast", "jump", "stand")
SIDES = ("left", "right")
JOINTS = ("hip_roll", "hip_pitch", "knee", "wheel")


def _validate_targets(robot: RobotParameters, targets: ScenarioParameters) -> None:
    for name in ("driving_speed", "turning_radius", "crouching_hip_height",
                 "walking_swing_clearance", "jump_wheel_clearance",
                 "scenario_duration", "walking_period"):
        value = getattr(targets, name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if (len(targets.walking_speeds) != 2 or
            not all(math.isfinite(speed) and speed > 0 for speed in targets.walking_speeds) or
            targets.walking_speeds[0] > targets.walking_speeds[1]):
        raise ValueError("walking_speeds must be two positive, increasing speeds")
    min_height = abs(robot.upper_leg_length - robot.lower_leg_length)
    max_height = robot.upper_leg_length + robot.lower_leg_length
    if not min_height < targets.crouching_hip_height < max_height:
        raise ValueError("crouching_hip_height must be reachable by the leg")
    if targets.walking_swing_clearance >= robot.starting_hip_height - min_height:
        raise ValueError("walking_swing_clearance must leave a reachable leg height")


def _leg_angles(robot: RobotParameters, height: float, forward: float) -> tuple[float, float]:
    """Desired joint angles for a wheel position relative to the hip."""
    upper, lower = robot.upper_leg_length, robot.lower_leg_length
    distance = math.hypot(height, forward)
    distance = min(max(distance, abs(upper - lower) + 1e-6), upper + lower - 1e-6)
    hip = (math.acos(np.clip((upper**2 + distance**2 - lower**2) / (2 * upper * distance), -1, 1))
           - math.atan2(forward, height))
    knee = -math.acos(np.clip((distance**2 - upper**2 - lower**2) / (2 * upper * lower), -1, 1))
    return (float(np.clip(hip, *robot.hip_pitch_range)),
            float(np.clip(knee, *robot.knee_range)))


def _geom_bottom(model: mujoco.MjModel, data: mujoco.MjData, geom: int) -> float:
    rotation = data.geom_xmat[geom].reshape(3, 3)
    size = model.geom_size[geom]
    kind = model.geom_type[geom]
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        extent = float(np.abs(rotation[2, :]) @ size)
    elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        axis_z = abs(float(rotation[2, 2]))
        extent = size[0] * math.sqrt(max(0.0, 1 - axis_z**2)) + size[1] * axis_z
    elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        extent = size[0] + size[1] * abs(float(rotation[2, 2]))
    elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        extent = size[0]
    else:
        raise ValueError(f"Unsupported robot geometry type: {kind}")
    return float(data.geom_xpos[geom, 2] - extent)


def set_fallen_start(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Place the robot on its side without penetrating the floor."""
    data.qpos[3:7] = [math.sqrt(0.5), math.sqrt(0.5), 0, 0]
    data.qpos[2] = 0
    mujoco.mj_forward(model, data)
    ground = model.geom("ground").id
    bottom = min(_geom_bottom(model, data, geom) for geom in range(model.ngeom) if geom != ground)
    data.qpos[2] = -bottom + 0.0001
    mujoco.mj_forward(model, data)


def _wheel_contacts(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[bool, bool]:
    ground = model.geom("ground").id
    touching = set()
    for contact in data.contact:
        if contact.geom1 == ground:
            touching.add(contact.geom2)
        elif contact.geom2 == ground:
            touching.add(contact.geom1)
    return (model.geom("left_tire").id in touching, model.geom("right_tire").id in touching)


def _nonwheel_ground_contact(model: mujoco.MjModel, data: mujoco.MjData) -> bool:
    ground = model.geom("ground").id
    tires = {model.geom(f"{side}_tire").id for side in SIDES}
    for contact in data.contact:
        if contact.geom1 == ground and contact.geom2 not in tires:
            return True
        if contact.geom2 == ground and contact.geom1 not in tires:
            return True
    return False


def _jump_qualifies(upright: bool, airborne: bool, clearances: np.ndarray, knees: np.ndarray,
                    takeoff_knees: np.ndarray, target: float) -> bool:
    return bool(upright and airborne and np.all(clearances >= target)
                and np.all(knees <= takeoff_knees - 0.1))


def _body_state(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[float, float, float, float, float]:
    torso = model.body("torso").id
    rotation = data.xmat[torso].reshape(3, 3)
    roll = math.atan2(-rotation[1, 2], rotation[2, 2])
    pitch = math.atan2(rotation[0, 2], math.hypot(rotation[1, 2], rotation[2, 2]))
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    forward_speed = float(data.qvel[0] * math.cos(yaw) + data.qvel[1] * math.sin(yaw))
    velocity = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, torso, velocity, 0)
    return roll, pitch, forward_speed, float(velocity[1]), float(velocity[2])


class TaskController:
    """A deliberately simple baseline controller, not a trained policy."""

    def __init__(self, scenario: str, robot: RobotParameters, targets: ScenarioParameters):
        self.scenario = scenario
        self.robot = robot
        self.targets = targets
        self.jump_launched = False

    def command(self, model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
        roll, pitch, speed, pitch_rate, yaw_rate = _body_state(model, data)
        upright = math.cos(roll) * math.cos(pitch) > 0.7
        target_speed = 0.0
        target_yaw_rate = 0.0
        height = self.robot.starting_hip_height
        if self.scenario == "turn":
            target_speed = self.targets.driving_speed * min(data.time / 2, 1)
            target_yaw_rate = target_speed / self.targets.turning_radius
        elif self.scenario == "crouch":
            height = self.targets.crouching_hip_height
            target_speed = self.targets.driving_speed * min(data.time / 2, 1)
        elif self.scenario.startswith("walk_"):
            index = 0 if self.scenario == "walk_slow" else 1
            target_speed = self.targets.walking_speeds[index] * min(data.time / 2, 1)
        elif self.scenario == "jump":
            height = self.targets.crouching_hip_height
            if (data.time >= 1.0 and data.ncon == 0
                    and all(_geom_bottom(model, data, model.geom(f"{side}_tire").id) > 0.002
                            for side in SIDES)):
                self.jump_launched = True
            if 1.0 <= data.time < 1.6 and not self.jump_launched:
                height = self.robot.upper_leg_length + self.robot.lower_leg_length - 0.003

        if self.scenario in ("crouch", "jump") and data.time < 0.8:
            fraction = data.time / 0.8
            smooth = fraction * fraction * (3 - 2 * fraction)
            height = self.robot.starting_hip_height + smooth * (height - self.robot.starting_hip_height)

        # Balance the whole robot's center of mass over the wheel axle.
        torso = model.body("torso").id
        heading = data.xmat[torso].reshape(3, 3)[:2, 0]
        heading = heading / max(float(np.linalg.norm(heading)), 1e-6)
        axle = (data.geom("left_tire").xpos + data.geom("right_tire").xpos) / 2
        com = data.subtree_com[torso]
        lean = math.atan2(float((com[:2] - axle[:2]) @ heading), float(com[2] - axle[2]))
        wheel_torque = 20.0 * lean + pitch_rate + 4.0 * (speed - target_speed)
        yaw_torque = 0.20 * (target_yaw_rate - yaw_rate)
        command = np.zeros(model.nu)
        for side_index, side in enumerate(SIDES):
            swing_height = 0.0
            forward = 0.0
            if self.scenario.startswith("walk_") and data.time >= 1.0:
                phase = ((data.time - 1.0) / self.targets.walking_period + side_index * 0.5) % 1.0
                stride = target_speed * self.targets.walking_period / 2
                if phase < 0.5:
                    swing_height = self.targets.walking_swing_clearance * math.sin(math.pi * phase * 2)
                    forward = -stride / 2 + stride * phase * 2
                else:
                    forward = stride / 2 - stride * (phase - 0.5) * 2
            hip_target, knee_target = _leg_angles(self.robot, height - swing_height, forward)
            roll_target = float(np.clip(1.0 * roll, *self.robot.hip_roll_range))
            for joint, target, kp, kd in (
                ("hip_roll", roll_target, 12.0, 0.35),
                ("hip_pitch", hip_target, 18.0, 0.45),
                ("knee", knee_target, 18.0, 0.45),
            ):
                joint_data = data.joint(f"{side}_{joint}")
                actuator = model.actuator(f"{side}_{joint}").id
                command[actuator] = kp * (target - float(joint_data.qpos[0])) - kd * float(joint_data.qvel[0])
                if self.scenario == "jump" and joint == "hip_pitch" and data.time < 1.6:
                    command[actuator] += 8.0 * pitch + pitch_rate
            # Disable wheel balancing when the body is too far from upright.
            command[model.actuator(f"{side}_wheel").id] = (
                wheel_torque + (-yaw_torque if side == "left" else yaw_torque)) if upright else 0.0
        return command


@dataclass
class ScenarioResult:
    scenario: str
    passed: bool
    detail: str
    peak_torque: np.ndarray
    rms_torque: np.ndarray
    peak_speed: np.ndarray
    torque_at_peak_speed: np.ndarray
    speed_at_peak_torque: np.ndarray
    peak_request: np.ndarray
    saturation_fraction: np.ndarray
    samples: list[dict[str, float]]


def run_scenario(scenario: str, robot: RobotParameters, targets: ScenarioParameters) -> ScenarioResult:
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario}")
    _validate_targets(robot, targets)
    with MOTOR_CALLBACK_LOCK:
        model, data = load_start(robot)
        if scenario == "stand":
            set_fallen_start(model, data)
        controller = TaskController(scenario, robot, targets)
        steps = math.ceil(targets.scenario_duration / model.opt.timestep)
        peak_torque = np.zeros(model.nu)
        torque_sq = np.zeros(model.nu)
        peak_speed = np.zeros(model.nu)
        torque_at_peak_speed = np.zeros(model.nu)
        speed_at_peak_torque = np.zeros(model.nu)
        peak_request = np.zeros(model.nu)
        saturated = np.zeros(model.nu)
        samples = []
        max_both_clearance = 0.0
        jump_reached = False
        jump_landing_run = 0.0
        jump_landed = False
        jump_crashed = False
        max_matching_run = 0.0
        matching_run = 0.0
        swing_at_speed = np.zeros(2)
        swing_with_support = np.zeros(2)
        takeoff_knees = None
        retracted = False
        jump_flight_started = False
        closest_turn = None
        closest_turn_error = math.inf
        max_upright_speed = 0.0
        tire_ids = [model.geom(f"{side}_tire").id for side in SIDES]
        timestep = model.opt.timestep
        for _ in range(steps):
            request = controller.command(model, data)
            data.ctrl[:] = request
            previous_time = data.time
            mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
            force = data.actuator_force.copy()
            joint_speed = data.actuator_velocity.copy()
            if (data.time <= previous_time or not np.all(np.isfinite(data.qpos)) or
                    not np.all(np.isfinite(force))):
                raise RuntimeError(f"MuJoCo simulation became unstable at {previous_time:.3f} s")
            torque_abs = np.abs(force)
            speed_abs = np.abs(joint_speed)
            torque_peak = torque_abs > peak_torque
            speed_peak = speed_abs > peak_speed
            speed_at_peak_torque[torque_peak] = joint_speed[torque_peak]
            torque_at_peak_speed[speed_peak] = force[speed_peak]
            peak_torque = np.maximum(peak_torque, torque_abs)
            peak_speed = np.maximum(peak_speed, speed_abs)
            peak_request = np.maximum(peak_request, np.abs(request))
            torque_sq += force**2
            saturated += np.abs(request - force) > 1e-6
            roll, pitch, speed, pitch_rate, yaw_rate = _body_state(model, data)
            yaw = math.atan2(data.xmat[model.body("torso").id].reshape(3, 3)[1, 0],
                             data.xmat[model.body("torso").id].reshape(3, 3)[0, 0])
            lateral_speed = float(-data.qvel[0] * math.sin(yaw) + data.qvel[1] * math.cos(yaw))
            clearances = np.array([_geom_bottom(model, data, geom) for geom in tire_ids])
            contacts = _wheel_contacts(model, data)
            nonwheel_contact = _nonwheel_ground_contact(model, data)
            upright = math.cos(roll) * math.cos(pitch) >= math.cos(math.radians(15))
            airborne = data.ncon == 0
            if upright:
                max_upright_speed = max(max_upright_speed, speed)
                for side_index in range(2):
                    if contacts[1 - side_index]:
                        swing_with_support[side_index] = max(swing_with_support[side_index], clearances[side_index])
            takeoff_posture = abs(roll) < math.radians(45) and abs(pitch) < math.radians(45)
            if (scenario == "jump" and data.time >= 1.0 and takeoff_posture and all(contacts)
                    and not jump_flight_started):
                takeoff_knees = np.array([float(data.joint(f"{side}_knee").qpos[0]) for side in SIDES])
            if scenario == "jump" and takeoff_knees is not None:
                if airborne and (jump_flight_started or min(clearances) > 0.002):
                    jump_flight_started = True
                    if upright:
                        max_both_clearance = max(max_both_clearance, float(min(clearances)))
                        knees = np.array([float(data.joint(f"{side}_knee").qpos[0]) for side in SIDES])
                        if _jump_qualifies(upright, airborne, clearances, knees,
                                           takeoff_knees, targets.jump_wheel_clearance):
                            jump_reached = True
                            retracted = True
            if jump_reached and not jump_landed and nonwheel_contact:
                jump_crashed = True
            stable_landing = (upright and all(contacts) and abs(speed) < 0.1 and
                              abs(lateral_speed) < 0.1 and abs(float(data.qvel[2])) < 0.1 and
                              abs(float(data.qvel[3])) < 0.5 and abs(pitch_rate) < 0.5 and abs(yaw_rate) < 0.5)
            if jump_reached and not jump_crashed and stable_landing:
                jump_landing_run += timestep
                jump_landed = jump_landing_run >= 0.5
            else:
                jump_landing_run = 0.0
            if scenario == "turn":
                target_speed = targets.driving_speed
                radius = speed / yaw_rate if abs(yaw_rate) > 1e-6 else math.inf
                turn_error = max(abs(speed - target_speed) / target_speed,
                                 abs(radius - targets.turning_radius) / targets.turning_radius)
                if upright and turn_error < closest_turn_error:
                    closest_turn_error = turn_error
                    closest_turn = (speed, radius)
                matched = (upright and all(contacts) and not nonwheel_contact and
                           abs(speed - target_speed) <= 0.1 * target_speed and
                           abs(radius - targets.turning_radius) <= 0.15 * targets.turning_radius and
                           abs(lateral_speed) <= 0.1 * target_speed)
            elif scenario == "crouch":
                target_speed = targets.driving_speed
                hip_height = float(data.qpos[2]) - robot.wheel_radius
                matched = (upright and all(contacts) and not nonwheel_contact and
                           abs(speed - target_speed) <= 0.1 * target_speed and
                           abs(hip_height - targets.crouching_hip_height) <= 0.02)
            elif scenario.startswith("walk_"):
                target_speed = targets.walking_speeds[0 if scenario == "walk_slow" else 1]
                matched = (upright and any(contacts) and not nonwheel_contact and
                           abs(speed - target_speed) <= 0.2 * target_speed)
                if matched:
                    for side_index in range(2):
                        if contacts[1 - side_index]:
                            swing_at_speed[side_index] = max(swing_at_speed[side_index], clearances[side_index])
            elif scenario == "stand":
                matched = (upright and all(contacts) and not nonwheel_contact and abs(speed) < 0.1 and
                           abs(lateral_speed) < 0.1 and abs(float(data.qvel[2])) < 0.1 and
                           abs(float(data.qvel[3])) < 0.5 and abs(pitch_rate) < 0.5 and abs(yaw_rate) < 0.5 and
                           float(data.qpos[2]) >= robot.wheel_radius + robot.starting_hip_height - 0.02)
            else:
                matched = False
            matching_run = matching_run + timestep if matched else 0.0
            max_matching_run = max(max_matching_run, matching_run)
            row = {"time_s": float(data.time), "forward_speed_m_s": speed, "lateral_speed_m_s": lateral_speed,
                   "yaw_rate_rad_s": yaw_rate,
                   "roll_rad": roll, "pitch_rad": pitch, "hip_height_m": float(data.qpos[2]),
                   "left_tire_clearance_m": float(clearances[0]),
                   "right_tire_clearance_m": float(clearances[1]), "airborne": float(airborne),
                   "left_tire_contact": float(contacts[0]), "right_tire_contact": float(contacts[1]),
                   "nonwheel_ground_contact": float(nonwheel_contact)}
            for index in range(model.nq):
                row[f"qpos_{index}"] = float(data.qpos[index])
            for index in range(model.nv):
                row[f"qvel_{index}"] = float(data.qvel[index])
            for actuator in range(model.nu):
                name = model.actuator(actuator).name
                row[f"{name}_request_Nm"] = float(request[actuator])
                row[f"{name}_torque_Nm"] = float(force[actuator])
                row[f"{name}_speed_rad_s"] = float(joint_speed[actuator])
            samples.append(row)
        if scenario == "jump":
            passed = jump_reached and jump_landed
            detail = (f"best upright airborne wheel clearance {max_both_clearance:.3f} m "
                      f"(target {targets.jump_wheel_clearance:.3f} m); "
                      f"target reached with both knees retracted {'yes' if retracted else 'no'}; "
                      f"stable landing {'yes' if jump_landed else 'no'}")
        elif scenario.startswith("walk_"):
            passed = max_matching_run >= 1.0 and bool(np.all(swing_at_speed >= targets.walking_swing_clearance))
            detail = (f"longest speed/upright interval {max_matching_run:.2f} s; wheel clearances at target speed "
                      f"{swing_at_speed[0]:.3f}/{swing_at_speed[1]:.3f} m "
                      f"(each target {targets.walking_swing_clearance:.3f} m); "
                      f"best supported clearances at any speed {swing_with_support[0]:.3f}/"
                      f"{swing_with_support[1]:.3f} m")
        else:
            passed = max_matching_run >= 1.0
            detail = f"longest qualifying interval {max_matching_run:.2f} s (target 1.00 s)"
            if scenario == "turn" and closest_turn is not None:
                detail += f"; closest upright speed/radius {closest_turn[0]:.2f} m/s / {closest_turn[1]:.2f} m"
            elif scenario == "crouch":
                detail += f"; maximum upright forward speed {max_upright_speed:.2f} m/s"
        return ScenarioResult(scenario, passed, detail, peak_torque, np.sqrt(torque_sq / steps),
                              peak_speed, torque_at_peak_speed, speed_at_peak_torque, peak_request,
                              saturated / steps, samples)


def replay(result: ScenarioResult, robot: RobotParameters) -> None:
    """Replay the recorded states without running a second controller."""
    import mujoco.viewer

    with MOTOR_CALLBACK_LOCK:
        model, data = load_start(robot)
        lock = threading.Lock()
        playing = True
        reset = False

        def key_callback(key: int) -> None:
            nonlocal playing, reset
            with lock:
                if key == 32:
                    playing = not playing
                elif key == 259:  # GLFW Backspace
                    reset = True

        print("Replay: Space pauses/resumes, Backspace restarts; close the window to exit.")
        times = np.array([sample["time_s"] for sample in result.samples])
        elapsed = 0.0
        previous = time.monotonic()
        with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
            while viewer.is_running():
                now = time.monotonic()
                with lock:
                    if reset:
                        elapsed = 0.0
                        reset = False
                    elif playing:
                        elapsed = min(elapsed + now - previous, times[-1])
                    previous = now
                index = min(int(np.searchsorted(times, elapsed)), len(times) - 1)
                sample = result.samples[index]
                with viewer.lock():
                    data.qpos[:] = [sample[f"qpos_{i}"] for i in range(model.nq)]
                    data.qvel[:] = [sample[f"qvel_{i}"] for i in range(model.nv)]
                    mujoco.mj_forward(model, data)
                viewer.sync()
                time.sleep(1 / 60)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=(*SCENARIOS, "all"))
    parser.add_argument("--csv", type=Path, help="write sample data for one scenario to this CSV file")
    parser.add_argument("--view", action="store_true", help="replay one scenario in the MuJoCo viewer")
    parser.add_argument("--body-mass", type=float, help="override body/battery/electronics mass in kg")
    parser.add_argument("--voltage", type=float, help="override fixed ideal supply voltage in volts")
    parser.add_argument("--friction", type=float, help="override sliding friction coefficient")
    parser.add_argument("--timestep", type=float, help="override physics timestep in seconds")
    args = parser.parse_args()
    if (args.csv or args.view) and args.scenario == "all":
        parser.error("--csv and --view require one scenario, not 'all'")
    overrides = {name: value for name, value in (
        ("body_mass", args.body_mass), ("supply_voltage", args.voltage),
        ("sliding_friction", args.friction), ("timestep", args.timestep)) if value is not None}
    robot, targets = replace(RobotParameters(), **overrides), ScenarioParameters()
    print(f"Body mass {robot.body_mass:g} kg; ideal supply {robot.supply_voltage:g} V; "
          f"sliding friction {robot.sliding_friction:g}; timestep {robot.timestep:g} s.")
    for scenario in SCENARIOS if args.scenario == "all" else (args.scenario,):
        result = run_scenario(scenario, robot, targets)
        print(f"\n{scenario}: {'PASS' if result.passed else 'FAIL'}: {result.detail}")
        print("  actuator            peak Nm  rad/s at peak Nm  RMS Nm  peak rad/s  Nm at peak speed  peak request Nm  saturation")
        for i, name in enumerate(f"{side}_{joint}" for side in SIDES for joint in JOINTS):
            print(f"  {name:19s} {result.peak_torque[i]:7.2f} {result.speed_at_peak_torque[i]:17.2f} "
                  f"{result.rms_torque[i]:7.2f} "
                  f"{result.peak_speed[i]:11.2f} {result.torque_at_peak_speed[i]:17.2f} "
                  f"{result.peak_request[i]:16.2f} {100 * result.saturation_fraction[i]:9.1f}%")
        if args.csv:
            with args.csv.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=result.samples[0].keys())
                writer.writeheader()
                writer.writerows(result.samples)
            print(f"  Samples written to {args.csv}")
        if args.view:
            replay(result, robot)
    print("\nThese are approximate controller trials, not validated motor or thermal ratings.")


if __name__ == "__main__":
    main()
