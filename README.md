# PogoBot

Concept model of a two-legged robot with a wheel on each leg. Each leg has hip roll,
hip pitch, knee and wheel actuators.

## MuJoCo passive simulation

The robot starts from the specified pose with **zero commanded motor torque** and falls
under gravity. The joints can backdrive in this approximate model. There is no walking
or balance controller in the passive viewer. Experimental task controllers are available
separately, but cannot yet establish reliable continuous or thermal motor requirements.

From the repository root on Windows PowerShell with Python 3 installed:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python mujoco_sim\view_start.py
```

On Linux with a graphical desktop and Python 3:

```bash
git clone https://github.com/lgitrt/PogoBot.git
cd PogoBot
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python mujoco_sim/view_start.py
```

The viewer requires a working graphical desktop/OpenGL. Drag to orbit and zoom; close
the window to exit. Use the MuJoCo viewer's **pause/run** control (or Space) to pause
and resume. Use its **Reset** control to return to the configured starting pose and
clear velocity, controls and simulation time (or press Backspace). Pause before resetting
to inspect the pose; otherwise the simulation immediately continues.
The former `--paused` flag is no longer available; use the viewer controls instead.

To check the model without opening a window:

```bash
python mujoco_sim/view_start.py --check
python -m unittest discover -s mujoco_sim -p "test_*.py" -v
```

## Experimental task scenarios

The scenario runner attempts the requested movements with a simple, torque-limited
controller. It uses perfect simulator state, including the true center of mass, at every
physics step; it is not a trained or hardware-ready controller. Run from the repository root:

```bash
python mujoco_sim/scenarios.py all
python mujoco_sim/scenarios.py jump --view
python mujoco_sim/scenarios.py crouch --csv crouch.csv
```

On Windows, use `python mujoco_sim\scenarios.py all` (and the same options). The
`--view` option replays one **already simulated** trial, rather than running physics in
the viewer. Space pauses/resumes playback and Backspace restarts it. Close the window
to exit. The existing passive viewer and its controls are unchanged.

Edit `ScenarioParameters` in `mujoco_sim/robot_parameters.py` for targets and duration:

| Scenario | Default target |
|---|---|
| `turn` | 1 m/s while turning left with 1 m radius |
| `crouch` | drive straight at 1 m/s, hip-to-axle height 0.18 m |
| `walk_slow`, `walk_fast` | 0.1 and 0.2 m/s, respectively; each swing wheel clears the floor by 0.05 m |
| `jump` | both wheels simultaneously 0.10 m above the floor during flight, after retracting the legs |
| `stand` | recover from rest lying on one side |

These are attempts, not guaranteed abilities. Walking uses powered wheels for balance
and propulsion as well as alternating legs; the 5 cm target is **swing clearance on flat
ground**, not a 5 cm obstacle. The side-lying recovery is only one possible fallen pose.
Driving from a crouch at 1 m/s is an additional test assumption.

The pass checks are deliberately explicit:

- Turning requires both wheels grounded, body within 15° of upright, forward speed
  within 10% of target, radius within 15%, and lateral speed below 10% of the target
  speed, continuously for 1 second. Radius is estimated from forward speed / yaw rate.
- Crouched driving additionally requires hip height within 2 cm of target for 1 second.
- Walking requires 1 second at speed within 20% and upright, plus each wheel reaching
  its clearance target while the other supports the robot and speed is in range.
- Jumping requires both wheels airborne above the target with the body within 15° of
  upright, and both knees bent at least 0.1 rad more than at takeoff. The robot must
  subsequently settle on both wheels for 0.5 seconds, with low velocity and without
  other parts touching the floor after reaching the target.
- Standing requires both wheels grounded, the body within 15° of upright and near the
  starting hip height, with low velocity, for 1 second.

The printed table reports per-actuator peak **delivered** torque and its simultaneous
speed, RMS torque over the entire trial, peak speed and its simultaneous torque, peak
requested torque and the fraction of samples where the requested torque was limited.
The optional CSV contains the time history, contacts, pose, requested and delivered
torques and speeds. RMS over an eight-second trial, including any fall or rest, is
**not** a ten-minute continuous rating or a thermal prediction.

For sensitivity checks, override assumptions without editing files:

```bash
python mujoco_sim/scenarios.py jump --body-mass 0.8 --voltage 20 --friction 0.6 --timestep 0.001
```

These options change body/battery/electronics mass in kg, the fixed ideal supply in
volts, sliding friction and timestep in seconds. Use plausible ranges; no automatic
calibration or uncertainty distribution is implied.

An unsuccessful trial may indicate an inadequate controller rather than inadequate
motors. A successful trial only passes these numerical checks for this approximate model;
it does not establish hardware feasibility. Battery sag/current, motor temperature,
continuous duty, regenerative limits, realistic sensor and communication delays, and
calibrated tire and gearbox behavior remain unmodeled. The approximate motor curves and
mass distribution described below are especially important for interpreting results.

## Model assumptions

Edit `mujoco_sim/robot_parameters.py` to set the geometry, masses, starting height,
joint ranges, motor rotor inertias, internal gear ratios, fixed supply voltage, PLA-CF
link parameters, friction and timestep. Values use SI units and joint ranges use radians.
Restart the viewer after changes. Both legs update together, link masses scale with
length, and the starting joint angles are calculated from the leg lengths and height.
The height must be strictly between the difference and sum of the two leg lengths, and
the resulting joint angles must fit the configured joint ranges. `robot.xml` is a
template: load it through `view_start.py`, not directly in the MuJoCo viewer.

The model is a **schematic**, not CAD or measured hardware. The default parameters are:

| Parameter | Value |
|---|---:|
| Upper/lower leg length | 0.15 m each |
| Wheel radius / track width | 0.05 m / 0.15 m |
| Initial hip-to-axle height | 0.27 m |
| Body, battery and electronics | 0.60 kg, combined CoM 0.03 m above hips |
| Leg links | approximately 0.0208 kg each |
| Wheel (without motor) | 0.10 kg each |
| Hip roll motors | 0.242 kg each, RS05 EduLite |
| Hip pitch motors | 0.191 kg each, RS05 |
| Knee motors | 0.191 kg each, RS05 candidate |
| Wheel motors | 0.360 kg each, existing L-7015 candidate |
| Total | approximately 2.85 kg |

Primitives, mass distribution, inertias, joint ranges, friction and placement are
approximations. Each motor is shown as a cylinder with its nominal bounding dimensions:
46 mm diameter × 44 mm long for RS05/EduLite; 69 mm diameter × 33.9 mm long for
L-7015. Mounts and details are not modeled, and schematic motors may overlap.
Body, motors, links and wheels contact the floor, but self-collisions are disabled;
the model cannot yet validate collisions or self-righting.

The links use the Bambu Studio PLA-CF profile density of 1.22 g/cm³, 40% infill and an
assumed 1.2 mm solid wall on a cylindrical 8 mm radius. Approximate mass per unit length
is `density * pi * (radius² - (1 - infill) * (radius - wall)²)`. This ignores end caps,
mounts, fasteners, print pattern and anisotropic mechanical strength; MuJoCo uses a uniform
capsule inertia rather than the true shell/infill inertia. Use CAD and slicer estimates
when available. Density source: [Bambu Studio PLA-CF profile](https://github.com/bambulab/BambuStudio/blob/master/resources/profiles/BBL/filament/Bambu%20PLA-CF%20%40base.json).

Each joint has an additional output-side inertia (`armature`) equal to its motor-side
rotor inertia times internal gear ratio squared. The RobStride inertias are estimates
from the previous sizing model, **not manufacturer measurements**; the L-7015 value
is taken from its datasheet. Motor housing shapes already contribute approximate
rigid-body inertia, so their simplified mass distribution may overlap with rotor inertia.
The shared viscous damping is assumed, and per-joint output-side friction loss defaults
to zero because actual values are unknown. This is not a calibrated backdrivability
model: gearbox friction, cogging and electrical braking are not characterized.
Contact uses six-dimensional friction so sliding, torsional and rolling coefficients
are active; the default coefficients are assumptions, not measured tire data.

### Motor supply and torque limits

The fixed assignment is EduLite at hip roll, RS05 at hip pitch and knee, and L-7015
at the wheels. Viewer control sliders command **output torque in Nm**, initially zero.
Peak and speed-dependent motoring limits are enforced at each physics step. The
RobStride 48 V envelopes are approximate hand-digitized points from the vendor curves;
speeds are scaled linearly with voltage, an unvalidated approximation. The L-7015 uses
an approximate linear fit to its 24 V, 805 rpm no-load and 580 rpm/1 Nm nominal data.
Opposite-direction braking torque is capped at peak torque but otherwise assumes an
ideal energy sink; regenerative braking and driver behavior are not modeled.
Sources: [RS05](https://robstride.com/products/robStride05),
[RS05 EduLite](https://robstride.com/products/eduLite05), and the supplied L-7015
datasheet ([manufacturer downloads](https://www.myactuator.com/downloads-lseries)).
The supplied PDF is not committed in this repository.

`supply_voltage` is an **ideal, constant 22.2 V**, shared by all motors, not a 6S
battery model. **A fully charged 6S LiPo reaches 25.2 V, exceeding the L-7015
driver's 24 V maximum. Do not connect it directly.** The simulation does not assess
full-charge voltage, sag, current, regeneration, electrical losses, temperature, or
continuous torque/duty cycles. Peak torque may not be sustainable. No controller is
enabled in the passive viewer. Do not use the passive fall or these estimates alone to select motors.

Torque limits use MuJoCo's process-global Python actuator-gain callback. The program
refuses to replace a different installed gain callback. The viewer holds
`MOTOR_CALLBACK_LOCK` while running because compiling another model temporarily
unregisters this callback. Headless programs must hold the same lock while stepping
if another thread may build a model. The curves are in `mujoco_sim/motor_limits.py`;
the actuator/motor mapping is fixed in the model builder.

Next steps are to improve the controllers, replace assumptions with CAD and manufacturer
data, and validate contact, motor, battery and thermal behavior.



### motor IDs
looking at the robot from the back:

- hip pitch left rs 05 : ID 10, jog+ = lift leg to the front
- hip roll left rs 05 edulite: ID 11, jog + = turn leg inwards
- knee left rs 00: ID 12, jog+ = raise shin to the front
- wheel left rs05: ID 13, jog+ = drive forward
- hip roll right rs 05 edulite: ID 14, jog + = turn leg outwards
- hip pitch right rs 05 : ID 15, jog+ = lift leg to the back
- knee right rs 00: ID 16, jog+ = raise shin to the back
- wheel left rs05: ID 17, jog+ = drive backward

