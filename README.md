# PogoBot

Concept model of a two-legged robot with a wheel on each leg. Each leg has hip roll,
hip pitch, knee and wheel actuators.

## MuJoCo passive simulation

The robot starts from the specified pose with **zero commanded motor torque** and falls
under gravity. The joints can backdrive in this approximate model. There is no walking
or balance controller, and the simulation cannot yet determine required peak, continuous
or thermal motor torque.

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
enabled. Do not use the passive fall or these estimates alone to select motors.

Torque limits use MuJoCo's process-global Python actuator-gain callback. The program
refuses to replace a different installed gain callback. The viewer holds
`MOTOR_CALLBACK_LOCK` while running because compiling another model temporarily
unregisters this callback. Headless programs must hold the same lock while stepping
if another thread may build a model. The curves are in `mujoco_sim/motor_limits.py`;
the actuator/motor mapping is fixed in the model builder.

Next steps are to replace assumptions with CAD and manufacturer data, add appropriate
contacts and actuator characteristics, then implement and validate a controller and
torque logging for standing and subsequent tasks.
