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
joint ranges, motor rotor inertias, internal gear ratios, friction and timestep. Values
use SI units and joint ranges use radians.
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
| Leg links | 0.0375 kg each |
| Wheel (without motor) | 0.10 kg each |
| Hip roll/pitch motors | 0.242 kg each, EduLite candidate |
| Knee motors | 0.191 kg each, RS05 candidate |
| Wheel motors | 0.360 kg each, existing L-7015 candidate |
| Total | 3.02 kg |

Primitives, mass distribution, inertias, joint ranges, friction and placement are
approximations; the hip motor shapes are not actual motor dimensions. Body, motors,
links and wheels contact the floor, but self-collisions are disabled; the model cannot
yet validate collisions or self-righting.

Each joint has an additional output-side inertia (`armature`) equal to its motor-side
rotor inertia times internal gear ratio squared. The RobStride inertias are estimates
from the previous sizing model, **not manufacturer measurements**; the L-7015 value
is taken from its datasheet. Motor housing shapes already contribute approximate
rigid-body inertia, so their simplified mass distribution may overlap with rotor inertia.
The shared viscous damping is assumed, and per-joint output-side friction loss defaults
to zero because actual values are unknown. This is not a calibrated backdrivability
model: gearbox friction, cogging and electrical braking are not characterized.

Eight direct joint torque inputs are present, **without actuator torque, speed, voltage
or thermal limits**. No controller is enabled and there is no battery/power model. Do
not use the passive fall to select motors or predict actual falling behavior.

Next steps are to replace assumptions with CAD and manufacturer data, add appropriate
contacts and actuator characteristics, then implement and validate a controller and
torque logging for standing and subsequent tasks.
