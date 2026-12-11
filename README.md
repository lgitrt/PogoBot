# PogoBot

Concept model of a two-legged robot with a wheel on each leg. Each leg has hip roll,
hip pitch, knee and wheel actuators.

## MuJoCo starting pose

This first version displays a **stationary pose**; it does not advance physics or control
the robot. It is not a walking or balance simulation and cannot yet determine required
peak, continuous or thermal motor torque.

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
the window to exit. Nothing moves because the viewer deliberately does not step the
simulation. To check the model without opening a window:

```bash
python mujoco_sim/view_start.py --check
python -m unittest discover -s mujoco_sim -p "test_*.py" -v
```

## Model assumptions

Edit `mujoco_sim/robot_parameters.py` to set the geometry, masses, starting height,
joint ranges, friction and timestep. Values use SI units and joint ranges use radians.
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
approximations; the hip motor shapes are not actual motor dimensions. Non-wheel
geometries do not collide yet, so the model cannot simulate self-righting or body
contact. Eight direct joint torque inputs are present, **without actuator torque,
speed, voltage or thermal limits**. There is no battery/power model. Do not use this
model to order motors or infer that the starting pose is dynamically stable.

Next steps are to replace assumptions with CAD and manufacturer data, add appropriate
contacts and actuator characteristics, then implement and validate a controller and
torque logging for standing and subsequent tasks.
