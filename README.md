# geodude_assets

MuJoCo models for the Geodude bimanual robot.

![Geodude Robot](geodude.png)

## Installation

```bash
uv add geodude_assets
```

Or from source:
```bash
git clone https://github.com/personalrobotics/geodude_assets.git
cd geodude_assets
uv sync
```

## Quick Start

```python
import mujoco
from geodude_assets import get_model_path

# Load the Geodude robot
model = mujoco.MjModel.from_xml_path(str(get_model_path()))
data = mujoco.MjData(model)

# Reset to ready pose
ready_key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "ready")
mujoco.mj_resetDataKeyframe(model, data, ready_key)

# Step simulation
mujoco.mj_step(model, data)
```

View the robot in MuJoCo's interactive viewer:
```bash
uv run python -m mujoco.viewer --mjcf="$(uv run python -c 'from geodude_assets import get_model_path; print(get_model_path())')"
```

### Collision Viewer

An interactive collision viewer is available to visualize collision geometry and contact detection:
```bash
uv run python -u examples/view_collisions.py
```

- Use joint sliders to move the robot (Tab to show/hide control panel)
- Colliding bodies turn **red**
- Press `0` to toggle collision geometry visibility
- Press `C` to toggle contact point visualization
- Press `Backspace` to reset (or `R` if using mjpython)

> **Note on macOS:** The viewer automatically falls back to blocking mode when using uv's Python. For non-blocking mode with `launch_passive`, you need a "framework" Python build (e.g., from Homebrew or python.org) and can run: `mjpython examples/view_collisions.py`

## Swapping End Effectors

The default Geodude model has Robotiq 2F-140 grippers on both arms. To use different end effectors (e.g., Ability Hands), use the assembly module:

```bash
uv sync --extra assembly
```

### Python API

```python
from geodude_assets.assembly import attach_arms_to_vention

# Robotiq grippers on both arms (default)
model = attach_arms_to_vention(
    save_file=False,
    dir=".",
    filename="geodude.xml",
    left_gripper_type="2f140",
    right_gripper_type="2f140",
)

# Ability Hands on both arms
model = attach_arms_to_vention(
    save_file=False,
    dir=".",
    filename="geodude.xml",
    left_gripper_type="abhl",
    right_gripper_type="abhr",
)

# Mixed: Ability Hand on left, Robotiq on right
model = attach_arms_to_vention(
    save_file=False,
    dir=".",
    filename="geodude.xml",
    left_gripper_type="abhl",
    right_gripper_type="2f140",
)

# No grippers (bare UR5e arms)
model = attach_arms_to_vention(
    save_file=False,
    dir=".",
    filename="geodude.xml",
    left_gripper_type=None,
    right_gripper_type=None,
)
```

### Command Line

```bash
# Generate and save a custom configuration
uv run python -m geodude_assets.assembly --save-mjcf -d ./output -l abhl -r 2f140
```

### Available End Effectors

| Type | Description |
|------|-------------|
| `2f140` | Robotiq 2F-140 parallel jaw gripper |
| `abhl` | Psyonic Ability Hand (left) |
| `abhr` | Psyonic Ability Hand (right) |
| `2f140_cone` | Robotiq 2F-140 holding a cone tool (`models/cone_tool`): geodude-teleoperation's surface-following tool, its frame `gripper/cone_tool/tip` at the cone's tip |
| `camera_mount` | A camera on its printed anti-strain mount at the flange (`models/camera_mount`, 0.4 kg; visual only) |
| `None` | No gripper (bare UR5e wrist) |

## For gafro

`models/geodude/geodude_gafro.xml` (`get_gafro_model_path()`) is geodude.xml's robot, 2F-140 on both
arms, built for [gafro](https://github.com/personalrobotics/gafro) and gafro-robot-interface; it uses
geodude.xml's meshes beside it. `configs/node.yaml` runs it as one
gafro-robot-node in MuJoCo:

```sh
gafro-robot-node --config src/geodude_assets/configs/node.yaml --transport local --run-for 10
```

A joint path per arm (`right/path`, `left/path`, with their rates on `right/path_rate`,
`left/path_rate`), then the behaviour `track_right`, `track_left` or `track_both`; an arm sent nothing
holds. The task spaces (`left`, `right`, `bimanual`), control groups (`left_arm`, `right_arm`) and
channels are named as openarm_assets' are, so a client commands both robots the same way. Installed, a
robot's config extends it (`extends: geodude_assets:configs/node.yaml`) with the hardware backend, the
robot's hardware config, the model of the end effectors it carries, and a transport.

What the variant adds to geodude.xml (`attach_arms_to_vention(..., gafro=True)`, or `--gafro`):

- **Every arm joint has a servo, a velocity actuator and a motor**, as gafro-robot-interface
  switches between position, velocity and torque control by joint. The servo is geodude.xml's
  (written as a `<position>`), in actuator group 1; the velocity actuator (kv 100) in group 2; the
  motor in group 0, at the UR5e's rated torque (150 N·m on the first three joints, 28 N·m on the
  wrists, from `ssrobot.toml`). The interface switches the groups of the modes it is not using off.
  The rails and the grippers are as in geodude.xml.
- **A tool frame per arm**: each 2F-140's `gripper/pinch`, at the centre of its gripping faces
  with the jaws shut, with `grasp_site`'s axes (z the approach, y the opening); the cone's tip
  for `2f140_cone`; the flange for `camera_mount`; the arm's `wrist_3_link` for a hand or no end
  effector.
- **gafro's kinematic chains, task spaces and control groups**, as `<custom>` text gafro reads
  (MuJoCo ignores it): a chain per arm to its tool frame, starting at the arm's rail; task spaces
  `left`, `right` and `bimanual`; control groups `left_arm` and `right_arm`, each arm's six joints.
  The rails are in the chains and in their own control group `rails`, which the arms' task spaces
  measure but do not control: in simulation their servos hold them; on hardware
  a read-only Vention driver reads them.

Joint velocity limits have no place in MJCF; they are in `ssrobot.toml`. Other end effectors are a
model built the same way (needs the `assembly` extra), e.g. the camera mount on the right arm:

```sh
python -m geodude_assets.assembly --save-mjcf --gafro -d out -f geodude_gafro.xml -l 2f140 -r camera_mount
```

## Robot Configuration

The Geodude robot consists of:
- **Vention frame** with vertical linear rails: enclosed lead screw actuators, modelled as
  stiff, self-locking position axes (see the comments in `models/vention/vention.xml`)
- **Two UR5e arms** mounted on the linear rails
- **End effectors** on each arm (configurable)
- **Worktop** - a named site marking the usable work surface

### Named Sites

| Site | Position | Size | Description |
|------|----------|------|-------------|
| `worktop` | (0, -0.35, 0.755) | 1.2m × 0.8m | Usable work surface on the Vention base |

The worktop site is visualized as a semi-transparent green box and can be used by planners to define placement regions:

```python
import mujoco
from geodude_assets import get_model_path

model = mujoco.MjModel.from_xml_path(str(get_model_path()))
site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "worktop")
worktop_pos = model.site_pos[site_id]   # [0, -0.35, 0.755]
worktop_size = model.site_size[site_id]  # [0.6, 0.4, 0.005] (half-extents)
```

### Actuators

| Actuator | Range | Description |
|----------|-------|-------------|
| `left_linear_actuator` | 0-0.5m | Left arm vertical position (0=bottom, 0.5=top) |
| `right_linear_actuator` | 0-0.5m | Right arm vertical position |
| `left_ur5e/shoulder_pan` | ±2π | Left arm joint 1 |
| `left_ur5e/shoulder_lift` | ±2π | Left arm joint 2 |
| `left_ur5e/elbow` | ±π | Left arm joint 3 (limited by UR to avoid self-collision) |
| `left_ur5e/wrist_1` | ±2π | Left arm joint 4 |
| `left_ur5e/wrist_2` | ±2π | Left arm joint 5 |
| `left_ur5e/wrist_3` | ±2π | Left arm joint 6 |
| `right_ur5e/...` | ... | Right arm joints (same as left) |
| `left_ur5e/gripper/fingers_actuator` | 0-255 | Left gripper (0=open, 255=closed) |
| `right_ur5e/gripper/fingers_actuator` | 0-255 | Right gripper |

Each arm joint carries the UR5e's armature: its published rotor inertia through the 100:1 drive (1.73, 1.53, 1.87, 0.21, 0.21, 0.21 kg·m² from shoulder to wrist; Clochiatti et al., Robotica 2024, Table IV), which a torque controller's mass matrix needs. The servos' damping is scaled with it, so their damping ratio stays where it was tuned (#12).

Each gripper's `fingers_actuator` works like the real 2F-140's drive: a position target with a force limit, at a set speed. The command 0–255 sets the target opening, from open to closed, and the fingers stop wherever an object blocks them. Fully closed targets the driver's 0.7 rad limit, the URDF's, where the pads meet: closed on nothing, the hand comes to rest with its pads together, symmetrically, 2.83 s after the command, and stays there (`TestClosedHandSettles`, #48). Measured in `TestGripDrive`:

| | The model | Real 2F-140 (Robotiq) |
|---|---|---|
| Grip, per pad, on a 40–110 mm object held in parallel | 45.6–54.3 N | 10–125 N, set per command; Geodude's hardware commands 50 N |
| Fingertip speed, averaged over 20 ms | Up to about 221 mm/s | 30–250 mm/s |
| A pad's resistance to twisting about its normal, at one contact point | 12.96 mm × the normal force: about 0.66 N·m at 51 N | Not published |

The twist a pad resists is its contact patch's, from geometry: sliding friction 0.7 times the 18.5 mm mean distance of its 27 × 65 mm face from its centre, under uniform pressure (`TestPadTorsion`). A rigid pad touches a box edge or a sphere at a single point, which has nothing else to resist a twist, and MuJoCo's default of 5 mm let a box pinched that way pivot out of the grip under its weight (#36). A pad seated flat touches at its four corners, whose sliding friction resists more. `TestPadGrip` lifts and carries objects at full speed with both coefficients, including an overload, which slips.

These figures are the model's under MuJoCo 3.14, the version Geodude runs and this package's `uv.lock` pins; the package requires MuJoCo 3.12 or later: from 3.5 the model grips and moves this way (#49), and from 3.12 a hand closed on nothing settles (#48). Under 3.14 the model touches a large cylinder along a line across the pad's width, where MuJoCo 3.4 touched it at a single point, and its grip rises 19 % from the 40 mm to the 110 mm cylinder: 45.6 N to 54.3 N. That is the model's behaviour, not a measurement of the real gripper. The actuator's force range, 6.3, centres those grips in 50 N ± 10 %, a band chosen around Geodude's 50 N command. Under 3.4, from about 6.4 on the force range, the drive overpowered the finger's spring link and folded the finger on small objects (#36); under 3.14 a 40 mm grip stays parallel at 8.0 and folds at 10.0. `TestGripDrive` checks each grip stays parallel.

Where each gripper's eight joints settle fully open and fully closed on nothing is declared in `ssrobot.toml` (`open_positions`, `closed_positions`), so a gripper command can be checked against the scene before it runs. They are MuJoCo's values; the real hand's are unmeasured. ssrobot's `scripts/calibrate_gripper.py` measures them; the evidence is `evidence/mujoco-gripper.json`.

### Force/Torque Sensors

Each UR5e arm has a simulated 6-axis force/torque sensor at the tool flange, matching the built-in sensor on the real robot.

| Sensor | Output | Description |
|--------|--------|-------------|
| `left_ur5e/ft_sensor_force` | Fx, Fy, Fz | Force at left tool flange (Newtons) |
| `left_ur5e/ft_sensor_torque` | Tx, Ty, Tz | Torque at left tool flange (Nm) |
| `right_ur5e/ft_sensor_force` | Fx, Fy, Fz | Force at right tool flange (Newtons) |
| `right_ur5e/ft_sensor_torque` | Tx, Ty, Tz | Torque at right tool flange (Nm) |

**Coordinate Frame (tool0):** Z+ points out of the flange (toward the tool), X+ points left, Y+ points up.

```python
import mujoco
from geodude_assets import get_model_path

model = mujoco.MjModel.from_xml_path(str(get_model_path()))
data = mujoco.MjData(model)

# Get sensor IDs
force_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "right_ur5e/ft_sensor_force")
torque_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "right_ur5e/ft_sensor_torque")

# Step simulation
mujoco.mj_step(model, data)

# Read sensor values
force_adr = model.sensor_adr[force_id]
torque_adr = model.sensor_adr[torque_id]
force = data.sensordata[force_adr:force_adr + 3]   # [Fx, Fy, Fz]
torque = data.sensordata[torque_adr:torque_adr + 3]  # [Tx, Ty, Tz]
```

## Available Models

| Model | Description |
|-------|-------------|
| `geodude` | Full robot: two UR5e arms on Vention base with Robotiq 2F-140 grippers |
| `universal_robots_ur5e` | Single UR5e arm |
| `robotiq_2f140` | Robotiq 2F-140 parallel jaw gripper |
| `vention` | Vention aluminum frame base with linear rails |
| `abh_left_small` | Psyonic Ability Hand (left, small) |
| `abh_right_small` | Psyonic Ability Hand (right, small) |
| `cone_tool` | Cone tool for the 2F-140 (end-effector type `2f140_cone`) |
| `camera_mount` | Camera on its printed mount (end-effector type `camera_mount`) |

Load individual component models:
```python
from geodude_assets import get_model_path

ur5e_path = get_model_path("universal_robots_ur5e")
gripper_path = get_model_path("robotiq_2f140")
```

## Development

```bash
uv sync --dev

# Lint
uv run ruff check .
uv run ruff format .

# Test
uv run pytest
```

### Regenerating the Geodude Model

To regenerate the default geodude model and its gafro variant after modifying component XMLs:
```bash
uv sync --extra assembly
uv run python -m geodude_assets.assembly --save-mjcf -d src/geodude_assets/models/geodude -l 2f140 -r 2f140
uv run python -m geodude_assets.assembly --save-mjcf -d src/geodude_assets/models/geodude -f geodude_gafro.xml -l 2f140 -r 2f140 --gafro
```

> **Note:** The assembly module uses `dm_control.mjcf`. The pyproject.toml includes a uv override to exclude `labmaze` (which requires Bazel to build) since it's not needed for MJCF model assembly.

## License

MIT
