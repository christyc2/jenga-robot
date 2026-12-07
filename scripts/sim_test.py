from pathlib import Path
import time

import mujoco
import mujoco.viewer
import numpy as np
from scipy.optimize import least_squares

# parents[2] is the so101 project folder; the XML includes the robot and floor.
SCENE = (
    Path(__file__).resolve().parents[2]
    / "so101-sim/Simulation/SO101/scene.xml"
)

# Desired joint angles in degrees. These names must match the joints in the XML.
# This sets the pose directly
POSE_DEG = {
    "shoulder_pan": 0,
    "shoulder_lift": 0,
    "elbow_flex": 0,
    "wrist_flex": 0,
    "wrist_roll": 0,
    "gripper": 0,
}

# Full block dimensions in meters: length, width, height.
L, W, H = 0.075, 0.025, 0.015
LAYERS = 10

# Tower center (x, y) and bottom height (z), in world coordinates and meters.
# Yaw rotates the entire tower around the world's vertical z-axis.
TOWER_POS = [0.40, 0.0, 0.0]
TOWER_YAW_DEG = 45

# MjSpec is an editable scene description: add the tower before compiling it.
spec = mujoco.MjSpec.from_file(str(SCENE))

yaw = np.deg2rad(TOWER_YAW_DEG)
# Child positions are relative to this body, so moving it moves the whole tower.
# MuJoCo quaternions use [w, x, y, z]; a z rotation uses cos(yaw/2), sin(yaw/2).
tower = spec.worldbody.add_body(
    name="tower",
    pos=TOWER_POS,
    quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)],
)

for layer in range(LAYERS):
    # Alternate between 0 and 90 degrees so neighboring layers cross each other.
    angle = (layer % 2) * np.pi / 2
    row = tower.add_body(
        name=f"layer_{layer}",
        # Place each layer's center half a block above its bottom surface.
        pos=[0, 0, layer * H + 0.5 * H],
        quat=[np.cos(angle / 2), 0, 0, np.sin(angle / 2)],
    )

    for block in range(3):
        # A geom supplies shape, appearance, and collision geometry.
        # No joints are added to the tower bodies: all blocks are fixed to the world.
        # Independently movable blocks would need separate bodies with free joints.
        row.add_geom(
            name=f"block_{layer}_{block}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            # MuJoCo box sizes are HALF extents
            size=[L / 2, W / 2, H / 2],
            # Centers at -W, 0, +W put three blocks side by side in the row's frame.
            # The row's rotation also rotates these offsets into the tower's frame.
            pos=[0, (block - 1) * W, 0],
            # Red, green, blue, opacity; slightly vary the middle block's color.
            rgba=[0.80, 0.60 + 0.04 * (block % 2), 0.36, 1],
        )

# Compile the scene into a model (geometry, joints, physical parameters).
# MjData holds its changing state, including joint positions and computed poses.
model = spec.compile()
data = mujoco.MjData(model)

for name, angle in POSE_DEG.items():
    joint = model.joint(name)
    # These hinge joints store their limits in radians; convert for readable output.
    lower, upper = np.rad2deg(joint.range)
    print(f"{name:16s} [{lower:7.1f}, {upper:7.1f}] deg")
    if not lower <= angle <= upper:
        raise ValueError(f"{name}: {angle}° exceeds joint limits")
    # qpos is the joint's position in the simulation state, in radians for a hinge.
    # [:] writes into MuJoCo's existing array rather than replacing the array.
    data.joint(name).qpos[:] = np.deg2rad(angle)

# Update world positions and orientations from the current joint angles.
# This calculates forward kinematics without advancing simulation time.
mujoco.mj_forward(model, data)
# A site is a reference marker attached to a body; xpos is its world position.
print("gripperframe position (m):", data.site("gripperframe").xpos.round(4))

### IK: choose a block contact pose and find joint angles that place the gripper there
# Block names use zero-based indices: layer 5 is the sixth layer.
BLOCK = "block_5_2"
FACE = 1                 # -1 or +1 selects an end along the block's local x-axis.
DISTANCE = 0.03            # Stop 3 cm before the contact point.
POSITION_TOL = 0.002       # Accept position errors up to 2 mm.
MAX_PUSH_ANGLE = np.deg2rad(60)  # Largest acceptable approach angle.
ANGLE_TOL = np.deg2rad(5)       # Scale for penalizing angles beyond that limit.

mujoco.mj_forward(model, data)

# Read the selected block's geometry in world coordinates.
block = data.geom(BLOCK)

# xmat stores flattened 3×3 rotation matrix. Its cols are the block's local x, y, z axes in world coordinates.
long_axis = block.xmat.reshape(3, 3)[:, 0].copy()
# MuJoCo box sizes are HALF dimensions: size[0] is half the block's length.
half_length = model.geom(BLOCK).size[0]
# Start at the block center and move to the selected end face.
contact = block.xpos.copy() + FACE * half_length * long_axis
push_direction = -FACE * long_axis
# Move backward along the push direction to obtain the approach target.
target = contact - DISTANCE * push_direction

# Highlight the selected block in red.
model.geom(BLOCK).rgba[:] = [0.9, 0.2, 0.2, 1]

arm = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
]

# Use the current arm configuration as the solver's initial guess.
q_start = np.array([data.joint(name).qpos[0] for name in arm])
lower, upper = np.array([model.joint(name).range for name in arm]).T


def set_arm(q):
    """Assign five joint angles and calculate the resulting pose."""
    for name, angle in zip(arm, q):
        data.joint(name).qpos[0] = angle

    mujoco.mj_forward(model, data)


def residual(q):
    """Return position and orientation angle errors for a candidate configuration."""
    set_arm(q)
    tool = data.site("gripperframe")

    # tool.xpos is gripper position: a 3D vector
    # tool.xmat.reshape(3, 3) is gripper orientation: a rotation matrix
    position_error = tool.xpos - target
    tool_axis = tool.xmat.reshape(3, 3)[:, 0]

    # Angle between the gripper's outward +x-axis and the push direction.
    alignment = np.clip(tool_axis @ push_direction, -1, 1)
    angle = np.arccos(alignment)

    # Any angle inside the permitted cone has ZERO orientation penalty.
    # Outside the cone, penalize only the excess angle.
    excess_angle = max(0.0, angle - MAX_PUSH_ANGLE)

    return np.concatenate([
        position_error / POSITION_TOL,
        [excess_angle / ANGLE_TOL],
    ])


# Numerically adjust q to minimize the sum of squared residual components.
# Joint bounds restrict every candidate to the allowed angle ranges.
solution = least_squares(
    residual,
    q_start,
    bounds=(lower, upper),
    max_nfev=300,
)

# solution.x is in configuration space: it contains the five arm joint angles, in radians
set_arm(solution.x)

# Measure the actual errors at the final configuration.
tool = data.site("gripperframe")
position_error = np.linalg.norm(tool.xpos - target)
tool_axis = tool.xmat.reshape(3, 3)[:, 0]
angle_error = np.arccos(np.clip(tool_axis @ push_direction, -1, 1))

# Accept any orientation within the allowed cone.
found = (
    position_error <= POSITION_TOL
    and angle_error <= MAX_PUSH_ANGLE + 1e-6
)

print("Pose found" if found else "No solution found from this starting pose")
print(f"Position error: {position_error * 1000:.1f} mm")
print(f"Tool +x-axis to push_direction: {np.rad2deg(angle_error):.1f} deg")

# A passive viewer lets this script manage state while its GUI runs separately.
with mujoco.viewer.launch_passive(model, data) as viewer:
    # Lock shared viewer settings while changing what the GUI draws.
    with viewer.lock():
        # Draw coordinate axes at sites and show the robot's group-3 frame markers.
        viewer.opt.frame = mujoco.mjtFrame.mjFRAME_SITE
        viewer.opt.sitegroup[3] = 1

    while viewer.is_running():
        # Sync the viewer with the current state and process GUI changes.
        # There is no mj_step here, so gravity and motor motion do not evolve.
        viewer.sync()
        # Limit viewer updates to roughly 30 Hz; this is not a physics timestep.
        time.sleep(1 / 30)
