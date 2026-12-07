from pathlib import Path
from dataclasses import dataclass
from datetime import datetime
from itertools import product
import argparse
import csv
import time

import mujoco
import mujoco.viewer
import numpy as np
from scipy.optimize import least_squares


# ==================== CONFIGURATION ====================
# Change experiment settings here instead of inside the calculations.

# parents[2] is the so101 project folder; the XML includes the robot and floor.
SCENE = (
    Path(__file__).resolve().parents[2]
    / "so101-sim/Simulation/SO101/scene.xml"
)
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs/simulation"

# Desired joint angles in degrees. These names must match the joints in the XML.
# This sets the initial pose directly.
POSE_DEG = {
    "shoulder_pan": 0,
    "shoulder_lift": 0,
    "elbow_flex": 0,
    "wrist_flex": 0,
    "wrist_roll": 0,
    "gripper": 0,
}

ARM_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)

# Full block dimensions in meters: length, width, height.
BLOCK_SIZE = (0.075, 0.025, 0.015)
TOWER_LAYERS = 10
TOWER_Z = 0.0

# ZERO-BASED throughout: bottom layer = 0; blocks in each layer = 0, 1, 2.
# These settings are used for inspecting one target in the viewer.
SINGLE_TOWER_XY = (0.30, 0.0)
SINGLE_TOWER_YAW_DEG = 45
SINGLE_LAYER = 5
SINGLE_BLOCK = 2
SINGLE_FACE = 1

# Joint grid search: test EVERY combination of tower x, y, and yaw.
SWEEP_X = (0.10, 0.20, 0.30, 0.40, 0.50)
# Use decimal points: -0.20 is -20 cm; -0,20 creates two entries (0 and 20 m).
SWEEP_Y = (-0.20, -0.10, 0.0, 0.10, 0.20)
SWEEP_YAW_DEG = (30, 45, 60)

SWEEP_LAYERS = (1, 2, 4, 5, 7, 8)
SWEEP_BLOCKS = (0, 1, 2)
SWEEP_FACES = (-1, 1)

# -1 or +1 selects an end along the block's local x-axis.
# Stop 3 cm before the contact point; set to 0.0 to test contact itself.
APPROACH_DISTANCE = 0.03

POSITION_TOL = 0.002             # Accept position errors up to 2 mm.
MAX_PUSH_ANGLE_DEG = 60          # Accept angled contact within this cone.
ANGLE_PENALTY_SCALE_DEG = 5      # Scale the penalty outside the cone.
ANGLE_EPS = 1e-6                # Radians; numerical rounding allowance.

RANDOM_STARTS = 10              # In addition to POSE_DEG.
RANDOM_SEED = 0                 # Repeatable random initial guesses.
MAX_NFEV = 300                  # Evaluation limit per optimization attempt.

TOOL_SITE = "gripperframe"
TOOL_FORWARD_AXIS = (1.0, 0.0, 0.0)  # Local +x points outward from the tip.
# =======================================================


def block_name(layer, block):
    """Return a geometry name using zero-based layer and block indices."""
    if not 0 <= layer < TOWER_LAYERS:
        raise ValueError(f"Layer must be between 0 and {TOWER_LAYERS - 1}.")
    if block not in (0, 1, 2):
        raise ValueError("Block must be 0, 1, or 2.")

    return f"block_{layer}_{block}"


def yaw_quat(yaw_deg):
    """Convert rotation about z to a MuJoCo quaternion."""
    # MuJoCo quaternions use [w, x, y, z].
    # A z rotation uses cos(yaw/2), sin(yaw/2).
    half_angle = np.deg2rad(yaw_deg) / 2
    return [np.cos(half_angle), 0, 0, np.sin(half_angle)]


def build_scene(tower_xy, tower_yaw_deg):
    """Load the robot and add a fixed tower at one position and yaw."""
    # MjSpec is an editable scene description: add the tower before compiling it.
    spec = mujoco.MjSpec.from_file(str(SCENE))

    # Tower center (x, y) and bottom height (z), in world coordinates and meters.
    # Yaw rotates the entire tower around the world's vertical z-axis.
    tower = spec.worldbody.add_body(
        name="tower",
        pos=[*tower_xy, TOWER_Z],
        quat=yaw_quat(tower_yaw_deg),
    )

    # Child positions are relative to this body, so moving it moves the whole tower.
    length, width, height = BLOCK_SIZE

    for layer in range(TOWER_LAYERS):
        # Alternate between 0 and 90 degrees so neighboring layers cross each other.
        row = tower.add_body(
            name=f"layer_{layer}",
            # Place each layer's center half a block above its bottom surface.
            pos=[0, 0, layer * height + 0.5 * height],
            quat=yaw_quat((layer % 2) * 90),
        )

        for block in range(3):
            # A geom supplies shape, appearance, and collision geometry.
            # No joints are added to the tower bodies: all blocks are fixed to the world.
            # Independently movable blocks would need separate bodies with free joints.
            row.add_geom(
                name=block_name(layer, block),
                type=mujoco.mjtGeom.mjGEOM_BOX,
                # MuJoCo box sizes are HALF extents.
                size=[length / 2, width / 2, height / 2],
                # Centers at -W, 0, +W put three blocks side by side in the row's frame.
                # The row's rotation also rotates these offsets into the tower's frame.
                pos=[0, (block - 1) * width, 0],
                # Red, green, blue, opacity; slightly vary the middle block's color.
                rgba=[0.80, 0.60 + 0.04 * (block % 2), 0.36, 1],
            )

    # Compile the scene into a model (geometry, joints, physical parameters).
    # MjData holds its changing state, including joint positions and computed poses.
    model = spec.compile()
    data = mujoco.MjData(model)

    for name, degrees in POSE_DEG.items():
        angle = np.deg2rad(degrees)
        joint = model.joint(name)

        if joint.limited[0] and not joint.range[0] <= angle <= joint.range[1]:
            raise ValueError(f"Initial angle for {name} exceeds joint limits.")

        # qpos is the joint's position in the simulation state, in radians for a hinge.
        # [:] writes into MuJoCo's existing array rather than replacing the array.
        data.joint(name).qpos[:] = angle

    # Update world positions and orientations from the current joint angles.
    # This calculates forward kinematics without advancing simulation time.
    mujoco.mj_forward(model, data)

    return model, data


@dataclass
class IKResult:
    """Information returned by one target-pose test."""
    found: bool
    q: np.ndarray             # Five joint angles in radians, in ARM_JOINTS order.
    position_error_m: float
    angle_deg: float
    attempts: int


class IKTester:
    """Reusable IK calculations for a particular model and simulation state."""

    def __init__(self, model, data):
        self.model = model
        self.data = data

        # Store the qpos indices belonging to the five arm joints.
        # The gripper-opening joint keeps its previously assigned angle.
        self.addresses = [
            model.joint(name).qposadr[0]
            for name in ARM_JOINTS
        ]

        # Collect joint limits. Transposing gives separate lower/upper arrays.
        self.lower, self.upper = np.array([
            model.joint(name).range
            for name in ARM_JOINTS
        ]).T

        self.max_angle = np.deg2rad(MAX_PUSH_ANGLE_DEG)
        self.angle_scale = np.deg2rad(ANGLE_PENALTY_SCALE_DEG)

        self.forward_axis = np.asarray(TOOL_FORWARD_AXIS, dtype=float)
        self.forward_axis /= np.linalg.norm(self.forward_axis)

        # Use the configured arm pose as the first initial guess.
        initial = data.qpos[self.addresses].copy()

        # A fixed seed makes the additional guesses repeatable.
        rng = np.random.default_rng(RANDOM_SEED)
        random_guesses = rng.uniform(
            self.lower,
            self.upper,
            size=(RANDOM_STARTS, len(ARM_JOINTS)),
        )

        # Use the same guesses for every target, so comparisons are consistent.
        self.starts = [initial, *random_guesses]

    def set_arm(self, q):
        """Assign five joint angles and calculate the resulting pose."""
        self.data.qpos[self.addresses] = q

        # Recalculate positions and orientations after changing joint angles.
        mujoco.mj_forward(self.model, self.data)

    def errors(self, target, direction):
        """Measure the actual position error and tool-to-push angle."""
        # A site is a reference marker attached to a body; xpos is its world position.
        tool = self.data.site(TOOL_SITE)

        # xmat stores a flattened 3×3 rotation matrix.
        # Multiplication converts the local forward axis into world coordinates.
        tool_axis = tool.xmat.reshape(3, 3) @ self.forward_axis

        # Position error has three components, measured in meters.
        position_error = tool.xpos - target

        # For unit vectors, a · b = cos(angle).
        # Clip to [-1, 1] to avoid roundoff causing an invalid arccos.
        angle = np.arccos(np.clip(tool_axis @ direction, -1, 1))

        return position_error, angle

    def solve(self, target, direction):
        """Find arm angles for a world-coordinate target and push direction."""
        target = np.asarray(target, dtype=float)
        direction = np.asarray(direction, dtype=float)
        direction = direction / np.linalg.norm(direction)

        def residual(q):
            """Return scaled position error and excess angle outside the cone."""
            self.set_arm(q)
            position_error, angle = self.errors(target, direction)

            # Any angle inside the permitted cone has ZERO orientation penalty.
            # Outside the cone, penalize only the excess angle.
            excess_angle = max(0.0, angle - self.max_angle)

            # Scale both errors so meters and angles are comparable.
            return np.concatenate([
                position_error / POSITION_TOL,
                [excess_angle / self.angle_scale],
            ])

        best = None
        best_cost = float("inf")

        for attempt, q_initial in enumerate(self.starts, start=1):
            # Numerically adjust q to minimize the sum of squared residuals.
            # Joint bounds restrict every candidate to the allowed angle ranges.
            candidate = least_squares(
                residual,
                q_initial,
                bounds=(self.lower, self.upper),
                max_nfev=MAX_NFEV,
            )

            # candidate.x is in configuration space: five joint angles in radians.
            # Apply it explicitly because the last residual evaluation may have
            # used slightly perturbed angles to estimate derivatives.
            self.set_arm(candidate.x)

            position_error, angle = self.errors(target, direction)
            distance = float(np.linalg.norm(position_error))

            # Solver termination alone does not mean the target was reached.
            # Require both physical acceptance criteria to be satisfied.
            found = bool(
                distance <= POSITION_TOL
                and angle <= self.max_angle + ANGLE_EPS
            )

            result = IKResult(
                found=found,
                q=candidate.x.copy(),
                position_error_m=distance,
                angle_deg=float(np.rad2deg(angle)),
                attempts=attempt,
            )

            # If all attempts fail, retain the lowest-cost attempt for inspection.
            if found or candidate.cost < best_cost:
                best = result
                best_cost = candidate.cost

            # One accepted solution establishes endpoint IK success.
            if found:
                break

        best.attempts = attempt

        # Leave the simulation at the selected result, not the last attempted pose.
        self.set_arm(best.q)
        return best

    def test_block(self, layer, block, face):
        """Test one block end. Layer and block indices are zero-based."""
        if face not in (-1, 1):
            raise ValueError("Face must be -1 or +1.")

        name = block_name(layer, block)

        # Read the selected block's geometry in world coordinates.
        geom = self.data.geom(name)

        # The rotation matrix's columns are the block's local axes in world coordinates.
        # Our blocks have their length along local x, so column 0 is the length direction.
        long_axis = geom.xmat.reshape(3, 3)[:, 0].copy()

        # MuJoCo box sizes are HALF dimensions.
        half_length = self.model.geom(name).size[0]

        # Start at the block center and move to the selected end face.
        contact = geom.xpos.copy() + face * half_length * long_axis

        # The push points inward from that face toward the block center.
        push_direction = -face * long_axis

        # Move backward along the push direction to obtain the approach target.
        target = contact - APPROACH_DISTANCE * push_direction

        return self.solve(target, push_direction)


def run_single():
    """Solve one target and display the selected configuration."""
    model, data = build_scene(SINGLE_TOWER_XY, SINGLE_TOWER_YAW_DEG)
    tester = IKTester(model, data)

    result = tester.test_block(
        SINGLE_LAYER,
        SINGLE_BLOCK,
        SINGLE_FACE,
    )

    # Highlight the selected block in red.
    model.geom(block_name(SINGLE_LAYER, SINGLE_BLOCK)).rgba[:] = [
        0.9, 0.2, 0.2, 1
    ]

    print(
        "Pose found"
        if result.found
        else "No solution found with these initial guesses"
    )
    print(f"Position error: {result.position_error_m * 1000:.1f} mm")
    print(f"Tool-to-push angle: {result.angle_deg:.1f} deg")
    print(f"Initial guesses tried: {result.attempts}")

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


def run_sweep():
    """Evaluate every configured tower setup and target block end."""
    setups = list(product(SWEEP_X, SWEEP_Y, SWEEP_YAW_DEG))
    targets = list(product(SWEEP_LAYERS, SWEEP_BLOCKS, SWEEP_FACES))

    if not setups or not targets:
        raise ValueError("The setup grid and target lists must not be empty.")

    if len(set(setups)) != len(setups):
        raise ValueError(
            "Sweep x, y, and yaw settings must not contain duplicates. "
            "Check for commas used instead of decimal points."
        )

    if len(set(targets)) != len(targets):
        raise ValueError("Sweep target settings must not contain duplicates.")

    # Validate target indices before starting a potentially long sweep.
    for layer, block, face in targets:
        block_name(layer, block)
        if face not in (-1, 1):
            raise ValueError("Sweep faces must be -1 or +1.")

    # Use a new folder per run so changing settings does not overwrite old results.
    folder = OUTPUT_DIR / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)

    detail_fields = [
        "tower_x_m",
        "tower_y_m",
        "tower_yaw_deg",
        "layer",
        "block",
        "face",
        "approach_distance_m",
        "pose_found",
        "position_error_mm",
        "angle_deg",
        "attempts",
        *[f"{name}_deg" for name in ARM_JOINTS],
    ]

    summary = []
    total_blocks = len({(layer, block) for layer, block, _ in targets})

    print(
        f"Testing {len(setups)} setups, "
        f"{len(targets)} block ends per setup.",
        flush=True,
    )

    with (folder / "block_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=detail_fields)
        writer.writeheader()

        for index, (x, y, yaw) in enumerate(setups, start=1):
            # Rebuild the fixed tower for this x/y/yaw combination.
            model, data = build_scene((x, y), yaw)
            tester = IKTester(model, data)

            found_blocks = set()
            found_faces = 0

            for layer, block, face in targets:
                result = tester.test_block(layer, block, face)

                row = {
                    "tower_x_m": x,
                    "tower_y_m": y,
                    "tower_yaw_deg": yaw,
                    "layer": layer,
                    "block": block,
                    "face": face,
                    "approach_distance_m": APPROACH_DISTANCE,
                    "pose_found": result.found,
                    "position_error_mm": result.position_error_m * 1000,
                    "angle_deg": result.angle_deg,
                    "attempts": result.attempts,
                }

                # Save the selected joint configuration for later inspection.
                row.update({
                    f"{name}_deg": angle
                    for name, angle in zip(
                        ARM_JOINTS, np.rad2deg(result.q)
                    )
                })
                writer.writerow(row)

                if result.found:
                    # A block counts once even if both ends have valid poses.
                    found_blocks.add((layer, block))
                    found_faces += 1

            setup_result = {
                "tower_x_m": x,
                "tower_y_m": y,
                "tower_yaw_deg": yaw,
                "blocks_with_pose": len(found_blocks),
                "blocks_tested": total_blocks,
                "faces_with_pose": found_faces,
            }

            # Also record how many blocks passed on each tested layer.
            for layer in SWEEP_LAYERS:
                setup_result[f"layer_{layer}_blocks"] = sum(
                    found_layer == layer
                    for found_layer, _ in found_blocks
                )

            summary.append(setup_result)

            # Save progress after each completed setup.
            handle.flush()

            # Rank setups by unique blocks, then by successful block ends.
            ranked = sorted(
                summary,
                key=lambda row: (
                    -row["blocks_with_pose"],
                    -row["faces_with_pose"],
                ),
            )

            with (folder / "setup_summary.csv").open("w", newline="") as output:
                summary_writer = csv.DictWriter(
                    output,
                    fieldnames=list(ranked[0]),
                )
                summary_writer.writeheader()
                summary_writer.writerows(ranked)

            print(
                f"[{index}/{len(setups)}] "
                f"x={x:.2f}, y={y:.2f}, yaw={yaw:g}: "
                f"{len(found_blocks)}/{total_blocks} blocks have an IK pose",
                flush=True,
            )

    print(f"Results: {folder}")
    return folder


def main():
    parser = argparse.ArgumentParser(
        description="SO-101 single-target IK or tower-placement sweep."
    )
    parser.add_argument(
        "--mode",
        choices=("single", "sweep"),
        default="single",
    )
    args = parser.parse_args()

    if (
        POSITION_TOL <= 0
        or ANGLE_PENALTY_SCALE_DEG <= 0
        or not 0 <= MAX_PUSH_ANGLE_DEG < 90
        or RANDOM_STARTS < 0
        or MAX_NFEV < 1
        or APPROACH_DISTANCE < 0
        or TOWER_LAYERS < 1
        or any(size <= 0 for size in BLOCK_SIZE)
    ):
        raise ValueError(
            "Check dimensions, IK tolerances, and starting guesses. "
            "The forward-facing cone must be less than 90 degrees."
        )

    print("Endpoint IK only: no collision or path checks.", flush=True)

    if args.mode == "sweep":
        run_sweep()
    else:
        run_single()


if __name__ == "__main__":
    main()
