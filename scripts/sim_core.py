"""Scene geometry and bounded IK shared by the Jenga experiments."""
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares


ARM_JOINTS = (
    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll",
)


@dataclass(frozen=True)
class SceneConfig:
    block_size: tuple = (0.075, 0.025, 0.015)
    tower_layers: int = 10
    tower_z: float = 0.0

    def __post_init__(self):
        if (len(self.block_size) != 3 or not np.isfinite(self.block_size).all()
                or min(self.block_size) <= 0 or self.tower_layers < 1
                or not isinstance(self.tower_layers, int) or not np.isfinite(self.tower_z)):
            raise ValueError("Use three positive block dimensions and a positive integer layer count.")


@dataclass(frozen=True)
class IKConfig:
    position_tol: float = 0.002
    max_angle_deg: float = 60.0
    angle_penalty_scale_deg: float = 5.0
    angle_eps: float = 1e-6
    random_starts: int = 10
    random_seed: int = 0
    max_nfev: int = 300
    tool_site: str = "gripperframe"
    tool_forward_axis: tuple = (1.0, 0.0, 0.0)

    def __post_init__(self):
        values = (self.position_tol, self.max_angle_deg,
                  self.angle_penalty_scale_deg, self.angle_eps)
        axis = np.asarray(self.tool_forward_axis, dtype=float)
        if (not np.isfinite(values).all() or self.position_tol <= 0
                or not 0 <= self.max_angle_deg < 90 or self.angle_penalty_scale_deg <= 0
                or self.angle_eps < 0 or self.random_starts < 0 or self.max_nfev < 1
                or not isinstance(self.random_starts, int) or not isinstance(self.max_nfev, int)
                or axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) == 0):
            raise ValueError("Check IK tolerances, iteration counts, and the tool's forward axis.")


@dataclass
class IKResult:
    found: bool
    q: np.ndarray                 # Radians, in ARM_JOINTS order; gripper opening is excluded.
    position_error_m: float
    angle_deg: float
    attempts: int
    cost: float


@dataclass
class BlockTarget:
    name: str
    geom_id: int
    layer: int
    block: int
    face: int
    contact: np.ndarray
    precontact: np.ndarray
    direction: np.ndarray          # World-coordinate unit vector pointing into the block.


def block_name(layer, block, tower_layers):
    if not isinstance(layer, (int, np.integer)) or not 0 <= layer < tower_layers:
        raise ValueError(f"Layer must be an integer between 0 and {tower_layers - 1}.")
    if not isinstance(block, (int, np.integer)) or block not in (0, 1, 2):
        raise ValueError("Block must be 0, 1, or 2.")
    return f"block_{layer}_{block}"


def yaw_quat(yaw_deg):
    # MuJoCo quaternions use [w, x, y, z]; yaw rotates about the vertical z-axis.
    half = np.deg2rad(yaw_deg) / 2
    return [np.cos(half), 0, 0, np.sin(half)]


def build_scene(scene_path, tower_xy, tower_yaw_deg, scene_config, pose_deg):
    """Load the robot and add a fixed tower; all dimensions use meters."""
    scene_path = Path(scene_path).expanduser().resolve()
    if not scene_path.is_file():
        raise FileNotFoundError(f"Scene XML not found: {scene_path}. Set SCENE or use --scene.")
    if len(tower_xy) != 2 or not np.isfinite((*tower_xy, tower_yaw_deg)).all():
        raise ValueError("Tower x, y, and yaw must be finite.")
    spec = mujoco.MjSpec.from_file(str(scene_path))
    tower = spec.worldbody.add_body(
        name="tower", pos=[*tower_xy, scene_config.tower_z], quat=yaw_quat(tower_yaw_deg),
    )
    length, width, height = scene_config.block_size
    for layer in range(scene_config.tower_layers):
        row = tower.add_body(
            name=f"layer_{layer}", pos=[0, 0, (layer + 0.5) * height],
            quat=yaw_quat((layer % 2) * 90),
        )
        for block in range(3):
            # Box sizes are half extents; fixed bodies keep the tower stationary.
            row.add_geom(
                name=block_name(layer, block, scene_config.tower_layers),
                type=mujoco.mjtGeom.mjGEOM_BOX, size=[length / 2, width / 2, height / 2],
                pos=[0, (block - 1) * width, 0],
                rgba=[0.80, 0.60 + 0.04 * (block % 2), 0.36, 1],
                contype=1, conaffinity=1,
            )
    model = spec.compile()
    data = mujoco.MjData(model)
    for name, degrees in pose_deg.items():
        joint = model.joint(name)
        angle = np.deg2rad(degrees)
        if not np.isfinite(angle) or (joint.limited[0] and not joint.range[0] <= angle <= joint.range[1]):
            raise ValueError(f"Initial angle for {name} exceeds its joint limits or is nonfinite.")
        data.joint(name).qpos[:] = angle
    mujoco.mj_forward(model, data)
    return model, data


def block_target(model, data, layer, block, face, approach_distance, tower_layers):
    """Return the selected end-face center and a target outside that face."""
    if face not in (-1, 1) or not np.isfinite(approach_distance) or approach_distance < 0:
        raise ValueError("Use face -1/+1 and a nonnegative approach distance.")
    name = block_name(layer, block, tower_layers)
    geom = data.geom(name)
    # Rotation-matrix columns are the block's local axes expressed in the world frame.
    long_axis = geom.xmat.reshape(3, 3)[:, 0].copy()
    contact = geom.xpos.copy() + face * model.geom(name).size[0] * long_axis
    direction = -face * long_axis
    return BlockTarget(name, model.geom(name).id, layer, block, face,
                       contact, contact - approach_distance * direction, direction)


class IKTester:
    """Numerical IK for five bounded arm joints with a tool-direction cone."""

    def __init__(self, model, data, config):
        self.model, self.data, self.config = model, data, config
        self.addresses = [int(model.joint(name).qposadr[0]) for name in ARM_JOINTS]
        for name in ARM_JOINTS:
            joint = model.joint(name)
            if joint.type[0] != mujoco.mjtJoint.mjJNT_HINGE or not joint.limited[0]:
                raise ValueError(f"{name} must be a limited hinge joint.")
        self.lower, self.upper = np.array([model.joint(name).range for name in ARM_JOINTS]).T
        if np.any(self.lower >= self.upper):
            raise ValueError("Arm joints need nonempty joint limits.")
        self.tool_site_id = model.site(config.tool_site).id
        self.max_angle = np.deg2rad(config.max_angle_deg)
        self.angle_scale = np.deg2rad(config.angle_penalty_scale_deg)
        self.forward_axis = np.asarray(config.tool_forward_axis, dtype=float).copy()
        self.forward_axis /= np.linalg.norm(self.forward_axis)
        self.start_q = self.get_arm()
        rng = np.random.default_rng(config.random_seed)
        random_guesses = rng.uniform(self.lower, self.upper, size=(config.random_starts, len(ARM_JOINTS)))
        self.starts = [self.start_q.copy(), *random_guesses]

    def get_arm(self):
        return self.data.qpos[self.addresses].copy()

    def set_arm(self, q):
        q = np.asarray(q, dtype=float)
        if q.shape != (len(ARM_JOINTS),) or not np.isfinite(q).all():
            raise ValueError("An arm configuration must contain five finite angles in radians.")
        self.data.qpos[self.addresses] = q
        # Forward kinematics and contact detection run without advancing simulation time.
        mujoco.mj_forward(self.model, self.data)

    def tool_position(self):
        return self.data.site_xpos[self.tool_site_id].copy()

    def errors(self, target, direction):
        tool_axis = self.data.site_xmat[self.tool_site_id].reshape(3, 3) @ self.forward_axis
        angle = np.arccos(np.clip(tool_axis @ direction, -1, 1))
        return self.tool_position() - target, float(angle)

    def iter_attempts(self, target, direction, starts=None):
        """Yield every attempted solution so callers can try different IK branches."""
        target, direction = np.asarray(target, float), np.asarray(direction, float)
        if (target.shape != (3,) or direction.shape != (3,)
                or not np.isfinite(target).all() or not np.isfinite(direction).all()
                or np.linalg.norm(direction) == 0):
            raise ValueError("IK needs a finite target and a nonzero direction, both with three entries.")
        direction = direction / np.linalg.norm(direction)
        guesses = self.starts if starts is None else starts

        def residual(q):
            self.set_arm(q)
            position_error, angle = self.errors(target, direction)
            # Inside the cone, orientation contributes no penalty; only excess angle costs.
            excess = max(0.0, angle - self.max_angle)
            return np.r_[position_error / self.config.position_tol, excess / self.angle_scale]

        for attempt, guess in enumerate(guesses, start=1):
            candidate = least_squares(residual, np.clip(guess, self.lower, self.upper),
                                      bounds=(self.lower, self.upper), max_nfev=self.config.max_nfev)
            # Reapply x because the last residual call may have used a finite-difference perturbation.
            self.set_arm(candidate.x)
            position_error, angle = self.errors(target, direction)
            distance = float(np.linalg.norm(position_error))
            found = distance <= self.config.position_tol and angle <= self.max_angle + self.config.angle_eps
            yield IKResult(bool(found), candidate.x.copy(), distance, float(np.rad2deg(angle)),
                           attempt, float(candidate.cost))

    def solve(self, target, direction, starts=None):
        """Preserve the original behavior: return the first accepted solution."""
        best = None
        for result in self.iter_attempts(target, direction, starts):
            if best is None or result.found or result.cost < best.cost:
                best = result
            attempts = result.attempts
            if result.found:
                break
        if best is None:
            raise ValueError("At least one IK initial guess is required.")
        best.attempts = attempts
        self.set_arm(best.q)
        return best
