"""Collision validation, RRT-Connect, and constrained approaches for a fixed tower."""
from dataclasses import dataclass, field
from itertools import combinations, product
import time

import mujoco
import numpy as np

from sim_core import ARM_JOINTS, IKResult


@dataclass(frozen=True)
class MotionConfig:
    joint_check_step_deg: float = 2.0
    rrt_step_deg: float = 10.0
    rrt_iterations: int = 1200
    random_seed: int = 0
    max_ik_candidates: int = 3
    candidate_separation_deg: float = 1.0
    max_configuration_checks: int = 12000
    approach_step_m: float = 0.002
    joint_jump_warning_deg: float = 12.0
    contact_gap_m: float = 0.0001
    contact_penetration_m: float = 0.0001
    tip_contact_radius_m: float = 0.025
    contact_face_tol_m: float = 0.0002
    contact_refine_joint_tol_deg: float = 0.001
    contact_refine_steps: int = 24
    collision_clearance_m: float = 0.0
    # Only the fixed base's floor mounting is exempt; base-to-tower checks remain active.
    mount_body: str = "base"
    floor_geom: str = "floor"
    ignored_body_pairs: tuple = ()
    # Body/mesh selectors avoid allowing the gripper's servo housing to contact the block.
    tip_meshes: tuple = (("gripper", "wrist_roll_follower_so101_v1"),
                         ("moving_jaw_so101_v1", "moving_jaw_so101_v1"))
    tip_geom_names: tuple = ()

    def __post_init__(self):
        positive = (self.joint_check_step_deg, self.rrt_step_deg,
                    self.candidate_separation_deg, self.approach_step_m,
                    self.joint_jump_warning_deg, self.tip_contact_radius_m,
                    self.contact_refine_joint_tol_deg)
        nonnegative = (self.contact_gap_m, self.contact_penetration_m,
                       self.collision_clearance_m, self.contact_face_tol_m)
        counts = (self.rrt_iterations, self.max_ik_candidates,
                  self.max_configuration_checks, self.contact_refine_steps)
        if (not np.isfinite((*positive, *nonnegative)).all() or min(positive) <= 0
                or min(nonnegative) < 0 or any(not isinstance(n, int) or n < 1 for n in counts)):
            raise ValueError("Motion resolutions and budgets must be positive; contact tolerances cannot be negative.")


@dataclass
class Validation:
    valid: bool
    reason: str = ""
    geom1: str = ""
    geom2: str = ""
    distance_m: float | None = None
    segment: int | None = None
    fraction: float | None = None
    contact_found: bool = False
    contact_point_world: tuple | None = None
    gripper_point_world: tuple | None = None
    tip_distance_m: float | None = None


@dataclass
class PathResult:
    path: list = field(default_factory=list)
    iterations: int = 0
    validation: Validation = field(default_factory=lambda: Validation(False, "not_attempted"))
    failed_q: np.ndarray | None = None
    max_ik_joint_step_deg: float = 0.0
    joint_jump_count: int = 0
    max_jump_joint: str = ""
    tool_to_goal_m: float | None = None


@dataclass
class MotionResult:
    ik: IKResult
    ik_found: bool = False
    endpoint_valid: bool = False
    transit_found: bool = False
    approach_valid: bool = False
    failure_stage: str = "ik"
    failure: Validation = field(default_factory=lambda: Validation(False, "no_solution_found"))
    transit: list = field(default_factory=list)
    approach: list = field(default_factory=list)
    ik_attempts: int = 0
    candidates_tested: int = 0
    rrt_iterations: int = 0
    configuration_checks: int = 0
    elapsed_s: float = 0.0
    failed_q: np.ndarray | None = None
    max_ik_joint_step_deg: float = 0.0
    joint_jump_count: int = 0
    max_jump_joint: str = ""
    contact: Validation | None = None
    contact_tool_to_goal_m: float | None = None

    @property
    def complete(self):
        return self.approach_valid


class SearchBudgetExceeded(RuntimeError):
    pass


def interpolate_segment(q_start, q_end, step_rad):
    """Include both endpoints and limit each joint's change between samples."""
    q_start, q_end = np.asarray(q_start, float), np.asarray(q_end, float)
    if (q_start.shape != q_end.shape or q_start.ndim != 1
            or not np.isfinite(q_start).all() or not np.isfinite(q_end).all()
            or not np.isfinite(step_rad) or step_rad <= 0):
        raise ValueError("Segment endpoints must be finite vectors; the sampling step must be positive.")
    # Limited joints interpolate directly; wrapping through +/-pi could cross their limits.
    count = max(1, int(np.ceil(np.max(np.abs(q_end - q_start)) / step_rad)))
    for fraction in np.linspace(0, 1, count + 1):
        yield float(fraction), q_start + fraction * (q_end - q_start)


def path_length(path):
    """Joint-space length in radians; this is not Cartesian distance or execution time."""
    return float(sum(np.linalg.norm(b - a) for a, b in zip(path[:-1], path[1:])))


class CollisionChecker:
    """Check explicit geometry pairs, including static base versus static tower."""

    def __init__(self, tester, config):
        self.tester, self.model, self.data, self.config = tester, tester.model, tester.data, config
        self.checks = 0
        self.rrt_iterations = 0
        self.check_limit = None
        model = self.model
        root = int(model.site_bodyid[tester.tool_site_id])
        while model.body_parentid[root] != 0:
            root = int(model.body_parentid[root])
        self.robot_root = root

        def in_robot(body):
            while body != 0 and body != root:
                body = int(model.body_parentid[body])
            return body == root

        self.robot_bodies = {b for b in range(1, model.nbody) if in_robot(b)}
        selected, fallback = [], []
        for body in sorted(self.robot_bodies):
            geoms = list(range(int(model.body_geomadr[body]),
                               int(model.body_geomadr[body] + model.body_geomnum[body])))
            active = [g for g in geoms if model.geom_contype[g] or model.geom_conaffinity[g]]
            # Some models omit collision geoms on the base; its visual meshes are conservative fallbacks.
            selected.extend(active or geoms)
            if geoms and not active:
                fallback.append(model.body(body).name)
            if model.body_jntnum[body] and not geoms:
                raise ValueError(f"Moving body {model.body(body).name} has no collision geometry.")
        self.robot_geoms = set(selected)
        if not self.robot_geoms:
            raise ValueError("The robot has no usable collision geometry.")
        environment = [g for g in range(model.ngeom) if model.geom_bodyid[g] not in self.robot_bodies
                       and (model.geom_contype[g] or model.geom_conaffinity[g])]
        if not environment:
            raise ValueError("The environment has no active collision geometry.")
        excluded = {int(signature) for signature in model.exclude_signature}
        ignored = set()
        for name1, name2 in config.ignored_body_pairs:
            ignored.add(tuple(sorted((model.body(name1).id, model.body(name2).id))))
        floor = model.geom(config.floor_geom).id
        mount = model.body(config.mount_body).id
        if model.body_weldid[mount] != 0:
            raise ValueError("The floor mounting exemption must name a body fixed to the world.")
        pairs = []
        for g1, g2 in combinations(selected, 2):
            b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
            ordered = tuple(sorted((b1, b2)))
            # Same-link and adjacent-link geometry intentionally overlaps near joint assemblies.
            adjacent = model.body_parentid[b1] == b2 or model.body_parentid[b2] == b1
            if (model.body_weldid[b1] == model.body_weldid[b2] or adjacent
                    or ordered in ignored or ordered[0] * 65536 + ordered[1] in excluded):
                continue
            pairs.append((g1, g2))
        for robot, env in product(selected, environment):
            b1, b2 = int(model.geom_bodyid[robot]), int(model.geom_bodyid[env])
            if env == floor and b1 == mount:
                continue
            if tuple(sorted((b1, b2))) not in ignored:
                pairs.append((robot, env))
        self.pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
        self.plane_pairs = np.any(model.geom_type[self.pairs] == mujoco.mjtGeom.mjGEOM_PLANE, axis=1)
        self.radius_sums = model.geom_rbound[self.pairs].sum(axis=1)
        self.tip_geoms = set()
        if config.tip_geom_names:
            self.tip_geoms = {model.geom(name).id for name in config.tip_geom_names}
        else:
            tip_selectors = {tuple(selector) for selector in config.tip_meshes}
            for g in selected:
                mesh_id = int(model.geom_dataid[g]) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH else -1
                if mesh_id >= 0:
                    selector = (model.body(int(model.geom_bodyid[g])).name, model.mesh(mesh_id).name)
                    if selector in tip_selectors:
                        self.tip_geoms.add(g)
        if not self.tip_geoms or not self.tip_geoms <= self.robot_geoms:
            raise ValueError("Set TIP_GEOM_NAMES or TIP_MESHES to identify the physical contact tip geometry.")
        self.audit = {
            "robot_root": model.body(root).name,
            "robot_geometries": [self.geom_label(g) for g in selected],
            "environment_geometries": [self.geom_label(g) for g in environment],
            "visual_fallback_bodies": fallback,
            "tip_geometries": [self.geom_label(g) for g in sorted(self.tip_geoms)],
            "checked_pairs": len(self.pairs),
            "self_collision_exclusions": "same welded assembly, adjacent links, XML excludes, configured pairs",
            "mount_exemption": [config.mount_body, config.floor_geom],
            "mesh_collision_geometry": "convex hulls; inspect geometry for conservative false collisions",
            "contact_goal": "first near-tip contact anywhere on the selected block end face",
            "tip_contact_radius_m": config.tip_contact_radius_m,
        }

    def geom_label(self, geom):
        model = self.model
        name = model.geom(int(geom)).name
        body = model.body(int(model.geom_bodyid[geom])).name
        return name or f"{body}:geom_{geom}"

    def begin_budget(self):
        self.check_limit = self.checks + self.config.max_configuration_checks

    def _target_contact(self, g1, g2, distance, witness, target):
        """Classify a physical contact using its location on both shapes."""
        robot = g2 if g1 == target.geom_id else g1
        points = witness.reshape(2, 3)
        robot_point, block_point = (points[1], points[0]) if g1 == target.geom_id else points
        tip_distance = float(np.linalg.norm(robot_point - self.tester.tool_position()))
        details = dict(geom1=self.geom_label(g1), geom2=self.geom_label(g2),
                       distance_m=float(distance), contact_point_world=tuple(block_point),
                       gripper_point_world=tuple(robot_point), tip_distance_m=tip_distance)
        if robot not in self.tip_geoms or tip_distance > self.config.tip_contact_radius_m:
            return Validation(False, "contact_outside_tip_region", **details)
        if self.model.geom_type[target.geom_id] != mujoco.mjtGeom.mjGEOM_BOX:
            raise ValueError("End-face contact classification requires a box-shaped target block.")
        # Transform the block-side witness into the block frame to identify the selected end face.
        rotation = self.data.geom_xmat[target.geom_id].reshape(3, 3)
        local = rotation.T @ (block_point - self.data.geom_xpos[target.geom_id])
        half = self.model.geom_size[target.geom_id]
        tolerance = self.config.contact_face_tol_m
        on_end = abs(local[0] - target.face * half[0]) <= tolerance
        inside_face = np.all(np.abs(local[1:]) <= half[1:] + tolerance)
        if not on_end or not inside_face:
            return Validation(False, "contact_outside_selected_end_face", **details)
        if distance < -self.config.contact_penetration_m:
            return Validation(False, "target_penetration", **details)
        return Validation(True, "acceptable_contact", contact_found=True, **details)

    def check_configuration(self, q, contact_target=None):
        self.checks += 1
        if self.check_limit is not None and self.checks > self.check_limit:
            raise SearchBudgetExceeded("configuration_check_budget_exhausted")
        q = np.asarray(q, dtype=float)
        if q.shape != self.tester.lower.shape or not np.isfinite(q).all():
            return Validation(False, "invalid_joint_configuration")
        if np.any(q < self.tester.lower) or np.any(q > self.tester.upper):
            return Validation(False, "joint_limit")
        self.tester.set_arm(q)
        contact = None
        # Bounding spheres cheaply discard distant pairs; planes need explicit distance checks.
        centers = self.data.geom_xpos[self.pairs]
        center_distances = np.linalg.norm(centers[:, 0] - centers[:, 1], axis=1)
        buffer = max(self.config.collision_clearance_m,
                     self.config.contact_gap_m if contact_target is not None else 0.0)
        near = self.plane_pairs | (center_distances <= self.radius_sums + buffer + 1e-8)
        for g1, g2 in self.pairs[near]:
            target_pair = contact_target is not None and contact_target.geom_id in (g1, g2)
            threshold = self.config.contact_gap_m if target_pair else self.config.collision_clearance_m
            witness = np.zeros(6)
            # Signed distance is positive for separation and negative for penetration.
            distance = mujoco.mj_geomDistance(self.model, self.data, int(g1), int(g2),
                                             max(0.001, threshold + 1e-8), witness)
            if distance > threshold:
                continue
            if not target_pair:
                return Validation(False, "collision", self.geom_label(g1), self.geom_label(g2), float(distance))
            candidate = self._target_contact(g1, g2, distance, witness, contact_target)
            if not candidate.valid:
                return candidate
            if contact is None or distance < contact.distance_m:
                contact = candidate
        # Check every relevant pair before accepting contact; another part may hit a neighboring block.
        return contact if contact is not None else Validation(True)

    def check_segment(self, q_start, q_end):
        for fraction, q in interpolate_segment(q_start, q_end, np.deg2rad(self.config.joint_check_step_deg)):
            check = self.check_configuration(q)
            if not check.valid:
                check.fraction = fraction
                return check
        return Validation(True)

    def check_path(self, path):
        if not path:
            return Validation(False, "empty_path")
        if len(path) == 1:
            return self.check_configuration(path[0])
        for index, (start, end) in enumerate(zip(path[:-1], path[1:])):
            check = self.check_segment(start, end)
            if not check.valid:
                check.segment = index
                return check
        return Validation(True)

    def check_contact(self, q, target):
        check = self.check_configuration(q, target)
        if not check.valid or check.contact_found:
            return check
        return Validation(False, "tip_contact_not_established")


def _trace(nodes, parents, index):
    path = []
    while index != -1:
        path.append(nodes[index].copy())
        index = parents[index]
    return path[::-1]


def plan_transit(checker, q_start, q_goal, rng):
    """Try joint interpolation, then bidirectional RRT-Connect with validated edges."""
    q_start, q_goal = np.asarray(q_start, float), np.asarray(q_goal, float)
    for q, label in ((q_start, "invalid_start"), (q_goal, "invalid_goal")):
        check = checker.check_configuration(q)
        if not check.valid:
            check.reason = f"{label}: {check.reason}"
            return PathResult(validation=check)
    if checker.check_segment(q_start, q_goal).valid:
        return PathResult([q_start.copy(), q_goal.copy()], validation=Validation(True))
    tester, config = checker.tester, checker.config
    # Each tree stores joint configurations and parent indices for reconstructing a connected path.
    trees = [([q_start.copy()], [-1]), ([q_goal.copy()], [-1])]
    step = np.deg2rad(config.rrt_step_deg)

    def extend(tree, target):
        nodes, parents = tree
        nearest = int(np.argmin(np.linalg.norm(np.asarray(nodes) - target, axis=1)))
        difference = target - nodes[nearest]
        distance = np.linalg.norm(difference)
        if distance < 1e-10:
            return "reached", nearest
        q_new = nodes[nearest] + difference * min(1.0, step / distance)
        if not checker.check_segment(nodes[nearest], q_new).valid:
            return "trapped", nearest
        nodes.append(q_new.copy())
        parents.append(nearest)
        return ("reached" if distance <= step else "advanced"), len(nodes) - 1

    for iteration in range(1, config.rrt_iterations + 1):
        checker.rrt_iterations = getattr(checker, "rrt_iterations", 0) + 1
        active = (iteration - 1) % 2
        other = 1 - active
        sample = rng.uniform(tester.lower, tester.upper)
        status, index = extend(trees[active], sample)
        if status == "trapped":
            continue
        target = trees[active][0][index]
        status_other = "advanced"
        # CONNECT repeatedly extends the other tree toward this node until blocked or joined.
        while status_other == "advanced":
            status_other, index_other = extend(trees[other], target)
        if status_other != "reached":
            continue
        branch_active = _trace(*trees[active], index)
        branch_other = _trace(*trees[other], index_other)
        start_branch, goal_branch = ((branch_active, branch_other) if active == 0
                                     else (branch_other, branch_active))
        path = start_branch + goal_branch[-2::-1]
        # Tree orientation alternates, so revalidate the assembled start-to-goal path explicitly.
        check = checker.check_path(path)
        if check.valid:
            return PathResult(path, iteration, check)
    return PathResult(iterations=config.rrt_iterations,
                      validation=Validation(False, "rrt_iteration_budget_exhausted"))


def _approach_segment(checker, q_start, q_end, target, p_start, p_end):
    """Stop at the first sampled contact or failure and refine its bracket."""
    tester, config = checker.tester, checker.config
    path, previous_fraction = [q_start.copy()], None

    def inspect(fraction):
        q = q_start + fraction * (q_end - q_start)
        state = checker.check_configuration(q, target)
        if state.valid:
            expected = p_start + fraction * (p_end - p_start)
            error, angle = tester.errors(expected, target.direction)
            if np.linalg.norm(error) > tester.config.position_tol:
                return Validation(False, "approach_line_deviation")
            if angle > tester.max_angle + tester.config.angle_eps:
                return Validation(False, "approach_angle")
        return state

    for fraction, q in interpolate_segment(q_start, q_end, np.deg2rad(config.joint_check_step_deg)):
        state = inspect(fraction)
        if state.valid and not state.contact_found:
            if fraction > 0:
                path.append(q.copy())
            previous_fraction = fraction
            continue
        if previous_fraction is not None:
            # A trial step may overshoot contact; bisect from the last clear sample instead of accepting penetration.
            lower, upper = previous_fraction, fraction
            for _ in range(config.contact_refine_steps):
                if np.max(np.abs(q_end - q_start)) * (upper - lower) <= np.deg2rad(config.contact_refine_joint_tol_deg):
                    break
                middle = (lower + upper) / 2
                trial = inspect(middle)
                if trial.valid and not trial.contact_found:
                    lower = middle
                else:
                    upper = middle
            fraction = upper
            state = inspect(fraction)
            q = q_start + fraction * (q_end - q_start)
        state.fraction = fraction
        if state.valid and state.contact_found:
            path.append(q.copy())
            return PathResult(path, validation=state,
                              tool_to_goal_m=float(np.linalg.norm(tester.tool_position() - target.contact)))
        return PathResult(path, validation=state, failed_q=q.copy())
    return PathResult(path, validation=Validation(True))


def plan_approach(checker, q_precontact, target):
    """Follow a straight Cartesian approach, ending at the first acceptable physical touch."""
    tester, config = checker.tester, checker.config
    distance = np.linalg.norm(target.contact - target.precontact)
    steps = max(1, int(np.ceil(distance / config.approach_step_m)))
    desired = np.linspace(target.precontact, target.contact, steps + 1)
    path = [q_precontact.copy()]
    max_step, jump_count, max_joint = 0.0, 0, ""

    def finish(check, failed_q=None, tool_to_goal=None):
        return PathResult(path, validation=check, failed_q=failed_q,
                          max_ik_joint_step_deg=max_step, joint_jump_count=jump_count,
                          max_jump_joint=max_joint, tool_to_goal_m=tool_to_goal)

    for index in range(1, steps + 1):
        # Warm-starting encourages the same IK branch rather than unrelated joint configurations.
        solution = tester.solve(desired[index], target.direction, starts=[path[-1]])
        if not solution.found:
            return finish(Validation(False, "approach_ik_failed", segment=index - 1), solution.q.copy())
        changes = np.rad2deg(np.abs(solution.q - path[-1]))
        largest = int(np.argmax(changes))
        if changes[largest] > max_step:
            max_step, max_joint = float(changes[largest]), ARM_JOINTS[largest]
        # Large IK changes are diagnostic only; intermediate collision and task checks still decide validity.
        jump_count += int(changes[largest] > config.joint_jump_warning_deg)
        segment = _approach_segment(checker, path[-1], solution.q, target,
                                    desired[index - 1], desired[index])
        path.extend(segment.path[1:])
        if not segment.validation.valid or segment.validation.contact_found:
            segment.validation.segment = index - 1
            return finish(segment.validation, segment.failed_q, segment.tool_to_goal_m)
    check = checker.check_contact(path[-1], target)
    return finish(check, None if check.valid else tester.get_arm())


def evaluate_target(tester, checker, target, seed):
    """Try several distinct IK candidates and keep the deepest successful validation stage."""
    started, before_checks = time.perf_counter(), checker.checks
    before_iterations = checker.rrt_iterations
    best, candidates, attempts = None, [], 0
    for candidate in tester.iter_attempts(target.precontact, target.direction):
        attempts = candidate.attempts
        if best is None or (candidate.found and not best.found) or (not best.found and candidate.cost < best.cost):
            best = candidate
        if candidate.found and all(np.max(np.abs(candidate.q - old.q)) >
                                   np.deg2rad(checker.config.candidate_separation_deg) for old in candidates):
            candidates.append(candidate)
        if len(candidates) >= checker.config.max_ik_candidates:
            break
    result = MotionResult(ik=best, ik_found=bool(candidates), ik_attempts=attempts)
    checker.begin_budget()
    depth = 0
    try:
        if not candidates:
            return result
        start_check = checker.check_configuration(tester.start_q)
        if not start_check.valid:
            result.failure_stage, result.failure = "start", start_check
            result.failed_q = tester.start_q.copy()
            return result
        for index, candidate in enumerate(candidates):
            result.candidates_tested += 1
            check = checker.check_configuration(candidate.q)
            if not check.valid:
                if depth == 0:
                    result.failure_stage, result.failure = "endpoint", check
                    result.failed_q = candidate.q.copy()
                continue
            result.endpoint_valid = True
            if depth < 1:
                depth, result.ik = 1, candidate
                result.failed_q = None
            # Seed each candidate independently so outcomes do not depend on earlier candidates' search lengths.
            rng = np.random.default_rng(np.random.SeedSequence([checker.config.random_seed, seed, index]))
            transit = plan_transit(checker, tester.start_q, candidate.q, rng)
            if not transit.validation.valid:
                if depth == 1:
                    result.failure_stage, result.failure = "transit", transit.validation
                continue
            result.transit_found = True
            depth, result.ik = 2, candidate
            result.transit = transit.path
            approach = plan_approach(checker, candidate.q, target)
            result.approach = approach.path
            result.failed_q = approach.failed_q
            result.max_ik_joint_step_deg = approach.max_ik_joint_step_deg
            result.joint_jump_count = approach.joint_jump_count
            result.max_jump_joint = approach.max_jump_joint
            result.contact_tool_to_goal_m = approach.tool_to_goal_m
            if not approach.validation.valid:
                result.failure_stage, result.failure = "approach", approach.validation
                continue
            result.ik = candidate
            result.transit, result.approach = transit.path, approach.path
            result.approach_valid = True
            result.contact = approach.validation
            result.failure_stage, result.failure = "", Validation(True)
            break
    except SearchBudgetExceeded as exc:
        result.failure_stage, result.failure = "budget", Validation(False, str(exc))
    finally:
        result.configuration_checks = checker.checks - before_checks
        result.rrt_iterations = checker.rrt_iterations - before_iterations
        result.elapsed_s = time.perf_counter() - started
        checker.check_limit = None
        display_q = result.approach[-1] if result.complete else result.failed_q
        tester.set_arm(result.ik.q if display_q is None else display_q)
    return result
