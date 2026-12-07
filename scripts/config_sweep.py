"""Run one SO-101 approach or compare tower placements using shared planning code."""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import hashlib
from itertools import product
import json
from pathlib import Path
import platform
import time

import mujoco
import numpy as np
import scipy

from sim_core import ARM_JOINTS, IKConfig, IKTester, SceneConfig, block_name, block_target, build_scene
from motion_planning import CollisionChecker, MotionConfig, evaluate_target, interpolate_segment, path_length


# ==================== EXPERIMENT SETTINGS ====================
# scripts/ lives in jenga_robot/; its sibling so101-sim/ contains the robot model.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCENE = PROJECT_ROOT.parent / "so101-sim/Simulation/SO101/scene.xml"
OUTPUT_DIR = PROJECT_ROOT / "outputs/simulation"

# Degrees here, radians inside the calculations. The gripper opening remains fixed.
POSE_DEG = {"shoulder_pan": 0, "shoulder_lift": 0, "elbow_flex": 0,
            "wrist_flex": 0, "wrist_roll": 0, "gripper": 0}
BLOCK_SIZE = (0.075, 0.025, 0.015)
TOWER_LAYERS = 10
TOWER_Z = 0.0

# ZERO-BASED: bottom layer 0, blocks 0/1/2; face -1/+1 follows the block's local x-axis.
SINGLE_TOWER_XY = (0.40, 0.0)
SINGLE_TOWER_YAW_DEG = 45
SINGLE_LAYER = 5
SINGLE_BLOCK = 2
SINGLE_FACE = 1

SWEEP_X = (0.10, 0.20, 0.30, 0.40, 0.50)
SWEEP_Y = (-0.20, -0.10, 0.0, 0.10, 0.20)
SWEEP_YAW_DEG = (30, 45, 60)
SWEEP_LAYERS = (1, 2, 4, 5, 7, 8)
SWEEP_BLOCKS = (0, 1, 2)
SWEEP_FACES = (-1, 1)

# --shortlist tests these layouts instead of the full position/yaw grid.
SHORTLIST = ((0.30, 0.0, 45), (0.40, 0.0, 45), (0.40, -0.10, 30),
             (0.40, 0.10, 60), (0.50, 0.0, 45))
APPROACH_DISTANCE = 0.03
POSITION_TOL = 0.002
MAX_PUSH_ANGLE_DEG = 60
ANGLE_PENALTY_SCALE_DEG = 5
ANGLE_EPS = 1e-6
RANDOM_STARTS = 10
RANDOM_SEED = 0
MAX_NFEV = 300
TOOL_SITE = "gripperframe"
TOOL_FORWARD_AXIS = (1.0, 0.0, 0.0)

# Collision sampling and tree extension are different resolutions, both in joint space.
JOINT_CHECK_STEP_DEG = 2.0
RRT_STEP_DEG = 10.0
RRT_ITERATIONS = 1200
MAX_CONFIGURATION_CHECKS = 12000
MAX_IK_CANDIDATES = 3
CANDIDATE_SEPARATION_DEG = 1.0
APPROACH_STEP_M = 0.002
JOINT_JUMP_WARNING_DEG = 12.0    # Diagnostic threshold; does not reject a motion.
COLLISION_CLEARANCE_M = 0.0
CONTACT_GAP_M = 0.0001
CONTACT_PENETRATION_M = 0.0001
# Any side of either designated finger may contact within this distance of gripperframe.
TIP_CONTACT_RADIUS_M = 0.025
CONTACT_FACE_TOL_M = 0.0002
CONTACT_REFINE_JOINT_TOL_DEG = 0.001
CONTACT_REFINE_STEPS = 24
MOUNT_BODY = "base"
FLOOR_GEOM = "floor"
IGNORED_BODY_PAIRS = ()
TIP_GEOM_NAMES = ()
TIP_MESHES = (("gripper", "wrist_roll_follower_so101_v1"),
              ("moving_jaw_so101_v1", "moving_jaw_so101_v1"))
# =============================================================


def settings(max_angle_deg=None):
    scene = SceneConfig(BLOCK_SIZE, TOWER_LAYERS, TOWER_Z)
    ik = IKConfig(
        position_tol=POSITION_TOL,
        max_angle_deg=MAX_PUSH_ANGLE_DEG if max_angle_deg is None else max_angle_deg,
        angle_penalty_scale_deg=ANGLE_PENALTY_SCALE_DEG, angle_eps=ANGLE_EPS,
        random_starts=RANDOM_STARTS, random_seed=RANDOM_SEED, max_nfev=MAX_NFEV,
        tool_site=TOOL_SITE, tool_forward_axis=TOOL_FORWARD_AXIS,
    )
    motion = MotionConfig(
        joint_check_step_deg=JOINT_CHECK_STEP_DEG, rrt_step_deg=RRT_STEP_DEG,
        rrt_iterations=RRT_ITERATIONS, random_seed=RANDOM_SEED,
        max_ik_candidates=MAX_IK_CANDIDATES, candidate_separation_deg=CANDIDATE_SEPARATION_DEG,
        max_configuration_checks=MAX_CONFIGURATION_CHECKS, approach_step_m=APPROACH_STEP_M,
        joint_jump_warning_deg=JOINT_JUMP_WARNING_DEG,
        collision_clearance_m=COLLISION_CLEARANCE_M, contact_gap_m=CONTACT_GAP_M,
        contact_penetration_m=CONTACT_PENETRATION_M, tip_contact_radius_m=TIP_CONTACT_RADIUS_M,
        contact_face_tol_m=CONTACT_FACE_TOL_M, contact_refine_joint_tol_deg=CONTACT_REFINE_JOINT_TOL_DEG,
        contact_refine_steps=CONTACT_REFINE_STEPS,
        mount_body=MOUNT_BODY, floor_geom=FLOOR_GEOM, ignored_body_pairs=IGNORED_BODY_PAIRS,
        tip_geom_names=TIP_GEOM_NAMES, tip_meshes=TIP_MESHES,
    )
    if not np.isfinite(APPROACH_DISTANCE) or APPROACH_DISTANCE <= 0:
        raise ValueError("APPROACH_DISTANCE must be positive for approach planning.")
    return scene, ik, motion


def validate_grid(setups, targets, layers):
    if not setups or not targets:
        raise ValueError("The setup grid and target lists must not be empty.")
    if len(set(setups)) != len(setups):
        raise ValueError("Sweep x/y/yaw settings contain duplicates; check decimal points versus commas.")
    if len(set(targets)) != len(targets):
        raise ValueError("Sweep targets contain duplicates.")
    for x, y, yaw in setups:
        if not np.isfinite((x, y, yaw)).all():
            raise ValueError("Tower coordinates and yaw must be finite.")
    for layer, block, face in targets:
        block_name(layer, block, layers)
        if face not in (-1, 1):
            raise ValueError("Sweep faces must be -1 or +1.")


def target_seed(setup, target):
    # Stable hashes give each target repeatable samples independent of sweep order or shortlist selection.
    text = json.dumps([*[float(v) for v in setup], *[int(v) for v in target]])
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little")


def new_run(args, configs, setups, targets):
    folder = args.output_dir.expanduser().resolve() / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    metadata = {
        "scene_path": str(args.scene.expanduser().resolve()),
        "scene_xml_sha256": hashlib.sha256(args.scene.expanduser().read_bytes()).hexdigest(),
        "scene_config": asdict(configs[0]), "ik_config": asdict(configs[1]),
        "motion_config": asdict(configs[2]), "pose_deg": POSE_DEG,
        "approach_distance_m": APPROACH_DISTANCE, "setups": setups, "targets": targets,
        "motion_checked": not args.ik_only, "created_local": datetime.now().astimezone().isoformat(),
        "contact_goal": "first detected near-tip contact on the selected block end face, refined from the last clear sample",
        "script_sha256": {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                          for name in ("sim_core.py", "motion_planning.py", "config_sweep.py")},
        "versions": {"python": platform.python_version(), "mujoco": mujoco.__version__,
                     "numpy": np.__version__, "scipy": scipy.__version__},
        "validation": "Discrete joint-space collision checks; fixed tower; no dynamics or executed push.",
    }
    (folder / "run_settings.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return folder


def target_row(setup, indices, ik_result, motion_result=None):
    x, y, yaw = setup
    layer, block, face = indices
    row = {
        "tower_x_m": x, "tower_y_m": y, "tower_yaw_deg": yaw,
        "layer": layer, "block": block, "face": face, "approach_distance_m": APPROACH_DISTANCE,
        "pose_found": ik_result.found, "position_error_mm": ik_result.position_error_m * 1000,
        "angle_deg": ik_result.angle_deg, "attempts": ik_result.attempts,
    }
    row.update({f"{name}_deg": value for name, value in zip(ARM_JOINTS, np.rad2deg(ik_result.q))})
    # Empty motion fields mean 'not evaluated', keeping IK-only runs distinct from failed planning.
    row.update(dict.fromkeys(("endpoint_valid", "transit_found", "approach_valid", "failure_stage",
                              "failure_reason", "collision_geom1", "collision_geom2", "collision_distance_mm",
                              "failed_segment", "failed_fraction", "ik_attempts_total", "candidates_tested",
                              "rrt_iterations", "configuration_checks", "planning_elapsed_s",
                              "joint_path_length_rad", "path_file", "joint_jump_count",
                              "max_ik_joint_step_deg", "max_jump_joint", "contact_geom",
                              "contact_x_m", "contact_y_m", "contact_z_m", "contact_gap_mm",
                              "tip_contact_distance_mm", "contact_tool_to_goal_mm"), ""))
    if motion_result is not None:
        failure = motion_result.failure
        row.update({
            "pose_found": motion_result.ik_found, "endpoint_valid": motion_result.endpoint_valid,
            "transit_found": motion_result.transit_found, "approach_valid": motion_result.approach_valid,
            "failure_stage": motion_result.failure_stage, "failure_reason": failure.reason,
            "collision_geom1": failure.geom1, "collision_geom2": failure.geom2,
            "collision_distance_mm": "" if failure.distance_m is None else failure.distance_m * 1000,
            "failed_segment": "" if failure.segment is None else failure.segment,
            "failed_fraction": "" if failure.fraction is None else failure.fraction,
            "ik_attempts_total": motion_result.ik_attempts, "candidates_tested": motion_result.candidates_tested,
            "rrt_iterations": motion_result.rrt_iterations, "configuration_checks": motion_result.configuration_checks,
            "planning_elapsed_s": motion_result.elapsed_s,
            "joint_jump_count": motion_result.joint_jump_count,
            "max_ik_joint_step_deg": motion_result.max_ik_joint_step_deg,
            "max_jump_joint": motion_result.max_jump_joint,
        })
        if motion_result.complete:
            full_path = motion_result.transit + motion_result.approach[1:]
            row["joint_path_length_rad"] = path_length(full_path)
            contact = motion_result.contact
            if contact is not None:
                row.update(contact_geom=contact.geom1, contact_gap_mm=contact.distance_m * 1000,
                           tip_contact_distance_mm=contact.tip_distance_m * 1000)
                row.update(dict(zip(("contact_x_m", "contact_y_m", "contact_z_m"), contact.contact_point_world)))
                if motion_result.contact_tool_to_goal_m is not None:
                    row["contact_tool_to_goal_mm"] = motion_result.contact_tool_to_goal_m * 1000
    return row


def save_path(folder, setup_index, indices, setup, result):
    if not result.complete:
        return ""
    layer, block, face = indices
    relative = Path("paths") / f"setup_{setup_index:03d}_layer_{layer}_block_{block}_face_{face:+d}.npz"
    (folder / "paths").mkdir(exist_ok=True)
    # Save radians and experiment geometry together so playback does not depend on today's settings.
    contact = result.contact
    np.savez_compressed(folder / relative, transit=np.asarray(result.transit),
                        approach=np.asarray(result.approach), tower_setup=np.asarray(setup),
                        target=np.asarray(indices), joint_names=np.asarray(ARM_JOINTS),
                        contact_point_world=np.asarray(contact.contact_point_world if contact else [], dtype=float),
                        gripper_point_world=np.asarray(contact.gripper_point_world if contact else [], dtype=float))
    return relative.as_posix()


def summarize(setup, rows, tested_layers, motion_checked):
    def unique_blocks(field):
        return {(r["layer"], r["block"]) for r in rows if r[field] is True}

    ik_blocks = unique_blocks("pose_found")
    summary = dict(zip(("tower_x_m", "tower_y_m", "tower_yaw_deg"), setup))
    summary.update(blocks_with_pose=len(ik_blocks), blocks_tested=len({(r["layer"], r["block"]) for r in rows}),
                   faces_with_pose=sum(r["pose_found"] is True for r in rows))
    for layer in tested_layers:
        summary[f"layer_{layer}_blocks"] = sum(l == layer for l, _ in ik_blocks)
    fields = (("endpoint_valid", "blocks_with_collision_free_pose"),
              ("transit_found", "blocks_with_transit_path"),
              ("approach_valid", "blocks_with_valid_sequence"))
    for field, name in fields:
        summary[name] = len(unique_blocks(field)) if motion_checked else ""
    summary["faces_with_valid_sequence"] = sum(r["approach_valid"] is True for r in rows) if motion_checked else ""
    for layer in tested_layers:
        summary[f"layer_{layer}_valid_sequences"] = (sum(l == layer for l, _ in unique_blocks("approach_valid"))
                                                     if motion_checked else "")
    # Use one shortest successful end per block so two-sided access does not distort the tie breaker.
    lengths = {}
    for row in rows:
        if row["approach_valid"] is True:
            key = row["layer"], row["block"]
            lengths[key] = min(lengths.get(key, float("inf")), row["joint_path_length_rad"])
    summary["mean_joint_path_length_rad"] = float(np.mean(list(lengths.values()))) if lengths else ""
    return summary


def write_summary(folder, summary, motion_checked):
    def rank(row):
        if not motion_checked:
            return (-row["blocks_with_pose"], -row["faces_with_pose"])
        length = row["mean_joint_path_length_rad"]
        return (-row["blocks_with_valid_sequence"],
                float("inf") if length == "" else length,
                -row["blocks_with_transit_path"], -row["blocks_with_collision_free_pose"])

    ranked = sorted(summary, key=rank)
    with (folder / "setup_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ranked[0]))
        writer.writeheader()
        writer.writerows(ranked)


def run_experiment(args, configs, setups, targets):
    validate_grid(setups, targets, configs[0].tower_layers)
    folder = new_run(args, configs, setups, targets)
    print(f"Testing {len(setups)} setups, {len(targets)} ends each. Results: {folder}", flush=True)
    summary, writer, last = [], None, None
    layers = sorted({layer for layer, _, _ in targets})
    with (folder / "block_results.csv").open("w", newline="") as handle:
        for setup_index, setup in enumerate(setups):
            x, y, yaw = setup
            model, data = build_scene(args.scene, (x, y), yaw, configs[0], POSE_DEG)
            tester = IKTester(model, data, configs[1])
            checker = None if args.ik_only else CollisionChecker(tester, configs[2])
            if checker is not None:
                (folder / f"collision_audit_{setup_index:03d}.json").write_text(json.dumps(checker.audit, indent=2) + "\n")
            rows = []
            for indices in targets:
                target = block_target(model, data, *indices, APPROACH_DISTANCE, configs[0].tower_layers)
                if checker is None:
                    result, motion = tester.solve(target.precontact, target.direction), None
                else:
                    motion = evaluate_target(tester, checker, target, target_seed(setup, indices))
                    result = motion.ik
                row = target_row(setup, indices, result, motion)
                if motion is not None:
                    row["path_file"] = save_path(folder, setup_index, indices, setup, motion)
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                handle.flush()
                rows.append(row)
                if args.mode == "single":
                    print(json.dumps(row, indent=2), flush=True)
                last = model, data, tester, target, motion
            summary.append(summarize(setup, rows, layers, not args.ik_only))
            write_summary(folder, summary, not args.ik_only)
            score = summary[-1]
            suffix = "" if args.ik_only else f", {score['blocks_with_valid_sequence']} complete approaches"
            print(f"[{setup_index + 1}/{len(setups)}] x={x:g}, y={y:g}, yaw={yaw:g}: "
                  f"{score['blocks_with_pose']}/{score['blocks_tested']} blocks with IK{suffix}", flush=True)
    if args.mode == "single" and not args.no_viewer:
        model, data, tester, target, motion = last
        if motion is None:
            path = [tester.get_arm()]
        elif motion.complete:
            path = motion.transit + motion.approach[1:]
        elif motion.failed_q is not None:
            print("Viewer holds the failed configuration for inspection; this is not an accepted path.")
            path = [motion.failed_q]
        else:
            path = motion.transit if motion.transit else [motion.ik.q]
        show_path(model, data, tester, target, path)
    return folder


def show_path(model, data, tester, target, path):
    """Loop a kinematic replay; playback speed is unrelated to actuator limits."""
    import mujoco.viewer
    model.geom(target.name).rgba[:] = [0.9, 0.2, 0.2, 1]
    samples = [path[0]]
    for start, end in zip(path[:-1], path[1:]):
        samples.extend(q for fraction, q in interpolate_segment(start, end, np.deg2rad(1)) if fraction > 0)
    print("Viewer: kinematic replay, not a dynamically simulated push. Close the window to finish.")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        with viewer.lock():
            viewer.opt.frame = mujoco.mjtFrame.mjFRAME_SITE
            viewer.opt.sitegroup[3] = 1
        while viewer.is_running():
            for q in samples:
                if not viewer.is_running():
                    break
                with viewer.lock():
                    tester.set_arm(q)
                viewer.sync()
                time.sleep(1 / 30)
            if viewer.is_running():
                time.sleep(0.4)


def replay(args):
    path_file = args.replay.expanduser().resolve()
    folder = path_file.parent.parent
    metadata = json.loads((folder / "run_settings.json").read_text())
    with np.load(path_file, allow_pickle=False) as saved:
        setup, indices = saved["tower_setup"], saved["target"].astype(int)
        if tuple(saved["joint_names"]) != ARM_JOINTS:
            raise ValueError("Saved joint ordering does not match this implementation.")
        path = list(saved["transit"]) + list(saved["approach"])[1:]
    scene_config = SceneConfig(**metadata["scene_config"])
    ik_config = IKConfig(**metadata["ik_config"])
    scene_path = args.scene if args.scene != SCENE else Path(metadata["scene_path"])
    model, data = build_scene(scene_path, setup[:2], setup[2], scene_config, metadata["pose_deg"])
    tester = IKTester(model, data, ik_config)
    target = block_target(model, data, *indices, metadata["approach_distance_m"], scene_config.tower_layers)
    show_path(model, data, tester, target, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("single", "sweep"), default="single")
    parser.add_argument("--scene", type=Path, default=SCENE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--shortlist", action="store_true", help="Sweep only the five shortlisted layouts.")
    parser.add_argument("--ik-only", action="store_true", help="Run the original endpoint-only IK experiment.")
    parser.add_argument("--no-viewer", action="store_true", help="Save single-case results without opening a GUI.")
    parser.add_argument("--max-angle-deg", type=float, help="Override the tool-direction cone for this run.")
    parser.add_argument("--limit-setups", type=int, help="Run only the first N setups as a smoke check.")
    parser.add_argument("--replay", type=Path, help="Replay a saved paths/*.npz using its run_settings.json.")
    args = parser.parse_args()
    if args.replay is not None:
        replay(args)
        return
    configs = settings(args.max_angle_deg)
    if args.mode == "single":
        setups = [(*SINGLE_TOWER_XY, SINGLE_TOWER_YAW_DEG)]
        targets = [(SINGLE_LAYER, SINGLE_BLOCK, SINGLE_FACE)]
    else:
        setups = list(SHORTLIST) if args.shortlist else list(product(SWEEP_X, SWEEP_Y, SWEEP_YAW_DEG))
        targets = list(product(SWEEP_LAYERS, SWEEP_BLOCKS, SWEEP_FACES))
    if args.limit_setups is not None:
        if args.limit_setups < 1:
            parser.error("--limit-setups must be positive.")
        setups = setups[:args.limit_setups]
    print("Sampled kinematic checks: fixed tower, no executed push or dynamics.", flush=True)
    run_experiment(args, configs, setups, targets)


if __name__ == "__main__":
    main()
