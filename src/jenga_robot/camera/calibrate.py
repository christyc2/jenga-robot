"""Stationary-camera SO-101 calibration using an ArUco marker on the gripper.

Collect diverse stationary poses, then fit camera-to-base and gripper-to-marker
transforms jointly. This script never commands robot motion.

The URDF's joint zero convention must match the follower's calibrated degrees.
The returned frame is the URDF base_link, and the camera frame is RGB optical.
"""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
MOTOR_KEYS = ("shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos")


def xyz(s):
    return np.fromstring(s, sep=" ", dtype=float)


def origin(node):
    T = np.eye(4)
    if node is None:
        return T
    roll, pitch, yaw = xyz(node.get("rpy", "0 0 0"))
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    T[:3, :3] = Rz @ Ry @ Rx
    T[:3, 3] = xyz(node.get("xyz", "0 0 0"))
    return T


def forward_kinematics(urdf_path, q_deg):
    """Return base_link <- gripper_frame_link from a serial URDF chain."""
    root = ET.parse(urdf_path).getroot()
    by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
    chain = []
    link = "gripper_frame_link"
    while link != "base_link":
        joint = by_child.get(link)
        if joint is None:
            raise ValueError(f"No URDF chain from {link} to base_link")
        chain.append(joint)
        link = joint.find("parent").get("link")
    T = np.eye(4)
    angles = dict(zip(JOINTS, q_deg))
    for joint in reversed(chain):
        T = T @ origin(joint.find("origin"))
        kind = joint.get("type")
        if kind in ("revolute", "continuous"):
            name = joint.get("name")
            if name not in angles:
                raise ValueError(f"Unexpected arm joint in URDF: {name}")
            axis = xyz(joint.find("axis").get("xyz"))
            rvec = axis / np.linalg.norm(axis) * np.deg2rad(angles[name])
            R, _ = cv2.Rodrigues(rvec)
            Q = np.eye(4)
            Q[:3, :3] = R
            T = T @ Q
        elif kind != "fixed":
            raise ValueError(f"Unsupported URDF joint: {joint.get('name')} ({kind})")
    return T


def marker_pose(image, K, distortion, detector, marker_id, marker_size):
    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    if ids is None or marker_id not in ids.flatten():
        return None
    points = corners[int(np.flatnonzero(ids.flatten() == marker_id)[0])].reshape(4, 2)
    h = marker_size / 2
    square = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float32)
    ok, rvec, tvec = cv2.solvePnP(square, points, K, distortion, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return None
    reprojected, _ = cv2.projectPoints(square, rvec, tvec, K, distortion)
    error = float(np.linalg.norm(reprojected.reshape(4, 2) - points, axis=1).mean())
    T = np.eye(4)
    T[:3, :3], _ = cv2.Rodrigues(rvec)
    T[:3, 3] = tvec.ravel()
    return T, error, corners, ids


def observation_q(robot):
    obs = robot.get_observation()
    if not all(k in obs for k in MOTOR_KEYS):
        raise KeyError(f"Expected {MOTOR_KEYS}; got {list(obs)}")
    return np.array([float(obs[k]) for k in MOTOR_KEYS])


def collect(args):
    import pyrealsense2 as rs
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    robot = SO101Follower(SO101FollowerConfig(port=args.port, id=args.robot_id, use_degrees=True))
    camera = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params)
    samples = []
    if args.output.exists():
        samples = json.loads(args.output.read_text())["samples"]
        print(f"Resuming {len(samples)} existing poses")
    camera_started = False
    try:
        robot.connect(calibrate=False)
        if not robot.is_calibrated:
            raise RuntimeError("Use the existing calibrated follower id; motor readings are not calibrated")
        print("Support the follower arm before disabling torque; it may fall or sag.")
        input("Press Enter once you are supporting it (Ctrl-C cancels): ")
        robot.bus.disable_torque()
        camera.start(config)
        camera_started = True
        print("Place marker rigidly on gripper. Move supported arm by hand; press c to sample, q to quit.")
        while True:
            frame = camera.wait_for_frames().get_color_frame()
            if not frame:
                continue
            intr = frame.profile.as_video_stream_profile().get_intrinsics()
            K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], float)
            dist = np.asarray(intr.coeffs, float)
            image = np.asanyarray(frame.get_data())
            found = marker_pose(image, K, dist, detector, args.marker_id, args.marker_size)
            view = image.copy()
            if found is not None:
                cv2.aruco.drawDetectedMarkers(view, found[2], found[3])
            cv2.putText(view, f"Poses: {len(samples)}  c: capture  q: quit", (12, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 255, 0), 2)
            cv2.imshow("Eye-to-hand calibration", view)
            key = cv2.waitKey(1) & 0xff
            if key == ord('q'):
                break
            if key != ord('c'):
                continue
            q_before = observation_q(robot)
            poses, errors = [], []
            for _ in range(20):
                color = camera.wait_for_frames().get_color_frame()
                if color:
                    item = marker_pose(np.asanyarray(color.get_data()), K, dist,
                                       detector, args.marker_id, args.marker_size)
                    if item and item[1] < 1.0:
                        poses.append(item[0])
                        errors.append(item[1])
            q_after = observation_q(robot)
            if len(poses) < 15 or np.max(np.abs(q_after - q_before)) > .5:
                print("Rejected: marker not reliably visible or arm moved during capture")
                continue
            S = sum(T[:3, :3] for T in poses)
            U, _, Vt = np.linalg.svd(S)
            D = np.diag([1, 1, np.linalg.det(U @ Vt)])
            T_CM = np.eye(4)
            T_CM[:3, :3] = U @ D @ Vt
            T_CM[:3, 3] = np.median([T[:3, 3] for T in poses], axis=0)
            samples.append({"q_deg": ((q_before + q_after) / 2).tolist(),
                            "T_C_M": T_CM.tolist(), "reprojection_px": float(np.mean(errors))})
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps({"marker_size_m": args.marker_size,
                                              "robot_id": args.robot_id, "samples": samples}, indent=2))
            print(f"Saved pose {len(samples)}: reprojection {np.mean(errors):.2f} px")
    finally:
        if camera_started:
            camera.stop()
        cv2.destroyAllWindows()
        if robot.is_connected:
            robot.disconnect()


def solve_handeye(T_BE, T_CM):
    # Eye-to-hand inversion: supply E<-B (rather than B<-E) to calibrateHandEye.
    # The returned 'camera-to-gripper' is now B<-C, our desired transform.
    T_EB = [np.linalg.inv(T) for T in T_BE]
    R_BC, t_BC = cv2.calibrateHandEye(
        [T[:3, :3] for T in T_EB], [T[:3, 3] for T in T_EB],
        [T[:3, :3] for T in T_CM], [T[:3, 3] for T in T_CM],
        method=cv2.CALIB_HAND_EYE_TSAI,
    )
    T_BC = np.eye(4)
    T_BC[:3, :3], T_BC[:3, 3] = R_BC, np.asarray(t_BC).ravel()
    return T_BC


def fit(args):
    data = json.loads(args.input.read_text())
    samples = data["samples"]
    if len(samples) < 8:
        raise ValueError("Collect at least 8 distinct arm poses, with varied joint orientations")
    T_BE = [forward_kinematics(args.urdf, s["q_deg"]) for s in samples]
    T_CM = [np.array(s["T_C_M"], dtype=float) for s in samples]
    # Set aside the final two poses before fitting. They must differ from the rest.
    T_BC_train = solve_handeye(T_BE[:-2], T_CM[:-2])
    train_markers = [np.linalg.inv(b) @ T_BC_train @ c for b, c in zip(T_BE[:-2], T_CM[:-2])]
    reference = np.median([T[:3, 3] for T in train_markers], axis=0)
    heldout_markers = [np.linalg.inv(b) @ T_BC_train @ c for b, c in zip(T_BE[-2:], T_CM[-2:])]
    heldout_mm = [float(np.linalg.norm(T[:3, 3] - reference) * 1000) for T in heldout_markers]
    T_BC = solve_handeye(T_BE, T_CM)
    # E<-M should be the same for every pose; its scatter checks the fit.
    T_EM = [np.linalg.inv(Tb) @ T_BC @ Tc for Tb, Tc in zip(T_BE, T_CM)]
    centers = np.array([T[:3, 3] for T in T_EM])
    center = np.median(centers, axis=0)
    residual_mm = np.linalg.norm(centers - center, axis=1) * 1000
    S = sum(T[:3, :3] for T in T_EM)
    U, _, Vt = np.linalg.svd(S)
    D = np.diag([1, 1, np.linalg.det(U @ Vt)])
    R = U @ D @ Vt
    angles = [np.degrees(np.arccos(np.clip((np.trace(R.T @ T[:3, :3]) - 1) / 2, -1, 1)))
              for T in T_EM]
    T_EM_mean = np.eye(4)
    T_EM_mean[:3, :3], T_EM_mean[:3, 3] = R, center
    result = {"T_B_C": T_BC.tolist(), "T_E_M": T_EM_mean.tolist(),
              "base_frame": "base_link", "camera_frame": "RGB optical",
              "gripper_frame": "gripper_frame_link", "sample_count": len(samples),
              "marker_center_residual_mm": np.round(residual_mm, 2).tolist(),
              "marker_orientation_residual_deg": np.round(angles, 2).tolist(),
              "last_two_heldout_marker_error_mm": np.round(heldout_mm, 2).tolist()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print("Validate on new arm poses and a non-contact target before commanding any approach.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--port", required=True, help="FOLLOWER port, not leader port")
    c.add_argument("--robot-id", required=True, help="Existing calibrated follower id")
    c.add_argument("--marker-id", type=int, default=0)
    c.add_argument("--marker-size", type=float, default=0.0285, help="Outer black square, meters")
    c.add_argument("--output", type=Path, default=Path("calibration_samples.json"))
    f = sub.add_parser("fit")
    f.add_argument("--urdf", type=Path, required=True, help="SO101 new-calib URDF")
    f.add_argument("--input", type=Path, default=Path("calibration_samples.json"))
    f.add_argument("--output", type=Path, default=Path("camera_to_base.json"))
    args = parser.parse_args()
    {"collect": collect, "fit": fit}[args.command](args)


if __name__ == "__main__":
    main()
