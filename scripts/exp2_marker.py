import cv2
import numpy as np
import pyrealsense2 as rs
from datetime import datetime

collecting = False
frame_number = 0
samples = []

TARGET_ID = 0
MARKER_SIZE_M = 0.0285

# Marker corners required by SOLVEPNP_IPPE_SQUARE:
# top-left, top-right, bottom-right, bottom-left
half = MARKER_SIZE_M / 2
object_points = np.array(
    [
        [-half,  half, 0],
        [ half,  half, 0],
        [ half, -half, 0],
        [-half, -half, 0],
    ],
    dtype=np.float32,
)

dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_50
)

parameters = cv2.aruco.DetectorParameters()
parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
detector = cv2.aruco.ArucoDetector(dictionary, parameters)

pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(
    rs.stream.depth, 640, 480, rs.format.z16, 30
)
config.enable_stream(
    rs.stream.color, 640, 480, rs.format.bgr8, 30
)

profile = pipeline.start(config)
align = rs.align(rs.stream.color)

depth_sensor = profile.get_device().first_depth_sensor()
depth_scale = depth_sensor.get_depth_scale()

try:
    while True:
        frames = pipeline.wait_for_frames()
        aligned_frames = align.process(frames)

        color_frame = aligned_frames.get_color_frame()
        depth_frame = aligned_frames.get_depth_frame()

        if not color_frame or not depth_frame:
            continue

        image = np.asanyarray(color_frame.get_data())
        depth_raw = np.asanyarray(depth_frame.get_data())
        depth_m = depth_raw.astype(np.float32) * depth_scale

        # Obtain the RealSense RGB camera intrinsics.
        color_profile = color_frame.profile.as_video_stream_profile()
        intr = color_profile.get_intrinsics()

        camera_matrix = np.array(
            [
                [intr.fx, 0, intr.ppx],
                [0, intr.fy, intr.ppy],
                [0, 0, 1],
            ],
            dtype=np.float64,
        )

        dist_coeffs = np.array(intr.coeffs, dtype=np.float64)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        corners, ids, rejected = detector.detectMarkers(gray)
        display = image.copy()

        if ids is not None:
            cv2.aruco.drawDetectedMarkers(display, corners, ids)
            measurement = None

            for marker_corners, marker_id in zip(corners, ids.flatten()):
                if marker_id != TARGET_ID:
                    continue

                image_points = marker_corners.reshape(4, 2).astype(
                    np.float32
                )

                success, rvec, tvec = cv2.solvePnP(
                    object_points,
                    image_points,
                    camera_matrix,
                    dist_coeffs,
                    flags=cv2.SOLVEPNP_IPPE_SQUARE,
                )

                if not success:
                    continue

                # Construct transformation matrix T^C _M
                # rotation_matrix, _ = cv2.Rodrigues(rvec)
                # T_C_M = np.eye(4)
                # T_C_M[:3, :3] = rotation_matrix
                # T_C_M[:3, 3] = tvec.reshape(3)

                # print("Marker pose in camera frame:")
                # print(T_C_M)

                # Draw a 20 mm coordinate frame.
                cv2.drawFrameAxes(
                    display,
                    camera_matrix,
                    dist_coeffs,
                    rvec,
                    tvec,
                    0.020,
                    2,
                )

                x, y, z = tvec.reshape(3)

                # Median aligned depth near marker center.
                center = image_points.mean(axis=0)
                u = int(round(center[0]))
                v = int(round(center[1]))

                radius = 5
                x0 = max(0, u - radius)
                x1 = min(depth_m.shape[1], u + radius + 1)
                y0 = max(0, v - radius)
                y1 = min(depth_m.shape[0], v + radius + 1)

                roi = depth_m[y0:y1, x0:x1]
                valid_depth = roi[roi > 0]

                if valid_depth.size > 0:
                    depth_z = float(np.median(valid_depth))
                    depth_difference = abs(z - depth_z)
                else:
                    depth_z = float("nan")
                    depth_difference = float("nan")

                # Reprojection error.
                projected, _ = cv2.projectPoints(
                    object_points,
                    rvec,
                    tvec,
                    camera_matrix,
                    dist_coeffs,
                )
                projected = projected.reshape(4, 2)

                reprojection_error = np.mean(
                    np.linalg.norm(
                        projected - image_points,
                        axis=1,
                    )
                )

                measurement = [
                    x,
                    y,
                    z,
                    float(rvec[0, 0]),
                    float(rvec[1, 0]),
                    float(rvec[2, 0]),
                    depth_z,
                    depth_difference * 1000,
                    reprojection_error,
                ]

                cv2.circle(display, (u, v), 4, (0, 255, 255), -1)

                lines = [
                    f"ID: {marker_id}",
                    f"PnP XYZ: {x:.3f}, {y:.3f}, {z:.3f} m",
                    f"Depth Z: {depth_z:.3f} m",
                    f"Z difference: {depth_difference * 1000:.1f} mm",
                    f"Reprojection: {reprojection_error:.2f} px",
                ]

                for i, text in enumerate(lines):
                    cv2.putText(
                        display,
                        text,
                        (20, 30 + 25 * i),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )

        if collecting:
            frame_number += 1

            if measurement is None:
                # Preserve failed detections so detection rate can be measured.
                samples.append(
                    [frame_number, 0] + [np.nan] * 9
                )
            else:
                samples.append(
                    [frame_number, 1] + measurement
                )

            print(f"Collected {frame_number}/100")

            if frame_number == 100:
                data = np.array(samples, dtype=float)

                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"aruco_samples_{timestamp}.csv"

                header = (
                    "frame,detected,"
                    "x_m,y_m,z_m,"
                    "rvec_x,rvec_y,rvec_z,"
                    "depth_z_m,z_difference_mm,"
                    "reprojection_error_px"
                )

                np.savetxt(
                    filename,
                    data,
                    delimiter=",",
                    header=header,
                    comments="",
                )

                detected = data[:, 1] == 1
                valid = data[detected]

                print("\nExperiment complete")
                print(f"Detection rate: {100 * detected.mean():.1f}%")

                if len(valid) > 0:
                    position_std_mm = (
                        valid[:, 2:5].std(axis=0) * 1000
                    )

                    print(
                        "Position std XYZ:",
                        position_std_mm,
                        "mm",
                    )
                    print(
                        "Mean Z difference:",
                        valid[:, 9].mean(),
                        "mm",
                    )
                    print(
                        "Mean reprojection error:",
                        valid[:, 10].mean(),
                        "px",
                    )

                print(f"Saved {filename}")

                collecting = False
                frame_number = 0
                samples = []

        cv2.imshow("ArUco marker pose", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("s"):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"aruco_pose_{timestamp}.png"

            cv2.imwrite(filename, display)
            print(f"Saved {filename}")

        if key == ord("q"):
            break

        if key == ord("r") and not collecting:
            collecting = True
            frame_number = 0
            samples = []
            print("Starting 100-frame stationary experiment")

finally:
    pipeline.stop()
    cv2.destroyAllWindows()