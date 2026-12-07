import csv
import time

import cv2
import numpy as np

from jenga_robot.perception.geometry import (
    angle_degrees,
    fit_plane,
    intersect_pixels_with_plane,
    normalize,
    orient_normal_toward_camera,
    points_from_depth_mask,
    project_points,
)
from jenga_robot.camera.realsense_camera import RealSenseCamera


BLOCK_LENGTH_M = 0.075

# Experiment 2 mean marker pose.
R_CAMERA_MARKER = np.array(
    [
        [0.867604, -0.002212,  0.497251],
        [-0.089835, -0.984233, 0.152365],
        [0.489074, -0.176863, -0.854123],
    ]
)

T_CAMERA_MARKER = np.array(
    [-0.033889, -0.019832, 0.412848]
)

# Marker center was 5 mm left of the block-face center.
# This assumes marker +X points toward the block-face center.
MARKER_TO_FACE_CENTER = np.array([0.005, 0.0, 0.0])

NUMBER_OF_FRAMES = 100


def select_face(image):
    """
    Click the wooden end-face corners in this order:
    top-left, top-right, bottom-right, bottom-left.
    """
    corners = []
    window = "Select block end face"

    def mouse_callback(event, x, y, flags, data):
        if event == cv2.EVENT_LBUTTONDOWN and len(corners) < 4:
            corners.append([x, y])

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, mouse_callback)

    while True:
        display = image.copy()

        for index, corner in enumerate(corners):
            point = tuple(corner)
            cv2.circle(display, point, 5, (0, 0, 255), -1)
            cv2.putText(
                display,
                str(index + 1),
                (point[0] + 5, point[1] - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2,
            )

        cv2.putText(
            display,
            "Click TL, TR, BR, BL | Enter: accept | r: reset",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            2,
        )

        cv2.imshow(window, display)
        key = cv2.waitKey(20) & 0xFF

        if key == ord("r"):
            corners.clear()
        elif key in (10, 13) and len(corners) == 4:
            break

    cv2.destroyWindow(window)
    return np.array(corners, dtype=np.float32)


def main():
    reference_face_center = (
        T_CAMERA_MARKER
        + R_CAMERA_MARKER @ MARKER_TO_FACE_CENTER
    )

    reference_outward = orient_normal_toward_camera(
        R_CAMERA_MARKER[:, 2],
        reference_face_center,
    )

    reference_push = -reference_outward

    reference_block_center = (
        reference_face_center
        + BLOCK_LENGTH_M / 2 * reference_push
    )

    results = []
    annotated_image = None

    with RealSenseCamera() as camera:
        first_rgb, first_depth, _ = camera.get_frame()
        corners = select_face(first_rgb)

        center_pixel = np.mean(corners, axis=0)

        # Use only the inner portion to avoid neighboring block surfaces.
        inner_corners = (
            center_pixel
            + 0.70 * (corners - center_pixel)
        )

        for frame_index in range(NUMBER_OF_FRAMES):
            rgb, depth_m, timestamp_ms = camera.get_frame()

            mask = np.zeros(depth_m.shape, dtype=np.uint8)
            cv2.fillConvexPoly(
                mask,
                np.round(inner_corners).astype(np.int32),
                255,
            )

            points = points_from_depth_mask(
                depth_m,
                mask,
                camera.K,
                camera.distortion,
            )

            if len(points) < 30:
                continue

            normal, plane_d, inlier_ratio = fit_plane(points)

            corner_points = intersect_pixels_with_plane(
                corners,
                normal,
                plane_d,
                camera.K,
                camera.distortion,
            )

            face_center = np.mean(corner_points, axis=0)

            outward_normal = orient_normal_toward_camera(
                normal,
                face_center,
            )

            push_direction = -outward_normal

            block_center = (
                face_center
                + BLOCK_LENGTH_M / 2 * push_direction
            )

            results.append(
                [
                    frame_index,
                    timestamp_ms,
                    *face_center,
                    *block_center,
                    *push_direction,
                    inlier_ratio,
                ]
            )

            if annotated_image is None:
                annotated_image = rgb.copy()

                cv2.polylines(
                    annotated_image,
                    [np.round(corners).astype(np.int32)],
                    True,
                    (0, 255, 0),
                    2,
                )

                axis_3d = np.array(
                    [
                        face_center,
                        face_center + 0.05 * push_direction,
                    ]
                )

                axis_2d = project_points(
                    axis_3d,
                    camera.K,
                    camera.distortion,
                )

                start = tuple(np.round(axis_2d[0]).astype(int))
                end = tuple(np.round(axis_2d[1]).astype(int))

                cv2.arrowedLine(
                    annotated_image,
                    start,
                    end,
                    (0, 0, 255),
                    3,
                )

    if not results:
        raise RuntimeError("No valid block poses were estimated.")

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    csv_name = f"exp3_markerless_{timestamp}.csv"
    image_name = f"exp3_markerless_{timestamp}.png"

    header = [
        "frame",
        "timestamp_ms",
        "face_x_m",
        "face_y_m",
        "face_z_m",
        "block_x_m",
        "block_y_m",
        "block_z_m",
        "push_x",
        "push_y",
        "push_z",
        "plane_inlier_ratio",
    ]

    with open(csv_name, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(results)

    cv2.imwrite(image_name, annotated_image)

    data = np.array(results, dtype=float)

    block_centers = data[:, 5:8]
    push_directions = data[:, 8:11]

    mean_block_center = np.mean(block_centers, axis=0)
    block_center_std = np.std(block_centers, axis=0)

    mean_push = normalize(np.mean(push_directions, axis=0))

    angular_deviations = [
        angle_degrees(direction, mean_push)
        for direction in push_directions
    ]

    position_error_mm = (
        1000
        * np.linalg.norm(
            mean_block_center - reference_block_center
        )
    )

    print("\nExperiment 3 results")
    print("--------------------")
    print(
        f"Successful frames: {len(results)}/{NUMBER_OF_FRAMES}"
    )
    print(
        "Mean block center [m]:",
        np.round(mean_block_center, 6),
    )
    print(
        "Translation std [mm]:",
        np.round(1000 * block_center_std, 3),
    )
    print(
        f"Markerless-reference difference: "
        f"{position_error_mm:.2f} mm"
    )
    print(
        f"Push-direction difference: "
        f"{angle_degrees(mean_push, reference_push):.2f} degrees"
    )
    print(
        f"Mean angular deviation: "
        f"{np.mean(angular_deviations):.2f} degrees"
    )
    print(f"Saved: {csv_name}")
    print(f"Saved: {image_name}")


if __name__ == "__main__":
    main()