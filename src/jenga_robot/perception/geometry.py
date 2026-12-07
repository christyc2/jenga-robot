import cv2
import numpy as np


def normalize(vector):
    return vector / np.linalg.norm(vector)


def pixel_rays(pixels, K, distortion):
    """Convert image pixels into unit-depth camera rays."""
    normalized = cv2.undistortPoints(
        np.asarray(pixels, dtype=np.float64).reshape(-1, 1, 2),
        K,
        distortion,
    ).reshape(-1, 2)

    return np.column_stack(
        (normalized, np.ones(len(normalized)))
    )


def points_from_depth_mask(depth_m, mask, K, distortion):
    """Back-project valid masked depth pixels into the camera frame."""
    ys, xs = np.nonzero(
        (mask > 0)
        & np.isfinite(depth_m)
        & (depth_m > 0)
    )

    depths = depth_m[ys, xs]

    if len(depths) == 0:
        return np.empty((0, 3))

    # Remove gross foreground/background measurements.
    median_depth = np.median(depths)
    keep = np.abs(depths - median_depth) < 0.03

    pixels = np.column_stack((xs[keep], ys[keep]))
    depths = depths[keep]

    rays = pixel_rays(pixels, K, distortion)
    return rays * depths[:, None]


def fit_plane(points, threshold_m=0.0025):
    """Fit n·p + d = 0 using SVD, then remove depth outliers."""
    centroid = np.mean(points, axis=0)
    _, _, Vt = np.linalg.svd(points - centroid)

    normal = normalize(Vt[-1])
    plane_d = -normal @ centroid

    residuals = np.abs(points @ normal + plane_d)
    inliers = points[residuals < threshold_m]

    if len(inliers) >= 30:
        centroid = np.mean(inliers, axis=0)
        _, _, Vt = np.linalg.svd(inliers - centroid)

        normal = normalize(Vt[-1])
        plane_d = -normal @ centroid

    inlier_ratio = len(inliers) / len(points)
    return normal, plane_d, inlier_ratio


def intersect_pixels_with_plane(
    pixels,
    normal,
    plane_d,
    K,
    distortion,
):
    rays = pixel_rays(pixels, K, distortion)
    denominators = rays @ normal
    distances = -plane_d / denominators

    return rays * distances[:, None]


def orient_normal_toward_camera(normal, point_on_plane):
    """Choose the plane-normal sign that points toward the camera."""
    normal = normalize(normal)

    if normal @ point_on_plane > 0:
        normal = -normal

    return normal


def project_points(points, K, distortion):
    image_points, _ = cv2.projectPoints(
        np.asarray(points, dtype=np.float64),
        np.zeros(3),
        np.zeros(3),
        K,
        distortion,
    )

    return image_points.reshape(-1, 2)


def angle_degrees(a, b):
    cosine = np.clip(
        normalize(a) @ normalize(b),
        -1.0,
        1.0,
    )
    return np.degrees(np.arccos(cosine))