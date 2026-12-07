import csv
import cv2
import numpy as np
import pyrealsense2 as rs

pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(
    rs.stream.depth, 640, 480, rs.format.z16, 30
)
config.enable_stream(
    rs.stream.color, 640, 480, rs.format.bgr8, 30
)

profile = pipeline.start(config)

depth_sensor = profile.get_device().first_depth_sensor()
depth_scale = depth_sensor.get_depth_scale()

align = rs.align(rs.stream.color)

reference_distances = [0.30, 0.43, 0.55]
results = []

try:
    for reference_m in reference_distances:
        input(
            f"\nPlace the target at {reference_m:.2f} m "
            "and press Enter..."
        )

        # Allow the stream and target to stabilize
        for _ in range(30):
            frames = pipeline.wait_for_frames()
            align.process(frames)

        frame_medians = []
        invalid_pixel_count = 0
        total_pixel_count = 0

        for _ in range(100):
            frames = pipeline.wait_for_frames()
            aligned_frames = align.process(frames)

            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()

            if not depth_frame or not color_frame:
                continue

            depth_image = np.asanyarray(depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())

            height, width = depth_image.shape
            u = width // 2
            v = height // 2

            # 21 x 21 center region
            radius = 10
            depth_roi = depth_image[
                v - radius : v + radius + 1,
                u - radius : u + radius + 1
            ]

            total_pixel_count += depth_roi.size
            invalid_pixel_count += np.count_nonzero(depth_roi == 0)

            valid_raw_depths = depth_roi[depth_roi > 0]

            if valid_raw_depths.size > 0:
                median_depth_m = (
                    np.median(valid_raw_depths) * depth_scale
                )
                frame_medians.append(median_depth_m)

            # Show where the measurement is taken
            cv2.rectangle(
                color_image,
                (u - radius, v - radius),
                (u + radius, v + radius),
                (0, 255, 0),
                2
            )

            cv2.imshow("Measurement region", color_image)
            cv2.waitKey(1)

        frame_medians = np.array(frame_medians)

        estimated_m = np.median(frame_medians)
        absolute_error_m = abs(estimated_m - reference_m)
        temporal_std_m = np.std(frame_medians)
        invalid_percent = (
            100 * invalid_pixel_count / total_pixel_count
        )

        result = {
            "reference_m": reference_m,
            "estimated_m": estimated_m,
            "absolute_error_m": absolute_error_m,
            "temporal_std_m": temporal_std_m,
            "invalid_percent": invalid_percent,
        }

        results.append(result)

        print(f"Reference:       {reference_m:.4f} m")
        print(f"Estimated:       {estimated_m:.4f} m")
        print(f"Absolute error:  {absolute_error_m:.4f} m")
        print(f"Temporal std:    {temporal_std_m:.4f} m")
        print(f"Invalid pixels:  {invalid_percent:.2f}%")

finally:
    pipeline.stop()
    cv2.destroyAllWindows()

with open("depth_validation.csv", "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)