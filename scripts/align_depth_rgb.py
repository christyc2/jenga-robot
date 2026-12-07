import pyrealsense2 as rs
import numpy as np
import cv2

pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

pipeline.start(config)

# Create this once—not inside the loop
align = rs.align(rs.stream.color)
colorizer = rs.colorizer()

try:
    while True:
        # Original synchronized frames
        frames = pipeline.wait_for_frames()

        # Spatially align depth to the RGB image
        aligned_frames = align.process(frames)

        # IMPORTANT: use frames from aligned_frames afterward
        aligned_depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()

        if not aligned_depth_frame or not color_frame:
            continue

        color_image = np.asanyarray(color_frame.get_data())
        aligned_depth_image = np.asanyarray(
            aligned_depth_frame.get_data()
        )

        # Colorize aligned depth for visualization
        depth_colormap = np.asanyarray(
            colorizer.colorize(aligned_depth_frame).get_data()
        )

        # Overlay RGB and colorized depth
        overlay = cv2.addWeighted(
            color_image, 0.65,
            depth_colormap, 0.35,
            0
        )

        # Depth at the RGB image's center pixel
        height, width = color_image.shape[:2]
        u, v = width // 2, height // 2
        distance_m = aligned_depth_frame.get_distance(u, v)

        cv2.circle(overlay, (u, v), 5, (0, 255, 0), -1)
        cv2.putText(
            overlay,
            f"{distance_m:.3f} m",
            (u + 10, v - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        cv2.imshow("RGB", color_image)
        cv2.imshow("Aligned depth", depth_colormap)
        cv2.imshow("Alignment overlay", overlay)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()