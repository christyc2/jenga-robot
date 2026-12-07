import numpy as np
import pyrealsense2 as rs


class RealSenseCamera:
    def __init__(self, width=640, height=480, fps=30):
        self.width = width
        self.height = height
        self.fps = fps

        self.pipeline = rs.pipeline()
        self.align = rs.align(rs.stream.color)
        self.started = False

    def start(self):
        config = rs.config()
        config.enable_stream(
            rs.stream.depth,
            self.width,
            self.height,
            rs.format.z16,
            self.fps,
        )
        config.enable_stream(
            rs.stream.color,
            self.width,
            self.height,
            rs.format.bgr8,
            self.fps,
        )

        profile = self.pipeline.start(config)
        self.started = True

        self.depth_scale = (
            profile.get_device()
            .first_depth_sensor()
            .get_depth_scale()
        )

        # Allow auto-exposure and depth estimation to stabilize.
        for _ in range(30):
            self.pipeline.wait_for_frames()

        # Obtain the aligned-depth intrinsics.
        frames = self.align.process(self.pipeline.wait_for_frames())
        depth_frame = frames.get_depth_frame()

        self.intrinsics = (
            depth_frame.profile
            .as_video_stream_profile()
            .get_intrinsics()
        )

        self.K = np.array(
            [
                [self.intrinsics.fx, 0, self.intrinsics.ppx],
                [0, self.intrinsics.fy, self.intrinsics.ppy],
                [0, 0, 1],
            ],
            dtype=np.float64,
        )

        self.distortion = np.array(
            self.intrinsics.coeffs,
            dtype=np.float64,
        )

        return self

    def get_frame(self):
        frames = self.align.process(self.pipeline.wait_for_frames())
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()

        if not color_frame or not depth_frame:
            raise RuntimeError("Could not obtain aligned RGB-D frames.")

        rgb = np.asanyarray(color_frame.get_data()).copy()

        depth_m = (
            np.asanyarray(depth_frame.get_data()).astype(np.float32)
            * self.depth_scale
        )

        timestamp_ms = depth_frame.get_timestamp()

        return rgb, depth_m, timestamp_ms

    def stop(self):
        if self.started:
            self.pipeline.stop()
            self.started = False

    def __enter__(self):
        return self.start()

    def __exit__(self, exception_type, exception, traceback):
        self.stop()