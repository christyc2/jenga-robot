# SO-101 Jenga Robot

A learning-driven robotics project exploring how a low-cost SO-101 arm can perceive, reason about, and manipulate a Jenga tower.

The long-term goal is to build an end-to-end system that can:

1. Localize the tower and individual blocks using markerless RGB-D perception.
2. Select a promising block based on reachability and tower state.
3. Plan and execute a controlled approach.
4. Push or extract the block while using servo load as approximate contact feedback.
5. Place the block on top and improve from experience.

The project is being developed incrementally:

[
\text{perception}
\rightarrow
\text{camera--robot calibration}
\rightarrow
\text{kinematics and motion}
\rightarrow
\text{contact sensing}
\rightarrow
\text{planning and learning}
]

The current system uses an SO-101 arm, its wrist-mounted RGB camera, and an external RealSense D435 for global RGB-D perception. Initial reachability experiments are complete, and the current focus is markerless tower and block localization.

Rather than immediately training an end-to-end policy, the project starts with simple, interpretable modules and upgrades each layer as its limitations become clear.
