# SO-101 Jenga: collision-aware approach planning

Place the three Python files together in `jenga_robot/scripts/`.
The default scene path expects the sibling repository at
`so101/so101-sim/Simulation/SO101/scene.xml`.
Your existing `sim_test.py` can remain alongside these files.

## Run from the project directory

```bash
cd /Users/christycheung/Desktop/1Cornell/Projects/so101/jenga_robot
conda activate so101-sim
```

Inspect one target with the Mac passive viewer:

```bash
mjpython scripts/config_sweep.py --mode single
```

Run a single case without a viewer:

```bash
python scripts/config_sweep.py --mode single --no-viewer
```

Compare the five shortlisted layouts, then optionally run the full grid:

```bash
python scripts/config_sweep.py --mode sweep --shortlist
python scripts/config_sweep.py --mode sweep
```

The full grid has 75 layouts, 18 blocks and 36 block ends per layout.
To test only the first shortlisted layout, add `--limit-setups 1`.
For the original endpoint-only experiment, add `--ik-only`.
To compare a narrower tool cone, add `--max-angle-deg 45` or `30`.
Use `--scene /absolute/path/to/scene.xml` if your model is elsewhere.

## How the pieces work

- **sim_core.py:** creates the fixed tower and solves bounded numerical IK with SciPy.
  Arm angles are radians internally; displayed settings and CSV joint angles are degrees.
- **motion_planning.py:** validates configurations and sampled motion segments, then tries a direct
  joint-space path before bidirectional RRT-Connect. The gripper opening stays fixed.
- **config_sweep.py:** holds experiment settings, runs the experiments, records results and displays paths.

RRT-Connect stores a tree rooted at the start and another rooted at the goal.
It alternates which tree grows toward a random joint configuration, then repeatedly extends
its other tree toward the new node. Every proposed edge is checked before insertion.
This is a geometric planner: paths have no timing, velocity or torque guarantees.

The final 3 cm approach is handled separately. Cartesian targets lie along the block's push direction.
Each target is solved using the previous joint configuration as the IK initial guess.
Joint interpolation between solutions must also pass collision, tool-angle and line-following checks.
The tool-angle cone constrains the final approach, not the free-space transit.
The approach ends early if physical contact occurs before gripperframe reaches the nominal target.
When a sample detects contact or a failure, bisection refines the bracket from the last clear sample.
This estimates the first event at the configured sampling resolution, rather than continuing into the block.

Up to three distinct IK candidates are considered using the original repeatable initial guesses.
A colliding first solution does not immediately reject a target. Search caps are adjustable;
a failed attempt means no solution was found within those settings.

## Collision rules and geometry

The validator uses MuJoCo's signed geometry distances on explicitly selected pairs.
Positive distance means separation; negative distance means penetration.
It checks robot versus tower/floor and nonadjacent robot links, with XML body exclusions and
configured body exclusions respected. Only the fixed base's floor mounting is exempted.
Static base versus static tower pairs are explicitly checked.

Bodies with collision geometry use that geometry. A body with only visual geometry uses its
visual shapes as conservative fallbacks; the official base needs this fallback.
Mesh distances use convex collision representations, which can overestimate occupied space.
Review each run's collision audit and inspect apparent collisions in the viewer.

The contact region is a sphere around gripperframe, intersected with the designated finger meshes.
Front, left, right, or any other near-tip surface may touch: the default TIP_CONTACT_RADIUS_M is 25 mm.
This radius is an adjustable experimental definition of "near the tip", not a measured hardware limit.
The contact point on the block must lie on the selected end face, checked in the block's local frame.
It need not lie within a small circle around the face center, and gripperframe need not reach that center.
Contacts with neighboring blocks, other robot parts or the wrong block face remain invalid.

Initial tolerances are 2 mm for tool position along the approach corridor, 60 degrees for tool direction,
0.1 mm for near-touch separation and 0.1 mm for numerical tip penetration. End-face classification has
0.2 mm tolerance. Bracket refinement stops at 0.001 degrees of joint change or 24 bisections.
Collision sampling uses at most 2 degrees of change per joint between samples.
These are sampled kinematic checks with a fixed tower, not continuous collision guarantees,
executed pushes or tower-stability tests.

Large changes between successive IK solutions are recorded rather than automatically rejected.
JOINT_JUMP_WARNING_DEG defaults to 12 degrees. It is a diagnostic setting, not a hardware or speed limit.
Intermediate collision, approach-corridor and angle checks still determine whether a proposed motion is valid.

## Results and playback

Each run creates a fresh folder under `outputs/simulation/` containing:

- `block_results.csv`: each block end, its selected pre-contact IK solution and validation stages.
- `setup_summary.csv`: unique-block counts, ranked by complete sequence count and then path length.
- `run_settings.json`: parameters, random seeds, software versions and source scene path.
- `collision_audit_*.json`: geometry selection, tip geometry and exclusion information.
- `paths/*.npz`: successful transit and approach configurations in radians, plus their target/setup.

A block counts once when either end passes. Empty motion columns in an IK-only run mean
not evaluated. IK failures, collisions, RRT limits, configuration-check budgets, approach IK
failures and absent physical tip contact are reported separately. Joint changes have dedicated
joint_jump_count, max_ik_joint_step_deg and max_jump_joint diagnostic columns.
Successful rows also record contact coordinates, gripper geometry, separation, distance of the physical
contact point from gripperframe, and gripperframe's remaining distance from the nominal contact target.
Saved paths include both physical witness points for inspection.
The mean path-length tie breaker uses the shortest successful end for each block; units are
joint-space radians, not Cartesian meters or predicted execution time.

Replay a successful path using its original run folder and settings:

```bash
mjpython scripts/config_sweep.py --replay outputs/simulation/RUN/paths/PATH.npz
```

Single mode animates a successful path. On a collision or failed approach it instead holds
the failed configuration for inspection. Viewer motion is a kinematic replay, not motor control.
The native Mac GUI was not exercised in the cloud test environment.

## Checks performed

33 automated checks pass with MuJoCo 4.0.1. These cover original IK regression, collisions hidden
between endpoints, static-base overlaps, RRT detours, contacts on different sides of the tip,
first-touch refinement, wrong-face and neighboring-block rejection, large joint changes,
approach constraints, settings serialization, path exports, replay and unique-block counting.

The revised five-layout pilot produced these complete-sequence counts:

| Tower x (cm) | Tower y (cm) | Yaw | Blocks with a complete sequence |
|---:|---:|---:|---:|
| 30 | 0 | 45 degrees | 16/18 |
| 40 | 0 | 45 degrees | 16/18 |
| 40 | -10 | 30 degrees | 17/18 |
| 40 | 10 | 60 degrees | 13/18 |
| 50 | 0 | 45 degrees | 10/18 |

All 72 saved successful sequences were reloaded and checked for clear transit, a clear approach
prefix, and acceptable final contact. Eight successes had joint-jump warnings. The remaining
approach failures were 11 collisions and 5 IK failures. These are geometric-model results,
not real-arm execution or force/stability results.

The previous contact rule required the reference site to reach the face center and permitted contact
only at the final sample. Its zero-success pilot is superseded by this first-touch contact definition;
counts from the two definitions describe different acceptance rules.

References: [MuJoCo collision geometry](https://mujoco.readthedocs.io/en/4.0.1/computation/index.html#collision-detection),
[RRT-Connect](https://ompl.kavrakilab.org/classompl_1_1geometric_1_1RRTConnect.html).
