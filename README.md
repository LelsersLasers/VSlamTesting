# VSlamTesting

Purely monocular, vision-only cone SLAM and track reconstruction for Formula Student Driverless (FSD) tracks. The system operates strictly from prerecorded onboard video and calibrated camera geometry—with no IMU, GNSS, wheel odometry, LiDAR, or vehicle-dynamics model.

For the full mathematical formulations, analytical Jacobians, and algorithm specifications, see the [Technical Report](report/vslam_technical_report.pdf) ([LaTeX source](report/vslam_technical_report.tex)).

![VSlamTesting Pipeline Architecture](report/architecture.png)

## Pipeline Overview

1. **Perception & Ground Projection** — ROI masking (horizon + ego-vehicle polygon), ONNX Runtime YOLOv9t cone detection, and pinhole ray–ground intersection with analytical covariance propagation.
2. **Temporal Cone Tracking** — 4D constant-velocity Kalman filtering in the vehicle frame with gated Jonker–Volgenant assignment and ambiguity rejection.
3. **Monocular SE(2) Odometry** — Pitch-decoupled, non-holonomic relative pose estimation with observability gating and kinematic speed/yaw-rate filtering.
4. **Persistent Global Cone Mapping** — Uncertainty-propagated landmark fusion, inter-pass track handoff, deduplication, and 3D projective Bayesian existence filtering.
5. **Factor-Graph SLAM Backend** — Sparse Levenberg–Marquardt optimization over SE(2) poses and 2D cone landmarks with robust losses, sliding-window anchoring, and exact marginal covariances.
6. **Loop Closure, Relocalization & Lap Detection** — Constellation-based revisited-place verification, post-lap tracking-loss recovery, and verified lap completion without pose–pose double-counting.
7. **Track Reconstruction & Splines** — Boundary classification, Delaunay triangulation, centerline search, $C^2$ periodic/nonperiodic cubic splines, and curvature-safe Frenet boundary corridors.
8. **Visualization & Tooling** — Multi-panel OpenGL/ImGui dashboard (camera/tracking overlay, BEV IPM, 2D local/global maps, 3D chase/AR view, latency telemetry) plus standalone ROI mask and camera calibration tools.

## Repository Layout

- `src/` — Layered C++26 pipeline modules (`geometry`, `camera`, `perception`, `tracking`, `odometry`, `mapping`, `slam`, `estimator`, `loop_closure`, `planning`, `pipeline`, `config`, `ui`, `utils`).
- `tools/` — Standalone `roi_generator` and `camera_calibrator` utilities.
- `tests/` — 14 CTest suites (99 unit and real-video end-to-end tests).
- `input/` — 15 onboard FSD datasets and per-dataset camera configs (see [`input/README.md`](input/README.md)).
- `report/` — LaTeX source and compiled PDF technical report.
- `vslam_config.yaml` — Centralized, strictly validated system configuration.

## Quick Start

Enter the reproducible Nix development shell (provides the C++26 toolchain, libraries, and LaTeX/PDF tools):

```bash
nix develop ./nix_flake
```

Common `Makefile` targets:

```bash
make build       # Configure and build all targets
make run         # Launch GUI dashboard with default dataset
make headless    # Run headless pipeline and print summary/latency stats
make test-unit   # Run fast unit test suites
make test        # Run all unit and video end-to-end tests
make report      # Compile report/vslam_technical_report.pdf
```

## Stack

- **Language & Build:** C++26, CMake, Nix Flake
- **Libraries:** Eigen3, ONNX Runtime, OpenCV, `mp-units`, `yaml-cpp`, Dear ImGui, GLFW, OpenGL
