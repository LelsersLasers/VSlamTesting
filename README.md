# VSlamTesting

https://github.com/user-attachments/assets/04405164-b393-4faf-b85b-2bdedb02d39b

Monocular, vision-only cone SLAM and track reconstruction for Formula Student Driverless (FSD), with no IMU, GNSS, wheel odometry, LiDAR, depth model, or vehicle-dynamics model.

For the full mathematical/algorithm formulations/specifications, see the [Technical Report](report/vslam_technical_report.pdf).

![VSlamTesting Pipeline Architecture](report/architecture.png)

## Pipeline Overview

1. **Perception & Ground Projection**: ROI masking (horizon + ego-vehicle polygon), ONNX Runtime YOLOv9t cone detection, and pinhole ray–ground intersection with analytical covariance propagation.
2. **Temporal Cone Tracking**: 4D constant-velocity Kalman filtering in the vehicle frame with gated Jonker–Volgenant assignment and ambiguity rejection.
3. **Monocular SE(2) Odometry**: Pitch-decoupled, non-holonomic relative pose estimation with observability gating and kinematic speed/yaw-rate filtering.
4. **Persistent Global Cone Mapping**: Uncertainty-propagated landmark fusion, inter-pass track handoff, deduplication, and 3D projective Bayesian existence filtering.
5. **Factor-Graph SLAM Backend**: Sparse Levenberg–Marquardt optimization over SE(2) poses and 2D cone landmarks with robust losses, sliding-window anchoring, and exact marginal covariances.
6. **Loop Closure, Relocalization & Lap Detection**: Constellation-based revisited-place verification, post-lap tracking-loss recovery, and verified lap completion without pose–pose double-counting.
7. **Track Reconstruction & Splines**: Boundary classification, Delaunay triangulation, centerline search, $C^2$ periodic/nonperiodic cubic splines, and curvature-safe Frenet boundary corridors.
8. **Visualization & Tooling**: Multi-panel OpenGL/ImGui dashboard (camera/tracking overlay, BEV IPM, 2D local/global maps, 3D chase/AR view, latency telemetry) plus standalone ROI mask and camera calibration tools.

## Stack

- **Language & Build:** C++26, CMake, Nix Flake
- **Libraries:** Eigen3, ONNX Runtime, OpenCV, `mp-units`, `yaml-cpp`, Dear ImGui, GLFW, OpenGL
- **Perception Model**: Public pretrained YOLOv9t (FSOCO, ONNX)
