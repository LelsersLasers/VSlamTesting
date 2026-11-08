# VSlam Testing

Testing some ideas for purely Visual SLAM

## Core Goals

Target: on FSAE Autonomous tracks, preform SLAM with only a monocular camera
and no other sensors.

Input:
- Monocular camera video
- Known configuration of the camera on the car (position, orientation, FOV, etc)

Output UI:
- The original frame
- The original frame masked with an interest mask (ignore skybox, front wing, etc)
- Mask + bounding boxes (if bounding boxes required) of the detected cones
- Top down 2d view of the currently detected cones and ellipses/whatever shape to indicate uncertainty
- Top down 2D view of the “resolved” global cone map and our position in it (with the resolved uncertainties)
- Our previous path through this cones as a line colored by speed
- Current yaw rate

Also targets:
- Track closing
- Path planning

### Sample UI ideas

![Sample UI](./docs/plans/sample_ui.png)
![Track Edges](./docs/plans/track_edges.JPEG)

## Core Tech

### Local Frame Cone Detection

- Classic CV?
- YOLO?
- Keypoint detection (on extracted cones)?
- Fixed ground plane?

Must track uncertainty

### Global Frame Cone Mapping

- Factor Graph

Must track "resolved" uncertainty

### Stack

- Nix
- C++ 26
- Eigen
- OpenCV
- ImGui
- mp units
