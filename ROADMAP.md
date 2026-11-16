# ROADMAP

## Scope and constraints

- [x] C++26 / CMake / Nix environment with OpenCV, Eigen, ImGui, and mp-units
- [x] Test video(s) and associated camera configuration
- [x] UI displaying the original frame
- [x] ROI masking and masked-frame display
- [x] Cone detection and detection overlay
- [x] Local-frame cone estimates, uncertainty, and top-down visualization
- [ ] Deliver **monocular, vision-only cone SLAM** from prerecorded driving video, with no IMU, GNSS, wheel odometry, LiDAR, or vehicle-dynamics model
- [ ] Process video at its intended playback rate, keeping UI responsive while SLAM runs independently
- [ ] Maintain explicit uncertainty and observability policies throughout the pipeline

## 1. Temporal cone tracking and data association

- [x] Define distinct IDs for frame detections, temporary tracks, and persistent global landmarks
- [x] Associate cone detections between consecutive frames using projected position, color, and uncertainty
- [x] Implement covariance-aware gating (e.g., Mahalanobis distance)
- [x] Support missed detections, occlusions, new cones, and cones leaving the field of view
- [x] Implement tentative / confirmed / lost track states
- [x] Display track IDs and association diagnostics in the video UI
- [x] Check tracking on actual video sequences, including difficult corners and partial occlusions

**Done when:** the same visible cone generally retains its track identity across frames, and ambiguous matches are flagged rather than silently accepted.

## 2. Monocular relative pose estimation

- [x] Define camera, vehicle, and world coordinate frames and explicit transforms between them
- [x] Estimate relative SE(2) motion from matched local cone observations
- [x] Implement a baseline rigid 2D registration solver (SVD/Kabsch)
- [x] Add weighted nonlinear refinement for anisotropic observation covariances
- [x] Reject insufficient, geometrically degenerate, or outlier-dominated correspondences
- [x] Propagate relative poses into an initial trajectory, anchored at the first pose
- [x] Estimate and expose relative-pose confidence / covariance where identifiable
- [x] Estimate speed and yaw rate from timestamped poses with appropriate smoothing
- [x] Display current pose, trajectory colored by estimated speed, and yaw rate
- [x] Mark scale-dependent values as approximate or unavailable when metric calibration is insufficient

**Done when:** the vehicle trajectory follows the motion visible in the source video without external motion sensors, and tracking failures are detectable.

## 3. Persistent global cone map

- [x] Initialize new global landmarks from local observations and estimated vehicle poses
- [x] Associate observations with existing landmarks, keeping track IDs separate from landmark IDs
- [x] Store each landmark's position, color evidence, observation history, and status
- [x] Propagate local observation and pose uncertainty into map estimates
- [x] Implement initial probabilistic fusion of repeated observations
- [x] Prevent premature landmark merges and handle duplicate / false landmarks
- [x] Render the persistent map, current pose, and landmark uncertainty ellipses
- [x] Show whether a landmark is tentative, confirmed, or rejected

**Done when:** cones remain at stable world positions as the car passes them, even though the initial trajectory may drift.

## 4. Generic factor-graph SLAM backend

- [x] Implement variable IDs and typed state blocks for SE(2) poses and 2D landmarks
- [x] Implement a general factor interface returning residuals and Jacobian blocks
- [x] Implement a pose prior to remove global gauge freedom
- [x] Implement cone-observation factors with covariance / information weighting
- [x] Implement optional relative-pose factors only when their measurement information is not improperly double-counted
- [x] Implement manifold-aware SE(2) updates and angle wrapping
- [x] Implement sparse Jacobian / normal-equation assembly
- [x] Implement Gauss–Newton and/or Levenberg–Marquardt optimization with Eigen sparse solvers
- [x] Add robust losses for bad detections and associations
- [x] Check analytical Jacobians against numerical finite differences
- [x] Initialize the graph from the existing trajectory and global map
- [x] Jointly optimize poses and cone landmarks
- [x] Compute or approximate pose / landmark marginal covariance blocks for UI display
- [x] Publish optimized map and trajectory snapshots to the dashboard

**Done when:** graph optimization reduces observation inconsistency and corrects both vehicle poses and cone locations.

## 5. Loop closure and full-lap mapping

- [x] Generate revisited-place candidates using persistent cone arrangements and color evidence
- [x] Geometrically verify candidate loop closures against existing landmarks
- [x] Reject ambiguous matches and repeated-looking cone patterns
- [x] Add verified reobservations / closure constraints without duplicating measurement information
- [x] Reoptimize the global map and historical trajectory after loop closure
- [x] Display closure candidates, accepted closures, and before/after map correction
- [x] Determine whether the car has completed a lap using verified map correspondence

**Done when:** returning to an earlier track section triggers a validated correction rather than simply declaring closure based on proximity.

## 6. Track reconstruction and spline generation

- [x] Separate probable left/right boundary cones using positions and color probabilities
- [x] Build a Delaunay triangulation of mapped cones
- [x] Generate candidate centerline paths from plausible cross-track edges
- [x] Score candidates using geometry, continuity, track width, and cone-color evidence
- [x] Handle missing cones, misclassified colors, and incomplete track sections
- [x] Order the selected centerline and identify a verified closed loop
- [x] Fit a nonperiodic spline for partial tracks
- [x] Fit a periodic cubic spline for a confirmed closed track
- [x] Compute arc length, heading, and curvature along the spline
- [x] Display track boundaries, centerline, and fitted spline in the map UI

**Done when:** the completed lap produces a continuous, smooth, closed reference path.

## 7. Online processing and real-time integration

- [ ] Introduce keyframe selection instead of necessarily adding a graph pose for every video frame
- [ ] Insert new factors and variables as observations arrive
- [ ] Warm-start optimization from the previous solution
- [ ] Run vision, SLAM, and UI without the UI blocking on optimization
- [ ] Use bounded ordered queues for processing and latest-value immutable snapshots for rendering
- [ ] Timestamp/frame-ID every result and expose the latest processed frame per stage
- [ ] Define a real-time overload policy (backpressure or intentional frame dropping with gap handling)
- [ ] Keep an offline deterministic processing mode for debugging the same source videos
- [ ] Monitor detection, association, optimization, and end-to-end latency
- [ ] Handle temporary tracking loss and attempt relocalization using mapped cones
- [ ] Avoid presenting stale map poses as if they correspond to the newest video frame

**Done when:** the dashboard stays responsive during full-speed playback and the estimator continuously updates a consistent map.

## Architectural recommendation

**Keep the SLAM backend generic and independent of perception, UI, and track planning.** The backend should operate on typed state variables and measurement factors; it should not know about OpenCV masks, bounding boxes, ImGui, or cone colors. Colors and detection identity inform frontend association and planning, while geometric observations and uncertainties enter the optimizer as factors.

```cpp
class Factor {
public:
    virtual ~Factor() = default;

    virtual void evaluate(
        const State& state,
        Eigen::VectorXd& residual,
        JacobianBlocks& jacobians
    ) const = 0;
};
```

- [x] Separate video/perception, tracking/association, SLAM optimization, map publication, and planning into modules
- [x] Keep camera-frame measurements and their original uncertainties available instead of only storing projected 2D positions
- [ ] Support `PosePriorFactor`, `ConeObservationFactor`, and eventually `ReprojectionFactor`
- [x] Use immutable, versioned `VisionSnapshot` and `SlamSnapshot` objects for the UI
- [x] Maintain one clear owner for mutable graph state; avoid concurrent writes to the optimizer's variables
- [x] Distinguish relative registration used for initialization from independent measurements used as optimization factors
- [x] Keep a path to SE(3) / 3D landmarks without requiring them in the initial cone-only system
- [x] CODE SHOULD ALWAY BE READABLE AND SIMPLE. FAVOR CLARITY. SPLIT CODE INTO SMALL FUNCTIONS. AVOID LONG FILES. AVOID DEEP NESTING. USE DESCRIPTIVE NAMES. COMMENT NONOBVIOUS LOGIC. AVOID MAGIC NUMBERS.

## Explicit uncertainty and observability policy

- [x] Preserve pixel-space measurement uncertainty (e.g., cone base position, apparent height) and detection quality
- [x] Propagate uncertainty through camera/ground-plane projection using Jacobians
- [x] Include camera calibration and ground-plane assumption uncertainty where possible
- [x] Account for anisotropic depth-vs-lateral uncertainty, especially for distant cones
- [x] Distinguish observation covariance from optimized landmark marginal covariance
- [x] Avoid treating repeated measurements with shared calibration errors as fully independent
- [x] Require enough distinct, well-conditioned landmark correspondences before accepting a pose update
- [x] Detect degenerate geometry, near-horizon projections, and weakly constrained motion
- [x] Define clear estimator states such as `INITIALIZING`, `TRACKING`, `DEGRADED`, and `LOST`
- [x] When pose or scale is unobservable, report that explicitly instead of inventing a precise estimate
- [x] Use robust losses and association rejection for outliers; do not assume Gaussian covariance handles incorrect matches
- [x] Display estimator state, uncertainty, and data age in the dashboard

## Definition of final success

- [ ] From a prerecorded monocular video, detect and track cones without other sensor input
- [ ] Estimate the camera/vehicle trajectory and persistent cone map online
- [ ] Show original, ROI-masked, and annotated frames plus local/global cone maps
- [ ] Show uncertainty, speed-colored trajectory, and estimated yaw rate
- [x] Correct drift through verified loop closure
- [x] Reconstruct the track and fit a closed periodic centerline spline
- [ ] Sustain real-time playback on the target development machine, with measurable latency and explicit degraded behavior
