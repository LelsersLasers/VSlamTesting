#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "estimator/closure_correction_tracker.hpp"
#include "estimator/relocalization_bridge.hpp"
#include "estimator/slam_backend_config.hpp"
#include "estimator/slam_problem_builder.hpp"
#include "geometry/frames.hpp"
#include "loop_closure/loop_closure_types.hpp"
#include "mapping/landmark_types.hpp"
#include "odometry/monocular_odometry.hpp"
#include "slam/optimizer.hpp"
#include "slam/state.hpp"

namespace estimator {

// Telemetry summary of the most recent factor-graph optimization pass.
struct SlamOptimizationDiagnostics {
    bool optimized_this_frame{false};
    slam::OptimizationStatus status{slam::OptimizationStatus::TrivialGraph};
    size_t active_pose_variables{0};
    size_t total_trajectory_poses{0};
    size_t landmark_variables{0};
    size_t cone_factors{0};
    size_t relative_pose_factors{0};
    uint32_t iterations{0};
    double initial_cost{0.0};
    double final_cost{0.0};
};

// Jointly optimized trajectory, landmark estimates, marginal covariances, and solver telemetry.
// `optimized_landmarks` is populated strictly on frames where `diagnostics.optimized_this_frame` is true.
struct SlamBackendResult {
    std::vector<odometry::TrajectoryNode> optimized_trajectory{};
    std::vector<mapping::OptimizedLandmarkEstimate> optimized_landmarks{};
    geometry::Pose2d current_pose{geometry::Pose2d::identity()};
    geometry::WorldPoseCovariance3d current_pose_covariance{geometry::WorldPoseCovariance3d::zero()};
    SlamOptimizationDiagnostics diagnostics{};
    std::shared_ptr<const LoopClosureCorrectionSnapshot> closure_correction{
        empty_closure_correction_snapshot()
    };
};

// Single owner of mutable factor-graph state coordinating warm-started joint pose + landmark optimization.
class SlamBackend {
public:
    explicit SlamBackend(const SlamBackendConfig& config = {});

    // Clears warm-start state, relocalization anchors, closure baseline, and cached trajectory outputs.
    void reset() noexcept;

    // Propagates both world pose and pose covariance by one step from the latest optimized SLAM posterior
    // for covariance-aware global map association before the current frame's graph optimization runs.
    [[nodiscard]] odometry::OdometryResult predict_odometry(
        const odometry::OdometryResult& raw_odometry
    ) const noexcept;

    // Updates the factor graph from the trajectory and global map, optimizes poses + landmarks, and extracts marginals.
    [[nodiscard]] SlamBackendResult update(
        const std::vector<odometry::TrajectoryNode>& trajectory,
        const std::vector<mapping::GlobalLandmark>& landmarks,
        const loop_closure::LoopClosureResult& loop_closure = {}
    );

    [[nodiscard]] const slam::State& warm_start_state() const noexcept {
        return this->warm_start_state_;
    }

private:
    SlamBackendConfig config_{};
    slam::State warm_start_state_{};
    SlamBackendResult latest_result_{};
    RelocalizationBridge relocalization_{};
    ClosureCorrectionTracker closure_tracker_{};
    uint64_t last_closure_opt_frame_{0};
};

} // namespace estimator
