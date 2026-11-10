#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <Eigen/Core>

#include "estimator/slam_problem_builder.hpp"
#include "geometry/frames.hpp"
#include "mapping/global_cone_map.hpp"
#include "odometry/monocular_odometry.hpp"
#include "slam/optimizer.hpp"
#include "slam/state.hpp"
#include "utils/quantities.hpp"

namespace estimator {

// Telemetry summary of the most recent factor-graph optimization pass.
struct SlamOptimizationDiagnostics {
    bool optimized_this_frame{false};
    slam::OptimizationStatus status{slam::OptimizationStatus::TrivialGraph};
    size_t pose_variables{0};
    size_t landmark_variables{0};
    size_t cone_factors{0};
    size_t relative_pose_factors{0};
    uint32_t iterations{0};
    double initial_cost{0.0};
    double final_cost{0.0};
};

// Jointly optimized trajectory, landmark estimates, marginal covariances, and solver telemetry.
struct SlamBackendResult {
    std::vector<odometry::TrajectoryNode> optimized_trajectory{};
    std::vector<mapping::OptimizedLandmarkEstimate> optimized_landmarks{};
    geometry::Pose2d current_pose{geometry::Pose2d::identity()};
    Eigen::Matrix3d current_pose_covariance{Eigen::Matrix3d::Zero()};
    utils::Position2d trajectory_min{utils::pos2d(0.0, 0.0)};
    utils::Position2d trajectory_max{utils::pos2d(0.0, 0.0)};
    SlamOptimizationDiagnostics diagnostics{};
};

// Single owner of mutable factor-graph state coordinating warm-started joint pose + landmark optimization.
class SlamBackend {
public:
    explicit SlamBackend(const SlamBackendConfig& config = {});

    // Clears warm-start state and cached optimization outputs.
    void reset() noexcept;

    // Predicts the current world pose by composing the latest odometry step onto the last optimized pose.
    [[nodiscard]] geometry::Pose2d predict_world_pose(
        const odometry::OdometryResult& odometry_result
    ) const noexcept;

    // Propagates both world pose and pose covariance by one step from the latest optimized SLAM posterior
    // for covariance-aware global map association before the current frame's graph optimization runs.
    [[nodiscard]] odometry::OdometryResult predict_odometry(
        const odometry::OdometryResult& raw_odometry
    ) const noexcept;

    // Updates the factor graph from the trajectory and global map, optimizes poses + landmarks, and extracts marginals.
    [[nodiscard]] SlamBackendResult update(
        const std::vector<odometry::TrajectoryNode>& trajectory,
        const std::vector<mapping::GlobalLandmark>& landmarks
    );

    [[nodiscard]] const slam::State& warm_start_state() const noexcept {
        return this->warm_start_state_;
    }

private:
    SlamBackendConfig config_{};
    slam::State warm_start_state_{};
    SlamBackendResult latest_result_{};
};

} // namespace estimator
