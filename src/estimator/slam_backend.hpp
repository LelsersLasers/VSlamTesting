#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include <Eigen/Core>

#include "estimator/slam_problem_builder.hpp"
#include "geometry/frames.hpp"
#include "loop_closure/loop_closer.hpp"
#include "mapping/global_cone_map.hpp"
#include "odometry/monocular_odometry.hpp"
#include "slam/optimizer.hpp"
#include "slam/state.hpp"
#include "utils/ids.hpp"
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

// Before/after world position of a persistent landmark around a loop-closure reoptimization.
struct LandmarkCorrectionVector {
    utils::LandmarkId id{};
    utils::Position2d before_position{utils::pos2d(0.0, 0.0)};
    utils::Position2d after_position{utils::pos2d(0.0, 0.0)};
};

// Snapshot of trajectory and landmark adjustments produced by loop-closure reoptimization.
struct LoopClosureCorrectionSnapshot {
    bool has_correction{false};
    uint64_t closure_frame_index{0};
    utils::Length pose_translation_correction{utils::length(0.0)};
    utils::Angle pose_yaw_correction{utils::angle(0.0)};
    utils::Length median_landmark_shift{utils::length(0.0)};
    utils::Length max_landmark_shift{utils::length(0.0)};
    std::vector<utils::Position2d> before_trajectory_positions{};
    std::vector<utils::Position2d> after_trajectory_positions{};
    std::vector<LandmarkCorrectionVector> landmark_corrections{};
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
    LoopClosureCorrectionSnapshot closure_correction{};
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

    bool has_active_closure_baseline_{false};
    bool closure_snapshot_finalized_{false};
    bool full_lap_closure_optimized_{false};
    uint64_t closure_trigger_frame_{0};
    uint64_t last_closure_opt_frame_{0};
    size_t closed_loop_window_min_pose_index_{0};
    std::optional<size_t> last_verified_pose_index_{};
    std::vector<geometry::Pose2d> pre_closure_trajectory_poses_{};
    std::unordered_map<utils::LandmarkId, utils::Position2d> pre_closure_landmark_positions_{};
    std::unordered_map<utils::VariableId, utils::Position2d> anchored_landmark_positions_{};
};

} // namespace estimator
