#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <Eigen/Core>

#include "geometry/frames.hpp"
#include "mapping/global_cone_map.hpp"
#include "odometry/monocular_odometry.hpp"
#include "slam/factor_graph.hpp"
#include "slam/optimizer.hpp"
#include "slam/state.hpp"
#include "utils/ids.hpp"
#include "utils/quantities.hpp"

namespace slam {

inline constexpr uint64_t LANDMARK_VARIABLE_TAG = uint64_t{1} << 62;

// Maps a trajectory PoseId deterministically into the lower VariableId namespace.
[[nodiscard]] constexpr utils::VariableId pose_variable_id(
    utils::PoseId pose_id
) noexcept {
    return utils::VariableId{pose_id.value & (~LANDMARK_VARIABLE_TAG)};
}

// Maps a persistent LandmarkId deterministically into the high-bit tagged VariableId namespace.
[[nodiscard]] constexpr utils::VariableId landmark_variable_id(
    utils::LandmarkId landmark_id
) noexcept {
    return landmark_id.is_valid()
        ? utils::VariableId{LANDMARK_VARIABLE_TAG | landmark_id.value}
        : utils::VariableId::invalid();
}

// Policy controlling when consecutive-frame RelativePoseFactors are inserted into the SLAM graph.
enum class RelativePoseFactorPolicy : uint8_t {
    Never = 0,
    UnconstrainedPosesOnly = 1,
    Always = 2
};

// Configuration for factor-graph construction, measurement conditioning, and online optimization.
struct SlamBackendConfig {
    OptimizerConfig optimizer{
        .max_iterations = 8,
        .step_norm_tol = 1.0e-4,
        .relative_cost_tol = 1.0e-4
    };
    RelativePoseFactorPolicy relative_pose_policy{
        RelativePoseFactorPolicy::UnconstrainedPosesOnly
    };
    uint64_t optimize_every_n_frames{3};

    size_t min_shared_multiview_landmarks{2};
    utils::Length min_multiview_spatial_spread{utils::length(0.60)};

    double huber_cone_threshold{2.2};
    double huber_relative_pose_threshold{3.0};

    utils::Length anchor_prior_trans_sigma{utils::length(1.0e-4)};
    utils::Angle anchor_prior_yaw_sigma{utils::angle(1.0e-4)};

    // Planar circular-arc tangent tightness ($\sigma_{\text{arc}} \le 0$ disables PlanarArcMotionFactors).
    utils::Length planar_arc_lateral_sigma{utils::length(0.005)};

    // Constant-velocity second-difference smoothness sigmas ($\sigma_{\Delta v_x} \le 0$ disables ConstantVelocityMotionFactors).
    utils::Length constant_velocity_lon_sigma{utils::length(0.03)};
    utils::Angle constant_velocity_yaw_sigma{utils::degAngle(1.2)};

    // Vehicle-frame decoupled measurement noise model matching monocular camera bearing vs depth physics.
    bool decouple_cone_ray_covariance{true};
    utils::Length cone_longitudinal_sigma_floor{utils::length(0.05)};
    utils::Length cone_lateral_sigma_floor{utils::length(0.035)};
    double uncorrelated_radial_lateral_weight{0.0035};
    size_t max_correlated_depth_frames{12};
    double max_cone_factor_variance_m2{6.25};

    utils::Length cone_base_sigma_floor{utils::length(0.03)};
    utils::Length min_landmark_positional_sigma{utils::length(0.04)};
    double cross_ray_variance_fraction{0.0};
    double repeated_observation_information_gain{0.65};

    utils::Length fallback_rel_trans_sigma{utils::length(0.25)};
    utils::Angle fallback_rel_yaw_sigma{utils::degAngle(3.5)};
    double marginal_diagonal_reg{1.0e-9};
};

// Standalone factor-graph problem constructed from an existing trajectory and persistent cone map.
struct BuiltSlamProblem {
    State initial_state{};
    FactorGraph graph{};
    size_t pose_variable_count{0};
    size_t landmark_variable_count{0};
    size_t prior_factor_count{0};
    size_t cone_factor_count{0};
    size_t relative_pose_factor_count{0};
};

// Telemetry summary of the most recent factor-graph optimization pass.
struct SlamOptimizationDiagnostics {
    bool optimized_this_frame{false};
    OptimizationStatus status{OptimizationStatus::TrivialGraph};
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

// Initializes State and constructs a FactorGraph from trajectory nodes and persistent global landmarks,
// enforcing the configured RelativePoseFactor anti-double-counting policy.
[[nodiscard]] BuiltSlamProblem build_slam_problem(
    const std::vector<odometry::TrajectoryNode>& trajectory,
    const std::vector<mapping::GlobalLandmark>& landmarks,
    const SlamBackendConfig& config = {},
    const State* warm_start_state = nullptr
);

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

    [[nodiscard]] const State& warm_start_state() const noexcept {
        return this->warm_start_state_;
    }

private:
    SlamBackendConfig config_{};
    State warm_start_state_{};
    SlamBackendResult latest_result_{};
};

} // namespace slam
